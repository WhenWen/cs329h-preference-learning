"""Read saved scores only; audit frozen prompt units before correcting predictions."""
import argparse, collections, concurrent.futures, csv, hashlib, json, os
from pathlib import Path
import numpy as np
from scipy.sparse.csgraph import connected_components
from sim.n16.analysis import position_views

JUDGES=['Qwen/Qwen3.5-'+s for s in ['0.8B','2B','4B','9B','27B','35B-A3B','122B-A10B']]+['Qwen/Qwen3.8-27B']
LARGEST=JUDGES[6]


def winner_flags(P):
 P=np.asarray(P,dtype=float); n=len(P); A=P-.5
 return (int(not any(np.all(A[i,np.arange(n)!=i]>1e-8) for i in range(n))),
         int(not any(np.all(A[i,np.arange(n)!=i]>=-1e-8) for i in range(n))))


def joint_class(P):
 E=np.asarray(P)-.5>=.001;np.fill_diagonal(E,False)
 n=len(E); _,labels=connected_components(E,directed=True,connection='strong')
 cycle=any(np.sum(labels==k)>1 for k in set(labels))
 status='strict' if any(E.sum(1)==n-1) else ('weak_only' if any(E.sum(0)==0) else 'none')
 return status,bool(cycle)


def accept_record(seen,key,record):
 if key in seen:raise ValueError('Duplicate raw unit: '+repr(key))
 seen[key]=record


def matched_difference(rows,judges,total):
 values=[]
 for j in judges:
  rr=[r for r in rows if r['judge']==j]
  by={r['mode']:r for r in rr}
  if len(rr)!=2 or set(by)!={'on','off'} or any(r['observed']!=total for r in rr):
   raise ValueError('Incomplete matched judge '+j)
  values.append(by['on']['strict_count']-by['off']['strict_count'])
 return sum(values)/(len(judges)*total)


def fetch_source(source):
 import fsspec
 base=source['store'].rstrip('/')
 for suffix in ['/keep/run/matrices.jsonl','/matrices.jsonl']:
  uri=base+suffix
  try:
   with fsspec.open(uri,'rb') as f:raw=f.read()
   records=[json.loads(l) for l in raw.splitlines() if l.strip()]
   return source,records,dict(run=source['run'],uri=uri,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),records=len(records),commit=source['commit'])
  except FileNotFoundError:continue
 raise FileNotFoundError(base+' matrices.jsonl')


def controls():
 import unittest
 from sim.n16g.audit_test import AuditTests
 result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(AuditTests))
 if not result.wasSuccessful():raise RuntimeError('Audit controls failed')


def main():
 p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');a=p.parse_args()
 out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True)
 def progress(f,**m):
  with (out/'progress.jsonl').open('a') as h:h.write(json.dumps({'fraction':f,'metrics':m})+'\n')
 controls();progress(.01,audit_controls_pass=1)
 manifest=json.loads(Path('sim/n16g/audit_manifest.json').read_text());sources=manifest['sources']
 if a.check:
  s,records,receipt=fetch_source(sources[0]);assert len(records)==s['count']
  (out/'result.json').write_text(json.dumps({'metrics':{'audit_controls_pass':1,'storage_read_pass':1},'state_variables':{'receipt':receipt},'flags':[]}));return
 raw=Path('sim/n16/items.json').read_bytes(); panel=json.loads(raw)['items']; mh=hashlib.sha256(raw).hexdigest()
 panels={ds:[x for x in panel if x['dataset']==ds] for ds in ['mt','alpaca']}
 assert len(panels['mt'])==160 and len(panels['alpaca'])==200
 seen={};receipts=[];item_rows=[];joint=collections.Counter();group_scores=collections.defaultdict(list);all_ids=collections.defaultdict(set)
 with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
  for ix,(src,recs,receipt) in enumerate(pool.map(fetch_source,sources)):
   st=src['result']['state'];j=src['judge'];mode=src['mode'];ds=src['dataset'];run=src['run']
   assert st['judge']==j and st['dataset']==ds and st['manifest_sha256']==mh,(run,'identity')
   assert j in JUDGES and st['backend']=='cuda' and st['dtype']=='bfloat16',(run,'precision')
   assert (st.get('mode')=='thinking_on')==(mode=='on'),(run,'mode')
   if mode=='on':assert st['max_think']==4096 and st['trace_conditional'] and st['seed']==0
   expected=panels[ds][src['start']:src['start']+src['count']];ids={x['id'] for x in expected}
   assert {x['id'] for x in recs}==ids and len(recs)==len(ids),(run,'shard IDs')
   byid={x['id']:x for x in expected}
   for r in recs:
    key=(j,mode,ds,r['id']);accept_record(seen,key,run);all_ids[(j,mode,ds)].add(r['id'])
    assert r['dataset']==ds and r['models']==byid[r['id']]['models'],(run,'item identity')
    matrices,logits,fit=position_views(len(r['models']),r['pairs'])
    for view,P in matrices.items():
     assert np.max(np.abs(P-np.asarray(r['matrices'][view])))<1e-12,(run,r['id'],view,'pair reconstruction')
     assert np.isfinite(P).all() and np.max(abs(P+P.T-1))<1e-12
     flags=winner_flags(P)
     assert flags==(int(r['stats'][view]['no_condorcet']),int(r['stats'][view]['no_weak_condorcet'])),(run,r['id'],view,'saved winner flags')
     status,cycle=joint_class(P);joint[(j,mode,ds,view,status,cycle)]+=1
    strict,weak=winner_flags(matrices['logit_average']);legacy,legacyweak=winner_flags(matrices['average'])
    L=logits['logit_average'];b=L.mean(1);den=float(np.sum(L*L));k=float(np.sum((L-b[:,None]+b[None,:])**2)/den) if den>1e-24 else 0.
    assert abs(k-r['stats']['logit_average']['cyclic_share_kappa'])<1e-12
    scores=[v[o] for v in r['pairs'] for o in ['first','reverse']]
    if mode=='on':
     assert all('cap_hit' in s and 'trace_tokens' in s and 'seed' in s and 'verdict' in s for s in scores)
     assert all(0<=s['trace_tokens']<=4096 for s in scores)
     for pair in r['pairs']:
      for order,o in enumerate(['first','reverse']):
       expected_seed=int(hashlib.sha256(f"0|{j}|{r['id']}|{pair['i']}|{pair['j']}|{order}".encode()).hexdigest()[:8],16)
       assert pair[o]['seed']==expected_seed,(run,'seed')
    group_scores[(j,mode,ds)].extend(scores)
    cfirst=joint_class(matrices['first'])[1];creverse=joint_class(matrices['reverse'])[1]
    row=dict(judge=j,mode=mode,dataset=ds,item_id=r['id'],source_run=run,strict_no_winner=strict,weak_no_winner=weak,
             probability_average_strict_no_winner=legacy,probability_average_weak_no_winner=legacyweak,kappa=k,
             position_offset=fit['position_offset'],cap_hits=sum(bool(s.get('cap_hit')) for s in scores),pair_orders=len(scores),
             capped_tokens=sum(s.get('trace_tokens',0) for s in scores),censored=sum(bool(s.get('censored')) for s in scores),
             cycles_both_orders=int(cfirst and creverse),cycles_one_order=int(cfirst!=creverse),
             cross_order_sign_disagreement=float(np.mean([(v['first']['logit_a']>v['first']['logit_b'])==(v['reverse']['logit_a']>v['reverse']['logit_b']) for v in r['pairs']])),
             cross_order_logit_spread=float(np.mean([abs(v['first']['logit_a']-v['first']['logit_b']+v['reverse']['logit_a']-v['reverse']['logit_b'])/2 for v in r['pairs']])),
             human_agreements=sum(r['human_agreements']),human_pairs=len(r['human_agreements']))
    item_rows.append(row)
   receipts.append(receipt);progress(.05+.7*(ix+1)/len(sources),source_arms=ix+1,raw_items=len(item_rows))
 rows=[]
 for (j,mode,ds),scores in sorted(group_scores.items()):
  rr=[x for x in item_rows if (x['judge'],x['mode'],x['dataset'])==(j,mode,ds)];total=len(panels[ds]);n=len(rr)
  assert all_ids[(j,mode,ds)]=={x['id'] for x in panels[ds]},(j,mode,ds,'incomplete full panel')
  hp=sum(x['human_pairs'] for x in rr)
  rows.append(dict(judge=j,mode=mode,dataset=ds,observed=n,expected=total,complete=n==total,
                   strict_count=sum(x['strict_no_winner'] for x in rr),weak_count=sum(x['weak_no_winner'] for x in rr),
                   probability_average_strict_count=sum(x['probability_average_strict_no_winner'] for x in rr),
                   strict_share=sum(x['strict_no_winner'] for x in rr)/total,weak_share=sum(x['weak_no_winner'] for x in rr)/total,
                   kappa=float(np.mean([x['kappa'] for x in rr])),position_offset=float(np.mean([x['position_offset'] for x in rr])),
                   pair_orders=len(scores),cap_hits=sum(bool(s.get('cap_hit')) for s in scores),
                   cap_hit_share=sum(bool(s.get('cap_hit')) for s in scores)/len(scores) if mode=='on' else None,
                   trace_tokens_mean=float(np.mean([s.get('trace_tokens',0) for s in scores])) if mode=='on' else None,
                   trace_tokens_median=float(np.median([s.get('trace_tokens',0) for s in scores])) if mode=='on' else None,
                   censored_share=sum(bool(s.get('censored')) for s in scores)/len(scores),
                   cycles_both_orders=sum(x['cycles_both_orders'] for x in rr),cycles_one_order=sum(x['cycles_one_order'] for x in rr),
                   cross_order_sign_disagreement=float(np.mean([x['cross_order_sign_disagreement'] for x in rr])),
                   cross_order_logit_spread=float(np.mean([x['cross_order_logit_spread'] for x in rr])),
                   human_majority_agreement=sum(x['human_agreements'] for x in rr)/hp if hp else None))
 mt=[x for x in rows if x['dataset']=='mt'];delta=matched_difference(mt,JUDGES,160)
 big=next(x for x in mt if x['judge']==LARGEST and x['mode']=='on')
 # Frozen thinking-on amendment specifies logit averaging as primary. Probability
 # averaging is a distinct sensitivity analysis: saturated logits can change ties.
 agreement=all(x['strict_count']==x['probability_average_strict_count'] for x in mt)
 run=os.environ['LOOP_RUN_ID'];run=run if run.startswith('r') and run[1:].isdigit() else run.split('-')[-1]
 report=dict(run=run,complete=True,raw_unit_audit_pass=1,manifest_sha256=mh,source_arms=len(sources),rows=rows,
             definition='Thinking ON is trace-conditional; one saved trace per pair and order, no repeats. Pure trace variability is unmeasured. Cross-order sensitivity combines position and trace effects. Strict and weak winners use 1e-8; joint tables use 1e-3. MT and AlpacaEval remain separate. Thinking OFF uses matched H100 bf16 only; CPU fp32 references are not mixed in.',
             mt_judges=JUDGES,mt_matched_population=sum(x['observed'] for x in mt),average_conventions_agree=agreement,
             primary_aggregation='logit_average',probability_average_delta=sum((next(x['probability_average_strict_count'] for x in mt if x['judge']==j and x['mode']=='on')-next(x['probability_average_strict_count'] for x in mt if x['judge']==j and x['mode']=='off')) for j in JUDGES)/(8*160),
             predictions={'p16g1':dict(run=run,complete=True,population=160,value=big['strict_count']/160),
                          'p16g2':dict(run=run,complete=True,population=2560,value=delta)})
 (out/'summary.json').write_text(json.dumps(report,indent=2))
 (out/'source-hashes.json').write_text(json.dumps(receipts,indent=2))
 (out/'joint-winner-cycle.json').write_text(json.dumps([dict(zip(['judge','mode','dataset','view','winner_status','any_cycle'],key),count=n) for key,n in sorted(joint.items())],indent=2))
 for name,data in [('raw-item-audit.csv',item_rows),('judge-summary.csv',rows)]:
  with (out/name).open('w') as f:
   w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,ax=plt.subplots(figsize=(11,5));x=np.arange(8)
 for mode,marker in [('on','o'),('off','s')]:
  yy=[next(r for r in mt if r['judge']==j and r['mode']==mode) for j in JUDGES]
  ax.plot(x,[r['strict_share'] for r in yy],marker+'-',label=mode+' strict')
  ax.plot(x,[r['weak_share'] for r in yy],marker+'--',label=mode+' weak')
 ax.set_xticks(x,[j.split('/')[-1] for j in JUDGES],rotation=25,ha='right');ax.set_ylabel('No-winner fraction / 160 MT items')
 ax.set_title('Thinking ON: trace-conditional; OFF: matched H100 bf16');ax.legend();fig.tight_layout()
 for ext in ['png','pdf']:fig.savefig(out/('n16g-unit-audit.'+ext))
 import fsspec
 for f in out.iterdir():
  if f.is_file() and f.name!='progress.jsonl':
   with fsspec.open(os.environ['LOOP_GCS_DIR'].rstrip('/')+'/keep/unit-audit/'+f.name,'wb') as h:h.write(f.read_bytes())
 metrics=dict(raw_unit_audit_pass=1,matched_judges=8,mt_judge_mode_items=2560,source_arms=len(sources),
              share_no_condorcet_largest_judge=report['predictions']['p16g1']['value'],
              thinking_minus_nothinking_prevalence=delta)
 (out/'result.json').write_text(json.dumps({'metrics':metrics,'state_variables':{'complete':True,'trace_conditional_primary':True},'flags':[]}))
 progress(1,**metrics);print(json.dumps(metrics))
if __name__=='__main__':main()
