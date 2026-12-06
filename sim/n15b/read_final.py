"""Final n15b aggregation from lossless per-arm agreement counts, on remote CPU."""
import csv,gzip,json,os
from pathlib import Path
from collections import Counter,defaultdict
from statistics import median
import numpy as np

OUT=Path(os.environ['LOOP_RUN_DIR']);OUT.mkdir(exist_ok=True,parents=True)
METHODS=['avg_const','avg_harm','avg_pow','nashmd','nashmd_decay','omwu']
def write(name,x):
 (OUT/name).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def main():
 with gzip.open('data/n15b/final-j0302-input.json.gz','rt') as f:arms=json.load(f)
 audit=[];cells=[];groups=defaultdict(list);numerator=denominator=resolved=0
 for a in arms:
  l=a['ledger'];r=a.get('result');p=a['progress']
  row=dict(run=l['id'],arm=l['arm'],status=l['status'],flags=l.get('flags',[]),files=a['files'],log_findings=a['log_findings'],progress_snapshots=len(p),final_progress=p[-1].get('fraction') if p else None,metrics_match=(r is not None and r['metrics']==l['metrics']))
  audit.append(row)
  if l['status']!='done' or l.get('flags') or not all(a['files'].values()) or not row['metrics_match'] or a['log_findings']:raise RuntimeError(f'Unqualified result {row}')
  m=r['metrics'];n=m['rows'];ag=m['label_agreement']*n
  assert abs(ag-round(ag))<1e-8
  ag=round(ag);nr=m['resolved_rows'];assert 0<=ag<=nr<=n
  assert abs(m['label_agreement_upper']-(ag+n-nr)/n)<1e-12
  assert nr==0 or abs(m['label_agreement_resolved']-ag/nr)<1e-12
  numerator+=ag;denominator+=n;resolved+=nr
  c=r['configuration'];full=not l['arm'].endswith('-decay')
  z=dict(run=l['id'],family=c['family'],index=c['index'],tau=c['tau'],signal=c['signal'],full=full,rows=n,agree=ag,resolved=nr,**r['state'])
  for method in METHODS:
   q=m.get('best_sustained_queries_'+method)
   z[method+'_calls']=q+(1 if method.startswith('avg') else 0) if q is not None else None
   z[method+'_gap']=m.get('final_gap_min_'+method)
  if full:
   av=[z[m+'_calls'] for m in METHODS[:3] if z[m+'_calls'] is not None];pu=[z[m+'_calls'] for m in METHODS[3:] if z[m+'_calls'] is not None]
   av=min(av) if av else None;pu=min(pu) if pu else None
   z['winner']='neither' if av is None and pu is None else 'published_only' if av is None else 'average_only' if pu is None else 'average' if av<pu else 'published' if pu<av else 'tie'
   groups[(c['family'],c['signal'],c['tau'])].append(z)
  cells.append(z)
 summary=dict(evidence='measured deterministic endpoint results; output-call correction and aggregation derived',arms=len(arms),statuses=dict(Counter(a['ledger']['status'] for a in arms)),files_audited=['result.json','progress.jsonl','stdout.log'],progress_snapshots=sum(x['progress_snapshots'] for x in audit),flags=[],failures=[],settings=denominator,agree=numerator,resolved=resolved,unresolved=denominator-resolved,resolved_disagreements=resolved-numerator,label_agreement=numerator/denominator,label_agreement_upper=(numerator+denominator-resolved)/denominator,label_agreement_resolved=numerator/resolved,old_arm_median=median(a['result']['metrics']['label_agreement'] for a in arms),setting_binary_median=1 if numerator>denominator/2 else 0,groups=[],method_reach={})
 for key,rr in sorted(groups.items()):
  g=dict(family=key[0],signal=key[1],tau=key[2],matrices=len(rr),winners=dict(Counter(r['winner'] for r in rr)),method_reached={m:sum(r[m+'_calls'] is not None for r in rr) for m in METHODS})
  summary['groups'].append(g)
 for sig in ['ipo','dpo']:
  rr=[r for r in cells if r['full'] and r['signal']==sig]
  summary['method_reach'][sig]=dict(matrices=len(rr),methods={m:dict(reached=sum(r[m+'_calls'] is not None for r in rr),gap_min=min(r[m+'_gap'] for r in rr),gap_max=max(r[m+'_gap'] for r in rr)) for m in METHODS})
 detailed=[]
 for p in Path('data/n15b/final-j0302-raw').glob('*-rows.jsonl.gz'):
  rows=[json.loads(s) for s in gzip.open(p,'rt')];run=p.name.split('-')[0]
  for r in rows:
   large=r['large'];detailed.append(dict(run=run,method=r['method'],step=r['step'],signal=r['signal'],tau=r['tau'],resolved=r['resolved'],agrees=r['agrees'],status=large['status'],gap=large['regularized_gap_Etau'],gap_state=large['state_regularized_gap_Etau'],tail_gap_max=large['tail_gap_max'],distance=large['d_final'],oscillation=large['oscillation_amplitude'],calls=large['sustained_queries_to_Etau'],seconds=large['sustained_seconds_to_Etau']))
  match=next(a for a in arms if a['ledger']['id']==run)['result']['metrics']
  assert len(rows)==match['rows'] and sum(r['agrees'] for r in rows)==round(match['label_agreement']*len(rows))
 summary['arena_detail']=dict(rows=len(detailed),statuses=dict(Counter(r['status'] for r in detailed)),resolved_disagreements=sum(r['resolved'] and not r['agrees'] for r in detailed))
 summary['arena']=[r for r in cells if r['family']=='Arena']
 write('final-summary.json',summary);write('arm-audit.json',audit)
 for name,rr in [('cells.csv',cells),('arena-endpoints.csv',detailed)]:
  if not rr:raise RuntimeError('Missing detail')
  with (OUT/name).open('w',newline='') as f:
   fields=list(dict.fromkeys(k for r in rr for k in r));w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rr)
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,2,figsize=(11,4.5))
 colors=['#0072B2','#D55E00','#999999','#CC79A7','#009E73','#E69F00']
 labels=['average','published','tie','average_only','published_only','neither']
 for ax,sig in zip(axes,['ipo','dpo']):
  gg=[g for g in summary['groups'] if g['signal']==sig];xx=np.arange(len(gg));base=np.zeros(len(gg))
  for key,color in zip(labels,colors):
   y=np.array([g['winners'].get(key,0)/g['matrices'] for g in gg]);ax.bar(xx,y,bottom=base,label=key,color=color);base+=y
  ax.set_xticks(xx,[f"{g['family']}\n{g['tau']}" for g in gg],fontsize=8);ax.set_ylim(0,1);ax.set_ylabel('Fraction of matrix comparisons');ax.set_title(sig.upper());ax.set_xlabel('Family / KL strength')
 axes[1].legend(fontsize=7,loc='upper left',bbox_to_anchor=(1,1));fig.suptitle('Best frozen-step oracle cost to sustained Eτ < 10⁻⁶');fig.tight_layout()
 for ext in ['png','pdf']:fig.savefig(OUT/f'n15b-final.{ext}',dpi=180)
 write('result.json',dict(metrics=dict(label_agreement=summary['label_agreement'],label_agreement_upper=summary['label_agreement_upper'],settings=denominator,arms=len(arms)),state=dict(evidence='aggregation of exact per-setting agreement sufficient counts',old_arm_median=summary['old_arm_median']),cost=0,tracking_url=''))
 (OUT/'progress.jsonl').write_text(json.dumps(dict(fraction=1,metrics=dict(settings=denominator)))+'\n')
 print(json.dumps({k:v for k,v in summary.items() if k!='arena'}),flush=True)
 print('ARENA',json.dumps(summary['arena']),flush=True)
if __name__=='__main__':main()
