"""Read a fixed ledger/progress/endpoint snapshot on a remote CPU host."""
import csv
import json
import math
import os
from pathlib import Path
from collections import Counter,defaultdict
from statistics import median

ROOT=Path('data/n15b')
OUT=Path(os.environ['LOOP_RUN_DIR']);OUT.mkdir(parents=True,exist_ok=True)

def write(name,obj):
 (OUT/name).write_text(json.dumps(obj,indent=1,allow_nan=False)+'\n')

def main():
 snapshot=json.loads((ROOT/'early-j0244-input.json').read_text())
 arms=snapshot['arms'];done=[a for a in arms if a['status']=='done']
 if not done:raise RuntimeError('No completed arms')
 audit=[]
 for a in arms:
  snapshots=a['snapshots'];fractions=[x.get('fraction',0) for x in snapshots]
  audit.append(dict(id=a['id'],arm=a['arm'],status=a['status'],progress_available=a['progress_available'],
                    snapshots=len(snapshots),first=fractions[0] if fractions else None,last=fractions[-1] if fractions else None,
                    regression=any(y<x for x,y in zip(fractions,fractions[1:])),
                    failure=a.get('failure'),waiting_now=a.get('waiting_now'),preemptions=a.get('preemptions'),
                    flags=a['flags'],malformed_progress=a.get('malformed_progress',[])))
 write('arm-audit.json',audit)
 statuses=dict(Counter(a['status'] for a in arms))
 stats=dict(statuses=statuses,progress_files=sum(a['progress_available'] for a in arms),
            progress_snapshots=sum(len(a['snapshots']) for a in arms),progress_regressions=sum(a['regression'] for a in audit),
            failed=[a['id'] for a in arms if a['status']=='failed'],
            median_label_agreement=median(a['metrics']['label_agreement'] for a in done),
            completed_by_family=dict(Counter(a['arm'].split('-')[1] for a in done)),
            running_progress_range=[min([a.get('progress') or 0 for a in arms if a['status']=='running']),max([a.get('progress') or 0 for a in arms if a['status']=='running'])])
 raw=[];comparisons=[];summary_rows=[]
 for a in done:
  path=ROOT/'early-j0244-raw'/f"{a['id']}-rows.jsonl"
  if not path.exists():continue  # Ledger metrics available; detailed endpoints explicitly sampled below.
  rows=[json.loads(l) for l in path.open()]
  if len(rows)!=a['metrics']['rows']:raise ValueError('Incomplete raw rows')
  for r in rows:
   r['run']=a['id'];raw.append(r)
   l=r['large'];s=r['small']
   summary_rows.append(dict(run=a['id'],cell=r['cell'],signal=r['signal'],tau=r['tau'],method=r['method'],step=r['step'],
       pred=r['pred'],obs=r['obs'],resolved=r['resolved'],agrees=r['agrees'],
       small_status=s['status'],small_iterations=s['iterations'],small_d0=s['d0'],small_d_final=s['d_final'],
       large_status=l['status'],large_iterations=l['iterations'],gap=l['regularized_gap_Etau'],tail_gap_max=l['tail_gap_max'],
       best_sustained_queries=l['sustained_queries_to_Etau'],
       first_trace_gap=l['trace'][0]['gap'],last_trace_gap=l['trace'][-1]['gap'],
       oscillation_amplitude=l['oscillation_amplitude'],max_real_eigenvalue=r['max_real_eigenvalue']))
  if len({r['method'] for r in rows})>1:
   methods={}
   for nm in sorted({r['method'] for r in rows}):
    rr=[r for r in rows if r['method']==nm]
    eligible=[r for r in rr if r['large']['tail_gap_max']<1e-6 and r['large']['sustained_queries_to_Etau'] is not None]
    best=min(eligible,key=lambda r:r['large']['sustained_queries_to_Etau']) if eligible else None
    methods[nm]=dict(best_queries=(best['large']['sustained_queries_to_Etau']+(1 if nm.startswith('avg') else 0)) if best else None,
                    best_step=best['step'] if best else None,eligible=len(eligible),total=len(rr),
                    final_gap_min=min(r['large']['regularized_gap_Etau'] for r in rr))
   comparisons.append(dict(run=a['id'],cell=rows[0]['cell'],tau=rows[0]['tau'],signal=rows[0]['signal'],methods=methods))
 stats.update(raw_rows=len(raw),resolved_rows=sum(r['resolved'] for r in raw),
              predicted_unknown=sum(r['pred']=='unknown' for r in raw),
              small_status=dict(Counter(r['small']['status'] for r in raw)),
              large_status=dict(Counter(r['large']['status'] for r in raw)),
              resolved_mismatches=[dict(run=r['run'],method=r['method'],pred=r['pred'],obs=r['obs']) for r in raw if r['resolved'] and not r['agrees']],
              full_comparisons=comparisons)
 stats['completed_metrics']={}
 for family in ['F2','F3','F4','Arena']:
  for signal in ['ipo','dpo']:
   aa=[a for a in done if a['arm'].split('-')[1]==family and ('-'+signal) in a['arm'] and not a['arm'].endswith('-decay')]
   if not aa:continue
   comparisons0=[]
   for a in aa:
    mm=a['metrics']
    av=[mm.get('best_sustained_queries_'+m) for m in ['avg_const','avg_harm','avg_pow']]
    pu=[mm.get('best_sustained_queries_'+m) for m in ['nashmd','nashmd_decay','omwu']]
    av=[x for x in av if x is not None];pu=[x for x in pu if x is not None]
    comparisons0.append(dict(run=a['id'],average=min(av)+1 if av else None,average_update_calls=min(av) if av else None,published=min(pu) if pu else None))
   both=[c for c in comparisons0 if c['average'] is not None and c['published'] is not None]
   stats['completed_metrics'][family+'_'+signal]=dict(arms=len(aa),
     median_label_agreement=median(a['metrics']['label_agreement'] for a in aa),
     both_reached=len(both),average_faster=sum(c['average']<c['published'] for c in both),
     published_faster=sum(c['published']<c['average'] for c in both),ties=sum(c['published']==c['average'] for c in both),
     average_only=sum(c['average'] is not None and c['published'] is None for c in comparisons0),
     published_only=sum(c['published'] is not None and c['average'] is None for c in comparisons0),
     neither=sum(c['published'] is None and c['average'] is None for c in comparisons0),
     comparisons=comparisons0)
 stats['query_convention']='Derived fair output cost: add one oracle evaluation to averaging update-call counts to form its final best response. OMWU recorded counts already include its initialization. Endpoint values and crossings are measured; cost correction is derived from the code.'
 stats['detailed_arm_ids']=sorted({r['run'] for r in raw})
 stats['decay']={}
 for kind in ['ipo','dpo']:
  rr=[r for r in raw if r['method']=='nashmd_decay' and r['signal']==kind]
  stats['decay'][kind]=dict(rows=len(rr),below_gap=sum(r['large']['regularized_gap_Etau']<1e-6 for r in rr),
     gap_range=[min(r['large']['regularized_gap_Etau'] for r in rr),max(r['large']['regularized_gap_Etau'] for r in rr)],
     examples=[dict(run=r['run'],gap=r['large']['regularized_gap_Etau'],small_d0=r['small']['d0'],small_d_final=r['small']['d_final'],
      small_status=r['small']['status'],large_status=r['large']['status'],large_queries=r['large']['sustained_queries_to_Etau'],
      trace_gap_at_80pct=r['large']['trace'][int(.8*(len(r['large']['trace'])-1))]['gap'],trace_gap_last=r['large']['trace'][-1]['gap']) for r in rr])
 write('early-summary.json',stats)
 with (OUT/'endpoint-audit.csv').open('w',newline='') as fp:
  w=csv.DictWriter(fp,fieldnames=list(summary_rows[0]));w.writeheader();w.writerows(summary_rows)
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,2,figsize=(9,3.6))
 for kind,color in [('ipo','#0072B2'),('dpo','#D55E00')]:
  rr=[r for r in raw if r['method']=='nashmd_decay' and r['signal']==kind]
  axes[0].scatter(range(len(rr)),[max(1e-16,r['large']['regularized_gap_Etau']) for r in rr],label=kind.upper(),color=color)
 axes[0].set(yscale='log',xlabel='Completed decreasing-step setting',ylabel='Final regularized gap')
 axes[0].axhline(1e-6,color='black',lw=.8,ls='--');axes[0].legend()
 for nm,color in [('nashmd','#0072B2'),('omwu','#009E73'),('avg_const','#D55E00'),('avg_harm','#CC79A7'),('avg_pow','#E69F00'),('nashmd_decay','#56B4E9')]:
  xx=[];yy=[]
  for i,c in enumerate(comparisons):
   q=c['methods'][nm]['best_queries']
   if q is not None:xx.append(i);yy.append(max(1,q))
  axes[1].plot(xx,yy,'o-',label=nm,color=color)
 axes[1].set(yscale='log',xlabel='Detailed completed comparison (selected cells)',ylabel='Best oracle calls incl. output; tail gap < 1e-6')
 axes[1].legend(fontsize=6);fig.suptitle('n15b early read: incomplete coverage; no universal ranking');fig.tight_layout()
 for ext in ['png','pdf']:fig.savefig(OUT/f'n15b-early-j0244.{ext}',dpi=160)
 write('result.json',dict(metrics=dict(label_agreement=stats['median_label_agreement'],arms_reviewed=len(arms),completed=len(done),raw_rows=len(raw)),
                          state=dict(evidence='measured read of frozen snapshot; not a dynamics run'),cost=0,tracking_url=''))
 (OUT/'progress.jsonl').write_text(json.dumps(dict(fraction=1,metrics=dict(arms_reviewed=len(arms))))+'\n')
 print(json.dumps({k:v for k,v in stats.items() if k not in ['decay','full_comparisons','completed_metrics']}),flush=True)
 print(json.dumps({k:{kk:vv for kk,vv in v.items() if kk!='comparisons'} for k,v in stats['completed_metrics'].items()}),flush=True)

if __name__=='__main__':main()
