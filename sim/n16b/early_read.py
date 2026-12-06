"""Read-only early n16b analysis; run on compute hosts only."""
import collections
import csv
import json
import os
from pathlib import Path
import statistics
import time

HERE=Path(__file__).parent/'early_inputs'
OUT=Path(os.environ['LOOP_RUN_DIR']); OUT.mkdir(parents=True,exist_ok=True)
t0=time.time()
def write(name,obj): (OUT/name).write_text(json.dumps(obj,indent=2,allow_nan=False))
def prog(frac,**metrics):
 with (OUT/'progress.jsonl').open('a') as f: f.write(json.dumps(dict(fraction=frac,metrics=metrics))+'\n')
rows=json.loads((HERE/'snapshot.json').read_text()); prog(0,arms=len(rows))
completed=[]; arm_table=[]
for a in rows:
 r=a['ledger']; finals=[p['metrics'] for p in a['progress'] if p.get('fraction')==1 and 'n_small' in p.get('metrics',{})]
 m=finals[-1] if finals else r.get('metrics',{})
 final=bool(finals or r['status']=='done')
 arm_table.append(dict(run=r['id'],arm=r['arm'],status=r['status'],has_progress=a['progress_exists'],progress_records=len(a['progress']),waiting_now=r['waiting_now'],preemptions=r['preemptions'],final_record=final,**m))
 if final and m.get('label_agreement') is not None: completed.append(dict(run=r['id'],arm=r['arm'],**m))
expected=sum('-t' in a['ledger']['arm'] for a in rows)
scores=[r['label_agreement'] for r in completed]; remaining=expected-len(scores)
num=sum(r['n_agree'] for r in completed); den=sum(r['n_small'] for r in completed); unresolved=sum(r['n_unresolved'] for r in completed)
summary=dict(arms=len(rows),status_counts=dict(collections.Counter(a['ledger']['status'] for a in rows)),
             progress_files=sum(a['progress_exists'] for a in rows),completed_dynamic_records=len(scores),expected_dynamic_arms=expected,
             completed_median=statistics.median(scores),completed_min=min(scores),completed_max=max(scores),below_095=sum(x<.95 for x in scores),
             remaining_dynamic_arms=remaining,final_median_lower=statistics.median(scores+[0.]*remaining),final_median_upper=statistics.median(scores+[1.]*remaining),
             n_small=den,n_agree=num,n_unresolved=unresolved,strict_pooled=num/den,resolved_pooled=num/(den-unresolved),
             resolved_disagreements=den-unresolved-num,unresolved_share=unresolved/den,
             tau_critical_lower=max(r['tau_critical'] for r in completed if r.get('tau_critical') is not None))
by_tau=[]
for ti in range(13):
 group=[r for r in completed if r['arm'].startswith(f'n16b-t{ti:02d}-')]
 if not group: continue
 d=sum(r['n_small'] for r in group); n=sum(r['n_agree'] for r in group); u=sum(r['n_unresolved'] for r in group)
 by_tau.append(dict(tau_index=ti,tau=10**(-3+ti/4),arms=len(group),median=statistics.median(r['label_agreement'] for r in group),strict=n/d,resolved=n/(d-u),unresolved=u/d,n_small=d,resolved_disagreements=d-u-n))
write('early-summary.json',summary); write('by-tau.json',by_tau); write('all-arm-audit.json',arm_table)
prog(.4,**summary)
sample=[]; mismatches=[]; unresolved_examples=[]
for run in ('r3354','r3578'):
 categories=collections.Counter(); rs=[]
 for f in (HERE/run).glob('matrix-*/cells.jsonl'):
  meta=json.loads((f.parent/'matrix.json').read_text()); info=meta['classification']; rec=meta['record']
  for r in map(json.loads,f.read_text().splitlines()):
   if r.get('start')!='small' or not r.get('score_eligible',True): continue
   rs.append(r)
   categories[(r['kind'],r.get('label'),r.get('theory'),r.get('resolved'))]+=1
   if not r.get('agree'):
    target=mismatches if r.get('resolved') else unresolved_examples
    target.append(dict(run=run,matrix=f.parent.name,source_run=rec['source_run'],prompt=rec['id'],judge=rec['judge'],set=info['set'],**r))
 sample.append(dict(run=run,n_small=len(rs),categories=[dict(kind=k[0],label=k[1],theory=k[2],resolved=k[3],count=v) for k,v in categories.items()]))
write('sample-categories.json',sample); write('sample-resolved-mismatches.json',mismatches); write('sample-unresolved.json',unresolved_examples)
# Diagnostic bounds do not replace strict scores or alter the saved cells.
errors=collections.Counter(r.get('error','') for r in unresolved_examples if r.get('error'))
write('sample-errors.json',dict(errors))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(6.8,3.6))
ax.plot([r['tau'] for r in by_tau],[r['strict'] for r in by_tau],'o-',color='#0072B2',label='Strict pooled agreement')
ax.plot([r['tau'] for r in by_tau],[r['resolved'] for r in by_tau],'s--',color='#009E73',label='Resolved only (secondary)')
ax.axhline(.95,color='#D55E00',linestyle=':',label='0.95 node threshold')
ax.set(xscale='log',ylim=(0,1.03),xlabel='KL strength tau',ylabel='Dynamical label agreement',title='n16b early snapshot: incomplete temperature coverage')
ax.legend(fontsize=8); fig.tight_layout()
for ext in ('png','pdf'): fig.savefig(OUT/f'n16b-early-j0214.{ext}',dpi=180)
write('result.json',dict(metrics={'label_agreement':summary['completed_median'],'final_median_upper':summary['final_median_upper'],'n_completed_dynamic':len(scores)},state={'exploitability_E0':None,'regularized_gap_Etau':None,'max_real_eigenvalue':None,'oscillation_amplitude':None,'cyclic_share_kappa':None,'scope':'Read-only partial snapshot; not a new experimental arm and not a replacement score'},cost=0.,tracking_url=None))
prog(1,**summary)
print(json.dumps(summary)); print('BY_TAU',json.dumps(by_tau)); print('SAMPLE_CATEGORIES',json.dumps(sample)); print('ERRORS',json.dumps(dict(errors))); print('RESOLVED_MISMATCHES',json.dumps(mismatches)); print('seconds',time.time()-t0)
