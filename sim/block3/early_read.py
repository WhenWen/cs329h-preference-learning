"""Read the frozen j0048 status snapshot on a compute host; never rerun cells."""
import json
import os
from pathlib import Path
from statistics import median
from collections import Counter

out=Path(os.environ['LOOP_RUN_DIR'])
out.mkdir(parents=True,exist_ok=True)
(out/'progress.jsonl').write_text(json.dumps({'fraction':0,'metrics':{}})+'\n')
rows=json.loads(Path('sim/block3/early_j0048_snapshot.json').read_text())
done=[x for x in rows if x['ledger']['status']=='done']
values=[x['ledger']['metrics']['label_agreement'] for x in done]
upper=[x['ledger']['metrics']['label_agreement_upper'] for x in done]
remaining=len(rows)-len(done)
summ={
 'arm_count':len(rows),
 'status_counts':dict(Counter(x['ledger']['status'] for x in rows)),
 'progress_files_read':sum(bool(x['progress']) for x in rows),
 'progress_records_read':sum(len(x['progress']) for x in rows),
 'completed_label_agreement_median':median(values) if values else None,
 'full_grid_median_best_remaining':median(values+[1.]*remaining),
 'full_grid_median_worst_remaining':median(values+[0.]*remaining),
 'completed_upper_agreement_median':median(upper) if upper else None,
 'completed_arms_below_095':sum(v<.95 for v in values),
 'bt_window_cells':sum(x['ledger']['metrics'].get('bt_window_cells',0) for x in done),
 'probit_window_cells':sum(x['ledger']['metrics'].get('probit_window_cells',0) for x in done),
 'completed_trajectories':sum(x['ledger']['metrics'].get('trajectory_count',0) for x in done),
 'completed_slow_trajectories':sum(x['ledger']['metrics'].get('slow_trajectories',0) for x in done),
 'completed_unresolved_trajectories':sum(x['ledger']['metrics'].get('unresolved_trajectories',0) for x in done),
 'positive_kappa_star_candidates':sorted(set(x['ledger']['metrics']['kappa_star_candidate'] for x in done if x['ledger']['metrics'].get('kappa_star_candidate') is not None)),
 'completed_controls':[{'id':x['ledger']['id'],'expected':x['ledger']['expected'],'metrics':x['ledger']['metrics']} for x in done if x['ledger'].get('expected')],
 'unfinished':[], 'progress_regressions':[], 'flagged':[]}
for x in rows:
 r=x['ledger']; p=x['progress']
 if any(b.get('fraction',0)<a.get('fraction',0) for a,b in zip(p,p[1:])):
  summ['progress_regressions'].append(r['id'])
 if r.get('flags'):
  summ['flagged'].append({'id':r['id'],'flags':r['flags']})
 if r['status']!='done':
  summ['unfinished'].append({'id':r['id'],'arm':r['arm'],'status':r['status'],
    'failure':r.get('failure'),'waiting_now':r.get('waiting_now'),
    'last_progress':p[-3:],'log_tail':x['log_tail']})
metrics={k:v for k,v in summ.items() if isinstance(v,(int,float))}
result={'metrics':metrics,'state':summ,'cost':0.,'tracking_url':None,
        'scope':'fixed j0048 ledger/progress snapshot; no trajectory recomputation'}
(out/'result.json').write_text(json.dumps(result))
(out/'progress.jsonl').write_text(json.dumps({'fraction':1,'metrics':metrics})+'\n')
print(json.dumps(summ,indent=2),flush=True)
