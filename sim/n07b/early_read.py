"""Remote early stopping audit: every source progress file, no new dynamics."""
import csv
import io
import json
import os
import statistics
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from google.cloud import storage
from sim.block07.run import Store
from sim.n07b.table import comparison_rows

def main():
    sources=json.loads(Path('sim/n07b/early_j0144_snapshot.json').read_text())
    out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True);store=Store(out)
    client=storage.Client();bucket=client.bucket('marin-us-central1')
    manifest=json.loads(bucket.blob('kaiyuew/research-loop/rloop-73aae347-r1089/shared/results/07b/r1089-manifest.json').download_as_text())
    excluded={'32bd45f0fa8b79c0','9b22eea903441cc9','b0d914578f528dcd','bd9f72392e315d76','be62eaab159d3d20'}
    byid={c['cell_id']:c for c in manifest['cells']}
    inventory=[];tables=[];details=[]
    def read(source):
        r=source['ledger'];rid=r['id'];prefix='kaiyuew/research-loop/rloop-73aae347-'+rid
        history=[json.loads(l) for l in (source['progress.jsonl'] or '').splitlines() if l.strip()]
        result=json.loads(source['result.json']) if source['result.json'] else None
        shard=int(r['command'].split('--shard ')[-1]);cells=[c for i,c in enumerate(manifest['cells']) if i%1024==shard and c['cell_id'] not in excluded]
        inv={'id':rid,'arm':r['arm'],'status':r['status'],'failure':r['failure'],'flags':r['flags'],
             'progress_entries':len(history),'last_progress':history[-5:],'first_progress':history[:1],
             'metrics':(result or {}).get('metrics',r['metrics']),
             'tracking_url':(result or {}).get('tracking_url',r['tracking_url']),
             'waiting_now':r['waiting_now'],'preemptions':r['preemptions_total'],
             'step_monotone':all(b['metrics']['recorded_steps']>=a['metrics']['recorded_steps'] for a,b in zip(history,history[1:])),
             'cells':[{'id':c['cell_id'],'parameters':c['parameters'],'rate':c['max_real_eigenvalue'],'flow_rate':c['flow_max_real_eigenvalue'],
                       'old_steps':[o['steps'] for o in c['observations']],'old_horizons':[o['horizon'] for o in c['observations']]} for c in cells]}
        tab=[];detail=[]
        if r['status']=='done':
            raw=bucket.blob(prefix+'/shared/results/07b/'+rid+'-cells.csv').download_as_text()
            tab=list(csv.DictReader(io.StringIO(raw)))
            comparisons={}
            for c in cells:
                comparisons[c['cell_id']]=json.loads(bucket.blob(prefix+'/shared/results/07b/'+rid+'-'+c['cell_id']+'-comparison.json').download_as_text())
            corrected=[]
            for c in comparisons.values():
                rows=comparison_rows(c)
                assert all(t['label']==c['label'] and t['label_agreement']==c['label_agreement'] for t in rows)
                corrected.extend(rows)
            inv['csv_label_collisions']=sum(t['label']!=comparisons[t['cell_id']]['label'] for t in tab)
            # Round-trip through CSV so the reader below uses one scalar schema.
            buf=io.StringIO();fields=sorted(set().union(*(t.keys() for t in corrected)))
            writer=csv.DictWriter(buf,fieldnames=fields);writer.writeheader();writer.writerows(corrected)
            tab=list(csv.DictReader(io.StringIO(buf.getvalue())))
            for t in tab:t['source_run']=rid
        else:
            for c in cells:
                blob=bucket.blob(prefix+'/shared/results/07b/'+rid+'-'+c['cell_id']+'-comparison.json')
                if blob.exists():
                    row=json.loads(blob.download_as_text());
                    detail.append({'run':rid,'cell_id':c['cell_id'],'parameters':row['parameters'],'role':row['role'],
                                   'label':row['label'],'slope':row['noise_law_slope'],'replay_passed':row['replay_passed'],
                                   'batches':[{k:b.get(k) for k in ['B','replay','completed','undefined_fit_status','oscillation_amplitude','max_real_eigenvalue','tail_efolds','undersampled','decay_ratio','amplitude_growth_rate']} for b in row['batches']]})
        return inv,tab,detail
    with ThreadPoolExecutor(max_workers=24) as pool:
        futures=[pool.submit(read,s) for s in sources]
        for f in as_completed(futures):
            inv,tab,detail=f.result();inventory.append(inv);tables.extend(tab);details.extend(detail)
            with (out/'progress.jsonl').open('a') as fp:fp.write(json.dumps({'fraction':len(inventory)/len(sources),'metrics':{'read_arms':len(inventory)}})+'\n')
    slopes=[r['metrics']['noise_law_slope'] for r in inventory if r['status']=='done' and r['metrics'].get('noise_law_slope') is not None]
    unique={}
    for t in tables:unique.setdefault(t['cell_id'],t)
    disagreement=[t for t in unique.values() if t['role']=='disagreement']
    cellslopes=[float(t['noise_law_slope']) for t in disagreement if t['noise_law_slope']]
    small=[t for t in unique.values() if t['start']=='0.001' and t['fixed_b_sensitivity']=='False']
    counts=Counter(t['label'] for t in unique.values())
    small_resolved=[t for t in small if t['label_agreement']]
    mismatches=[t for t in small_resolved if float(t['label_agreement'])==0]
    unresolved=Counter()
    for t in tables:
        if t['label']!='unresolved':continue
        if t.get('completed')=='False':unresolved['undefined_or_failed_batch']+=1
        elif t.get('undersampled')=='True':unresolved['undersampled_batches']+=1
        elif t.get('tail_efolds') and float(t['tail_efolds'])<30:unresolved['short_tail_batches']+=1
        elif t.get('decay_ratio') and not .5<=float(t['decay_ratio'])<=2:unresolved['decay_mismatch_batches']+=1
        else:unresolved['other_batches']+=1
    summary={'read_arms':len(inventory),'status_counts':dict(Counter(r['status'] for r in inventory)),
             'csv_label_collisions_corrected':sum(r.get('csv_label_collisions',0) for r in inventory),
             'label_source':'authoritative comparison JSON, legacy batch threshold label kept separately',
             'missing_progress':[r['id'] for r in inventory if not r['progress_entries']],
             'nonmonotone_progress':[r['id'] for r in inventory if not r['step_monotone']],
             'done_with_tracking':sum(r['status']=='done' and bool(r['tracking_url']) for r in inventory),
             'arm_median_noise_law_slope':statistics.median(slopes),'scored_arms':len(slopes),
             'arm_slopes_above_minus04':sum(s>-.4 for s in slopes),
             'completed_unique_cells':len(unique),'disagreement_cells':len(disagreement),
             'cell_median_noise_law_slope':statistics.median(cellslopes),'scored_disagreement_cells':len(cellslopes),
             'cell_slopes_in_minus06_minus04':sum(-.6<=s<=-.4 for s in cellslopes),
             'labels':dict(counts),'small_start_cells':len(small),'small_resolved_cells':len(small_resolved),
             'small_mismatches':len(mismatches),'small_resolved_agreement':1-len(mismatches)/len(small_resolved),
             'unresolved_batch_flags':dict(unresolved),
             'nonterminal':[r for r in inventory if r['status']!='done'],
             'failure_details':[d for d in details if not d['replay_passed']],
             'small_mismatch_rows':mismatches}
    dest=out/'shared/results/07b';dest.mkdir(parents=True,exist_ok=True)
    for name,data in [('inventory',inventory),('summary',summary),('nonterminal-comparisons',details)]:
        path=dest/f'{os.environ["LOOP_RUN_ID"]}-early-{name}.json';path.write_text(json.dumps(data,indent=2));store.put(path)
    path=dest/f'{os.environ["LOOP_RUN_ID"]}-early-cells.csv';fields=sorted(set().union(*(r.keys() for r in tables)))
    with path.open('w') as fp:w=csv.DictWriter(fp,fieldnames=fields);w.writeheader();w.writerows(tables)
    store.put(path)
    result={'metrics':{'read_arms':len(inventory),'noise_law_slope':statistics.median(slopes),'label_agreement':summary['small_resolved_agreement']},
            'state':{'scope':'early read; incomplete coverage','summary_uri':os.environ['LOOP_GCS_DIR']+'/shared/results/07b/'+os.environ['LOOP_RUN_ID']+'-early-summary.json'},'cost':0.,'tracking_url':None}
    (out/'result.json').write_text(json.dumps(result));store.put(out/'result.json')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('nonterminal','failure_details','small_mismatch_rows')},indent=2),flush=True)
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
