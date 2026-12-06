"""Read completed shard evidence on CPU; no reruns or replacement trajectories."""
import csv
import io
import json
import os
import time
from collections import Counter
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from google.cloud import storage


def read_arm(r):
    client=storage.Client()
    bucket=client.bucket('marin-us-central1')
    prefix=f"kaiyuew/research-loop/rloop-73aae347-{r['id']}/keep/results/hopf/"
    blobs=list(client.list_blobs(bucket,prefix=prefix))
    tables={}
    for suffix in ['-trajectories.csv','-cells.csv','-coefficient.json']:
        matches=[b for b in blobs if b.name.endswith(suffix)]
        if len(matches)!=1: raise RuntimeError((r['id'],suffix,len(matches)))
        data=matches[0].download_as_text()
        tables[suffix]=json.loads(data) if suffix.endswith('json') else list(csv.DictReader(io.StringIO(data)))
        (raw/matches[0].name.rsplit('/',1)[-1]).write_text(data)
    candidates=[c for c in tables['-cells.csv'] if c['bistable_candidate']=='True']
    ids={c['alpha_id'] for c in candidates}
    details=[x for x in tables['-trajectories.csv'] if x['alpha_id'] in ids and float(x['start_size'])>.002 and
             x['label'] in ['limit_cycle_candidate','persistent_oscillation','nonuniform_stationary_candidate']]
    for x in details:
        x['run_id']=r['id']
        x['near_uniform_stationary_flag']=(x['label']=='nonuniform_stationary_candidate' and float(x['distance_uniform_l1_max'])<1e-3)
    return dict(run_id=r['id'],arm=r['arm'],metrics=r['metrics'],coefficient=tables['-coefficient.json'],
                labels=dict(Counter(x['label'] for x in tables['-trajectories.csv'])),candidate_cells=candidates,candidate_starts=details)


if __name__=='__main__':
    t0=time.monotonic()
    root=Path(os.environ['LOOP_RUN_DIR']); raw=root/'raw';raw.mkdir()
    records=json.loads(Path('sim/n13/early_snapshot.json').read_text())
    done=[r for r in records if r['node']=='n13' and r['status']=='done' and 'first_lyapunov_coefficient' in r.get('metrics',{})]
    if not done: raise RuntimeError('No completed science arms')
    with ThreadPoolExecutor(max_workers=8) as pool:
        summaries=[]
        for s in pool.map(read_arm,done):
            summaries.append(s)
            with (root/'progress.jsonl').open('a') as f:
                f.write(json.dumps(dict(fraction=len(summaries)/len(done),metrics=dict(arms_read=len(summaries))))+'\n')
    candidates=[x for s in summaries for x in s['candidate_starts']]
    result=dict(metrics=dict(arms_read=len(summaries),reported_bistable_cells=sum(len(s['candidate_cells']) for s in summaries),
        candidate_starts=len(candidates),near_uniform_stationary_candidates=sum(x['near_uniform_stationary_flag'] for x in candidates)),
        state=dict(scope='read-only audit of finite-horizon candidates, not attractor certification'),cost=0.,tracking_url=None,
        candidate_starts=candidates,
        coefficients=[dict(run_id=s['run_id'],n=s['coefficient']['n'],c=s['coefficient']['c'],edge=s['coefficient']['edge'],l1=s['coefficient']['l1']) for s in summaries],
        arm_labels=[dict(run_id=s['run_id'],labels=s['labels']) for s in summaries],
        wall_seconds=time.monotonic()-t0)
    uri=os.environ['LOOP_GCS_DIR'];bucketname,_,prefix=uri[5:].partition('/')
    bucket=storage.Client().bucket(bucketname)
    (root/'audit.json').write_text(json.dumps(result,indent=2))
    for path in [root/'audit.json',*raw.iterdir()]:
        bucket.blob(prefix+'/keep/early-j0050/'+path.name).upload_from_filename(str(path))
    result['artifacts']=uri+'/keep/early-j0050/'
    (root/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result['metrics']),flush=True)
