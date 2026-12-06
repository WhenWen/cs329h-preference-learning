"""Bounded independent matrix-temperature jobs sharing one 8-chip CPU arm."""
import argparse,gzip,json,os,subprocess,sys,time
from pathlib import Path
import numpy as np
from sim.n16b import driver as d
from sim.n23.dynamics import score,STATE


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--panel',choices=['flow','average'],required=True);ap.add_argument('--bundle',type=int,required=True)
    ap.add_argument('--cell-seconds',type=float,default=90.);args=ap.parse_args()
    out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    with gzip.open('sim/n23/data/production.json.gz','rt') as f:manifest=json.load(f)
    size=2 if args.panel=='flow' else 8
    alljobs=[(i,t) for i in range(len(manifest['matrices'])) for t in range(3)]
    jobs=alljobs[args.bundle*size:(args.bundle+1)*size]
    if not jobs:raise RuntimeError('Empty bundle')
    children=[]
    for matrix,ti in jobs:
        dest=out/f'm{matrix}-t{ti}';dest.mkdir()
        env=dict(os.environ,LOOP_RUN_DIR=str(dest))
        cmd=[sys.executable,'-m','sim.n23.dynamics','--matrix',str(matrix),'--tau-index',str(ti),'--panel',args.panel,
             '--workers',str(64//size),'--cell-seconds',str(args.cell_seconds)]
        logfile=(dest/'stdout.log').open('w')
        children.append((subprocess.Popen(cmd,env=env,stdout=logfile,stderr=subprocess.STDOUT),dest,logfile))
    try:
        while any(p.poll() is None for p,_,_ in children):
            if time.monotonic()-started>1130:raise TimeoutError('Bundle reached reserved shutdown margin before 20 minutes')
            finished=sum(p.poll() is not None for p,_,_ in children)
            d.progress(out,finished/len(children),finished_matrix_tau_jobs=finished,total_matrix_tau_jobs=len(children))
            time.sleep(5)
        for p,dest,logfile in children:
            logfile.close()
            if p.returncode:raise RuntimeError(f'Child failed {dest.name}: '+(dest/'stdout.log').read_text()[-3000:])
    finally:
        for p,_,f in children:
            if p.poll() is None:p.terminate()
            f.close()
    rows=[];states=[]
    for _,dest,_ in children:
        rr=[json.loads(l) for l in (dest/'cells.jsonl').read_text().splitlines()]
        rows+=rr;states.append(json.loads((dest/'result.json').read_text())['state'])
    with (out/'cells.jsonl').open('w') as f:
        for r in rows:f.write(json.dumps(d.clean(r),allow_nan=False)+'\n')
    if len({(r['matrix'],r['cell_key']) for r in rows})!=len(rows):raise RuntimeError('Duplicate child cell')
    expected=len(jobs)*(250 if args.panel=='flow' else 50)
    if len(rows)!=expected:raise RuntimeError(f'Incomplete child output: {len(rows)}/{expected}')
    state={}
    for k in STATE:
        vals=[s[k] for s in states if s.get(k) is not None];state[k]=float(np.median(vals)) if vals else None
    state.update(panel=args.panel,bundle=args.bundle,matrix_tau_jobs=jobs)
    metrics=score(rows)
    d.write(out/'result.json',dict(metrics=metrics,state=state,cost=8*(time.monotonic()-started)/3600,tracking_url=''))
    d.progress(out,1,**metrics)
if __name__=='__main__':main()
