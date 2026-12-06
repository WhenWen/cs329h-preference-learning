"""New horizon/perturbation probes of original mismatches, never replacement scores."""
import argparse,concurrent.futures,json,os,time
from pathlib import Path
import numpy as np
from sim.n16b import driver as d,recover as rr
from sim.n16b.final_read import read_blob

def probe(arg):
    task,old,mode=arg
    model=d.flow.Model(np.array(task['P']),task['tau'],task['lam']);x=np.array(task['x'])
    drift=float(np.linalg.norm(model.flow_rhs(np.r_[task['tau']*x,x],task['alpha'])))
    old=dict(old)
    if mode=='horizon10':old['required_horizon']*=10
    elif mode=='smaller_start':task=dict(task,size=1e-4)
    elif mode=='tight_deviation':task=dict(task,deviation_coordinates=True,rtol=1e-12,atol=1e-15)
    else:task=dict(task,deviation_coordinates=True,prefer_radau=True,rtol=1e-9,atol=1e-12)
    result=rr.flow_cell(task,old,180.)
    result.update(probe=mode,probe_size=task['size'],fixed_point_field_norm=drift,original_agree=False)
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['horizon10','smaller_start','tight_deviation','deviation_radau'],required=True);args=ap.parse_args()
    out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(exist_ok=True);t0=time.monotonic()
    store='gs://marin-us-central1/kaiyuew/research-loop/rloop-73aae347-r6086'
    misses=json.loads(read_blob(store,'resolved-mismatches.json'));records=json.loads((Path(__file__).parent/'final_inputs/records.json').read_text());stores={r['ledger']['id']:r['store'] for r in records};sources=json.loads(d.DATA.read_text());cache={};tasks=[]
    for old in misses:
        key=(old['run'],old['matrix'])
        if key not in cache:cache[key]=json.loads(read_blob(stores[old['run']],f"matrix-{old['matrix']}/fixed-points.json"))
        fp=next(f for f in cache[key] if f['view']=='logit_average' and f['tau_index']==old['tau_index'] and f['lam']==old['lam'] and f['algo']==old['algo'])
        tasks.append((dict(old,P=sources[old['matrix']]['matrices']['logit_average'],x=fp['x']),old,args.mode))
    d.progress(out,0,cells=len(tasks));rows=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=32) as ex:
        for i,r in enumerate(ex.map(probe,tasks)):
            rows.append(r);d.progress(out,(i+1)/len(tasks),cells_done=i+1)
    d.write(out/'probes.json',rows)
    metrics={'label_agreement':d.strict_score(rows),'n_probes':len(rows),'n_agree':sum(bool(r.get('agree')) for r in rows),'n_unresolved':sum(not r.get('resolved') for r in rows)}
    d.write(out/'result.json',dict(metrics=metrics,state={'scope':'New mismatch probes; original 27 resolved failures are unchanged','mode':args.mode,'wall_seconds':time.monotonic()-t0},cost=0.,tracking_url=None));d.progress(out,1,**metrics)
if __name__=='__main__':main()
