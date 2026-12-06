"""Compare unchanged historical kernel and checkpointed kernel on failed cells."""
import json, os, platform, argparse
from pathlib import Path
import numpy as np
import scipy, numba, wandb
from scipy.special import softmax
from sim.block07.sample import simulate
from sim.block07.model import tail_stats
from sim.n07b.legacy_model import equilibrium
from sim.n07b.kernel import initialize, advance, rng_get
from sim.n07b.run import read_manifest
from sim.block07.run import Store

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--cell-id',required=True);args=ap.parse_args()
 out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True);store=Store(out)
 run=wandb.init(project='cs329h-cycles',id=os.environ['LOOP_RUN_ID'],mode='online',config={'scope':'replay cause check','cell':args.cell_id})
 assert run.settings.mode=='online' and run.url
 m=read_manifest('gs://marin-us-central1/kaiyuew/research-loop/rloop-73aae347-r1089/shared/results/07b/r1089-manifest.json','4be13dc175a12447959664a1c8bd047b45b41046fd9aae11fea2ffedb1e35180')
 e=next(c for c in m['cells'] if c['cell_id']==args.cell_id);p=e['parameters'];P=np.array(e['P'])
 r,x=equilibrium(P,p['tau'],p['lam'],p['algorithm']);d=np.random.default_rng(0).normal(size=len(P));d-=d.mean();d/=np.linalg.norm(d)
 initial_r=r+p['start']*d;initial_x=x+p['start']*d;rows=[]
 for o in e['observations']:
  h=o['actual_b'];alpha=o['alpha'];B=o['B'];N=o['steps'];first=int(.8*N);stride=max(1,int(np.ceil((N-first)/2000)))
  old,status,_=simulate(P,p['tau'],p['lam'],alpha,B,p['algorithm'],0.,N,0,h,initial_r,initial_x);oldrng=rng_get()
  rr,xx=initialize(initial_r,initial_x,0)
  rr,xx,new,states,newstatus=advance(P,p['tau'],p['lam'],alpha,B,p['algorithm'],h,rr,xx,0,N,first,stride);newrng=rng_get()
  sparse=lambda a:a[::max(1,len(a)//100)]
  row={'source_run':o['run_id'],'B':B,'steps':N,'old_status':int(status),'new_status':int(newstatus),'P_equal':bool(np.array_equal(P,np.array(o['P']))),
   'original_vs_stored_error':float(np.max(abs(sparse(old)-np.array(o['tail_policy'])))),
   'chunked_vs_stored_error':float(np.max(abs(sparse(new)-np.array(o['tail_policy'])))),
   'original_vs_chunked_error':float(np.max(abs(old-new))), 'same_final_rng':oldrng==newrng,
   'original_amplitude':tail_stats(old,np.array(o['fixed_point']))['oscillation_amplitude'],'stored_amplitude':o['oscillation_amplitude'],
   'root':r.tolist(),'logits':x.tolist(),'direction_hex':[float(v).hex() for v in d],'initial_hex':[float(v).hex() for v in initial_x],
   'root_point_error':float(np.max(abs(softmax(x)-np.array(o['fixed_point'])))),'prefixes':[]}
  for steps in [1,2,4,8,16,32,64,128,256,512,1024,2048]:
   a,_,_=simulate(P,p['tau'],p['lam'],alpha,B,p['algorithm'],0.,steps,0,h,initial_r,initial_x)
   rr,xx=initialize(initial_r,initial_x,0);f=int(.8*steps);s=max(1,int(np.ceil((steps-f)/2000)))
   rr,xx,b,_,_=advance(P,p['tau'],p['lam'],alpha,B,p['algorithm'],h,rr,xx,0,steps,f,s)
   row['prefixes'].append({'steps':steps,'error':float(np.max(abs(a-b)))})
  rows.append(row);run.log({'original_vs_stored_error':row['original_vs_stored_error'],'original_vs_chunked_error':row['original_vs_chunked_error']})
  with (out/'progress.jsonl').open('a') as f:f.write(json.dumps({'fraction':len(rows)/len(e['observations']),'metrics':{'checked':len(rows)}})+'\n')
 payload={'cell':e['cell_id'],'parameters':p,'rows':rows,'versions':{'numpy':np.__version__,'scipy':scipy.__version__,'numba':numba.__version__,'machine':platform.machine(),'processor':platform.processor()}}
 path=out/'shared/results/07b'/f'{os.environ["LOOP_RUN_ID"]}-replay-probe.json';path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(payload,indent=2));store.put(path)
 result={'metrics':{'max_reference_error':max(r['original_vs_stored_error'] for r in rows),'max_kernel_difference':max(r['original_vs_chunked_error'] for r in rows),'noise_law_slope':None},'state':{'scope':'diagnostic, not production','artifact':str(path.relative_to(out))},'cost':0.,'tracking_url':run.url}
 run.finish();(out/'result.json').write_text(json.dumps(result));store.put(out/'result.json');print(json.dumps(payload),flush=True)
if __name__=='__main__':main()
