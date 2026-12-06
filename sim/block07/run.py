"""Block 7 sharded experiment. All numerics run on Iris CPU hosts."""
import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from scipy.special import softmax
from sim.block07.model import (family,equilibrium,linearization,quantities,
    noise_rms,population,tail_stats,step_matrix)
from sim.block07.sample import simulate,population_map

ALPHAS=np.logspace(-2,4,25)
FAMILIES=[('F1',3,.1,0),('F1',3,.3,0),('F1',5,.1,0),('F1',5,.3,0)]+[('F3',3,0.,k) for k in range(3)]

def cell(task):
    config,alg,ai,start,B,tau,lam,fixed_b,smoke=task
    name,n,c,wi=config; alpha=float(ALPHAS[ai]) if alg=='reward' else 1.
    P=family(name,n,c,wi); r,x=equilibrium(P,tau,lam,alg); pstar=softmax(x)
    J,Q,H,K=linearization(P,tau,lam,alpha,alg,r,x)
    h=.01 if fixed_b or alg!='reward' else min(.01,.1/alpha)
    F=step_matrix(J,H,K,tau,alpha,h,alg)
    flow_re=float(max(np.linalg.eigvals(J).real))
    rate=flow_re if alg=='reward' else float(np.log(max(abs(np.linalg.eigvals(F))))/h)
    required=max(100.,30/max(abs(rate),1e-12)); horizon=min(1e6,required)
    if smoke: horizon=.5
    steps=int(np.ceil(horizon/h)); horizon=steps*h
    noise,radius=noise_rms(P,tau,lam,alpha,B,alg,r,x,h,J,Q,H,K)
    if fixed_b:
        # The ODE is unchanged by the discretization. Reuse the primary
        # population trajectory at read time, instead of computing it twice.
        ps={'label':None,'oscillation_amplitude':None,'l1_distance':None}
    else:
        pop=population(P,tau,lam,alpha,alg,start,horizon,r,x,h)
        ps=tail_stats(pop,pstar)
    d=np.random.default_rng(0).normal(size=n); d-=d.mean(); d/=np.linalg.norm(d)
    t0=time.monotonic()
    tail,status,completed=simulate(P,tau,lam,alpha,B,alg,0.,steps,0,h,r+start*d,x+start*d)
    seconds=time.monotonic()-t0
    base=dict(family=name,n=n,c=c,weight_index=wi,B=B,tau=tau,lam=lam,
              algorithm=alg,alpha=float(ALPHAS[ai]) if alg=='reward' else None,
              start=start,seed=0,nominal_b=.01,actual_b=h,reward_step=alpha*h,
              fixed_b_sensitivity=fixed_b,horizon=horizon,required_horizon=required,
              slow=required>1e6,steps=steps,completed_steps=int(completed),
              max_real_eigenvalue=rate,flow_max_real_eigenvalue=flow_re,
              discrete_radius=radius,linear_noise_rms=noise,
              d4_inverse_sqrt=1/np.sqrt(B*max(abs(rate),1e-300)),
              population_reference_source='join_primary' if fixed_b else 'this_cell',
              population_label=ps['label'],population_amplitude=ps['oscillation_amplitude'],
              population_l1_distance=ps['l1_distance'],
              predicted_label='converged' if rate<0 else 'not converged',
              P=P.tolist(),fixed_point=pstar.tolist(),simulation_seconds=seconds,
              undefined_fit_status=int(status),scope='smoke' if smoke else 'grid')
    if len(tail):
        raw=tail_stats(tail,pstar); adjusted=tail_stats(tail,pstar,noise)
        E0,Et,kappa=quantities(P,tail.mean(0),tau)
        # Mean instantaneous gaps differ from the gap of the average policy.
        gaps=np.array([quantities(P,p,tau)[:2] for p in tail])
        base.update(oscillation_amplitude=raw['oscillation_amplitude'],
                    l1_distance=raw['l1_distance'],rms_distance=raw['rms_distance'],
                    noise_threshold=adjusted['threshold'],raw_label=raw['label'],
                    sampled_label=adjusted['label'],exploitability_E0=float(gaps[:,0].mean()),
                    regularized_gap_Etau=float(gaps[:,1].mean()),
                    average_policy_E0=E0,average_policy_Etau=Et,cyclic_share_kappa=kappa,
                    amplitude_over_linear_noise=(raw['oscillation_amplitude']/noise if noise else None),
                    tail_policy=tail[::max(1,len(tail)//100)].tolist())
    else:
        base.update(raw_label='undefined',sampled_label='undefined',oscillation_amplitude=None,
                    exploitability_E0=None,regularized_gap_Etau=None,cyclic_share_kappa=quantities(P,pstar,tau)[2])
    if status: base['sampled_label']=base['raw_label']='undefined'
    def agrees(label):
        if label in ('undefined','unresolved'): return False
        return (label=='converged')==(rate<0)
    base['label_agreement']=float(agrees(base['sampled_label']) and not base['slow'])
    base['raw_label_agreement']=float(agrees(base['raw_label']) and not base['slow'])
    base['population_reference_agreement']=None if fixed_b else float(
        base['sampled_label'] not in ('undefined','unresolved') and
        ps['label'] not in ('undefined','unresolved') and
        (base['sampled_label']=='converged')==(ps['label']=='converged') and not base['slow'])
    return base

class Store:
    def __init__(self,out):
        self.out=out; self.prefix=os.environ.get('LOOP_GCS_DIR','')
        self.bucket=None
        if self.prefix:
            if not self.prefix.startswith('gs://'): raise RuntimeError('block07 requires cpu GCS pool')
            from google.cloud import storage
            bucket,_,prefix=self.prefix[5:].partition('/')
            self.bucket=storage.Client().bucket(bucket); self.key=prefix.rstrip('/')
    def put(self,path):
        if self.bucket:
            self.bucket.blob(self.key+'/'+str(path.relative_to(self.out))).upload_from_filename(str(path))
    def restore(self,rel):
        path=self.out/rel
        if self.bucket and not path.exists():
            blob=self.bucket.blob(self.key+'/'+str(rel))
            if blob.exists():
                path.parent.mkdir(parents=True,exist_ok=True); blob.download_to_filename(str(path))
        return path

def average(rows,key):
    vals=[r[key] for r in rows if isinstance(r.get(key),(int,float)) and np.isfinite(r[key])]
    return float(np.mean(vals)) if vals else None

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--family',type=int,required=True)
    ap.add_argument('--batch',type=int,choices=[256,4096],required=True)
    ap.add_argument('--tau',type=float,required=True); ap.add_argument('--lam',type=float,required=True)
    ap.add_argument('--workers',type=int,default=8); ap.add_argument('--fixed-b',action='store_true')
    ap.add_argument('--smoke',action='store_true'); args=ap.parse_args()
    out=Path(os.environ['LOOP_RUN_DIR']); runid=os.environ['LOOP_RUN_ID']; out.mkdir(parents=True,exist_ok=True)
    store=Store(out); starttime=time.monotonic(); conf=FAMILIES[args.family]
    tasks=[]
    for alg in ('reward','ipo','dpo'):
        if args.fixed_b and alg!='reward': continue
        indices=(range(13,25) if args.fixed_b else range(25)) if alg=='reward' else [0]
        if args.smoke: indices=[24 if args.fixed_b else 12] if alg=='reward' else [0]
        for ai in indices:
            for init in ((1e-3,) if args.smoke else (1e-3,1.)):
                tasks.append((conf,alg,ai,init,args.batch,args.tau,args.lam,args.fixed_b,args.smoke))
    rows=[]; pending=[]
    for i,task in enumerate(tasks):
        rel=Path('shared/results/07')/f'{runid}-cell-{i:03d}.json'
        path=store.restore(rel)
        if path.exists(): rows.append(json.loads(path.read_text()))
        else: pending.append((i,task,path))
    # Compile once before fork, then share executable code with worker processes.
    P=family(*conf); r=np.zeros(conf[1]); x=r.copy()
    for alg in ('reward','ipo','dpo'):
        simulate(P,args.tau,args.lam,1.,args.batch,alg,0.,5,0,.01,r,x)
    population_map(P,args.tau,args.lam,'ipo',0.,5,.01,r,x)
    def record(row,i,path):
        row['run_id']=runid; row['unique_cell']=i
        path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(row,allow_nan=False)); store.put(path)
        rows.append(row)
        with (out/'progress.jsonl').open('a') as f:
            f.write(json.dumps({'fraction':len(rows)/len(tasks),'metrics':{'label_agreement':average(rows,'label_agreement'),'finished_cells':len(rows)}})+'\n')
        print(json.dumps({k:row.get(k) for k in ('algorithm','alpha','start','sampled_label','label_agreement','simulation_seconds')}),flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(cell,task):(i,path) for i,task,path in pending}
        for future in as_completed(futures):
            i,path=futures[future]; record(future.result(),i,path)
    if not rows: raise RuntimeError('no experiment rows')
    expanded=[]
    for row in rows:
        for alpha in (ALPHAS if row['algorithm']!='reward' else [row['alpha']]):
            rec={k:v for k,v in row.items() if k not in ('tail_policy','P','fixed_point')}
            rec['alpha']=float(alpha); rec['alpha_invariant']=row['algorithm']!='reward'; expanded.append(rec)
    csvpath=out/'shared/results/07'/f'{runid}-cells.csv'
    fields=sorted(set().union(*(r.keys() for r in expanded)))
    with csvpath.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(expanded)
    store.put(csvpath)
    inside=[r for r in rows if r['max_real_eigenvalue']>0]
    outside=[r for r in rows if r['max_real_eigenvalue']<0]
    ain=average(inside,'oscillation_amplitude'); aout=average(outside,'oscillation_amplitude')
    metrics={k:average(expanded,k) for k in ('label_agreement','raw_label_agreement','population_reference_agreement')}
    metrics.update(unique_cell_label_agreement=average(rows,'label_agreement'),
                   reward_label_agreement=average([r for r in rows if r['algorithm']=='reward'],'label_agreement'),
                   undefined_cells=sum(r['undefined_fit_status']!=0 for r in rows),
                   slow_cells=sum(r['slow'] for r in rows),unique_cells=len(rows),grid_rows=len(expanded),
                   oscillation_amplitude_inside=ain,oscillation_amplitude_outside=aout,
                   oscillation_amplitude_ratio_inside_outside=ain/aout if ain is not None and aout else None,
                   label_agreement_optimistic=average(expanded,'label_agreement')+sum(r['slow'] for r in expanded)/len(expanded))
    state={k:average(rows,k) for k in ('exploitability_E0','regularized_gap_Etau','max_real_eigenvalue','oscillation_amplitude','cyclic_share_kappa')}
    state.update(cpu_chip_hours=(time.monotonic()-starttime)/3600*max(1,args.workers/8),
                 artifact_prefix=os.environ.get('LOOP_GCS_DIR'),scope='smoke' if args.smoke else 'grid',
                 noise_adjustment='model-based; see raw_label_agreement for unadjusted evidence',
                 actual_b_min=min(r['actual_b'] for r in rows),expected_B_scaling_ratio=4.)
    result=dict(metrics=metrics,state=state,cost=0.,tracking_url=None)
    resultpath=out/'result.json'; resultpath.write_text(json.dumps(result,allow_nan=False)); store.put(resultpath)
    figpath=out/'shared/figures'/f'block07-{runid}.png'; figpath.parent.mkdir(parents=True,exist_ok=True)
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(5,3.5))
    for alg in ('reward','ipo','dpo'):
        selected=[r for r in rows if r['algorithm']==alg and r.get('oscillation_amplitude') is not None]
        ax.scatter([r['max_real_eigenvalue'] for r in selected],[r['oscillation_amplitude'] for r in selected],label=alg,s=15)
    ax.axvline(0,color='k',linewidth=.6); ax.set_xlabel('Largest real eigenvalue (policy time)')
    ax.set_ylabel('Tail policy RMS amplitude'); ax.legend(); fig.tight_layout()
    fig.savefig(figpath,dpi=200); fig.savefig(figpath.with_suffix('.pdf')); plt.close(fig)
    store.put(figpath); store.put(figpath.with_suffix('.pdf'))
    print(json.dumps(result),flush=True)

if __name__=='__main__': main()
