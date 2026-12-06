"""N13 independent alpha shards. All numerical execution belongs on CPU hosts."""
import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks
from scipy.special import softmax, logsumexp, xlogy, expit

from model import Model
from check import controls
from storage import Store
from labels import classify


def starts(m):
    rng=np.random.default_rng(0)
    result=[]
    for j,size in enumerate(np.geomspace(1e-3,3.,30)):
        # Each reward and logit vector has the requested Euclidean norm.
        d=rng.normal(size=(2,m.n)); d-=d.mean(axis=1,keepdims=True)
        d/=np.linalg.norm(d,axis=1,keepdims=True)
        if j==0:
            d[1]=d[0]
        z=np.concatenate((m.Q.T@(size*d[0]),m.Q.T@(size*d[1])))
        result.append((f'radial-{j:02}',float(size),'radial',z))
    # Near vertices at probability floor 1e-3 and 1e-6; rotations are redundant
    # in F1, so use aligned, zero, and opposed reward starts at the same vertex.
    for floor in [1e-3,1e-6]:
        p=np.full(m.n,floor); p[0]=1-(m.n-1)*floor
        x=np.log(p); x-=x.mean()
        for sign in [-1,0,1]:
            r=sign*3*x/np.linalg.norm(x)
            result.append((f'boundary-{floor:g}-{sign}',float(np.linalg.norm(x)),'boundary',
                           np.concatenate((m.Q.T@r,m.Q.T@x))))
    return result


def alpha_grid(edge):
    base=[(f'grid-{j:02}',float(a),'grid') for j,a in enumerate(edge*np.logspace(-1,1,60))]
    # Separate close-edge points identify local square-root scaling. No exact edge:
    # its algebraic decay cannot be judged by the exponential horizon convention.
    near=[(f'near-{j:02}',float(edge*(1+d)),'near') for j,d in enumerate(
        [-.03,-.01,-.003,-.001,.001,.003,.01,.03])]
    return base+near


def integrate_one(task):
    n,c,tau,alpha,aid,grid_kind,edge_name,edge,start_id,size,start_kind,z0=task
    m=Model(n,c,tau); began=time.monotonic()
    eigen=np.linalg.eigvals(m.jac_zero(alpha)); k=int(np.argmax(eigen.real))
    rate=float(eigen[k].real); omega=float(abs(eigen[k].imag))
    period=2*np.pi/max(omega,1e-9)
    requested=max(100.,30/max(abs(rate),1e-12),100*period)
    horizon=min(requested,1e6)
    capped=requested>horizon
    rec=dict(n=n,c=c,tau=tau,alpha=alpha,alpha_id=aid,grid_kind=grid_kind,edge_name=edge_name,
             edge_alpha=edge,relative_distance=(alpha-edge)/edge,start_id=start_id,start_size=size,
             start_kind=start_kind,max_real_eigenvalue=rate,theory_label='converged' if rate<0 else 'nonconverged',
             requested_horizon=requested,horizon=horizon,slow=capped,efolds=horizon*abs(rate),period_linear=period)
    # No external deadline or solver failure is called scientific divergence.
    def escape(t,z): return 1e4-np.max(np.abs(z))
    escape.terminal=True; escape.direction=-1
    def f(t,z): return m.flow(z,alpha)
    def jac(t,z): return m.jac(z,alpha)
    opts=dict(method='LSODA',rtol=1e-10,atol=1e-12,jac=jac,events=escape)
    sol=solve_ivp(f,(0.,.6*horizon),z0,t_eval=[.6*horizon],**opts)
    if not sol.success or sol.status==1:
        rec.update(label='escape_threshold' if sol.status==1 else 'solver_failure',solver_message=sol.message,
                   label_matches=False,wall_seconds=time.monotonic()-began)
        return rec,[]
    # Broad tail samples estimate final 20% envelopes; dense final periods detect
    # recurrence without relying on a coarse sample interval's alias frequency.
    t_dense=np.linspace(max(.8*horizon,horizon-20*period),horizon,2561)
    ts=np.unique(np.concatenate((np.linspace(.6*horizon,.8*horizon,1001),
                                 np.linspace(.8*horizon,horizon,2001),t_dense)))
    tail=solve_ivp(f,(.6*horizon,horizon),sol.y[:,-1],t_eval=ts,**opts)
    if not tail.success or tail.status==1:
        rec.update(label='escape_threshold' if tail.status==1 else 'solver_failure',solver_message=tail.message,
                   label_matches=False,wall_seconds=time.monotonic()-began)
        return rec,[]
    Z=tail.y; X=m.Q@Z[n-1:]; p=softmax(X,axis=0)
    old=ts<.8*horizon; last=ts>=.8*horizon
    uniform=np.ones(n)/n
    norms=np.linalg.norm(Z,axis=0)
    distance=np.abs(p-uniform[:,None]).sum(0)
    oldamp=float(np.max(np.ptp(p[:,old],axis=1)))
    amp=float(np.max(np.ptp(p[:,last],axis=1)))
    oldnorm=float(np.max(norms[old])); lastnorm=float(np.max(norms[last]))
    drift=(amp-oldamp)/max(amp,oldamp,1e-15)
    speed=float(np.linalg.norm(m.flow(Z[:,-1],alpha)))
    dense_idx=np.searchsorted(ts,t_dense)
    densep=p[:,dense_idx]
    coord=int(np.argmax(np.ptp(densep,axis=1)))
    peaks,_=find_peaks(densep[coord],prominence=max(amp*.05,1e-10))
    intervals=np.diff(t_dense[peaks])
    cv=float(np.std(intervals)/np.mean(intervals)) if len(intervals)>=4 else None
    recurrence=cv is not None and cv<.05
    r_final=m.Q@Z[:n-1,-1]
    unweighted=float(np.max(np.abs((expit(r_final[:,None]-r_final[None,:])-m.P)@p[:,-1])))
    final_eigen=float(np.max(np.linalg.eigvals(m.jac(Z[:,-1],alpha)).real))
    minprob=float(np.min(p[:,last]))
    label=classify(state_norm=lastnorm,distance=float(np.max(distance[last])),
                   amplitude=amp,speed=speed,unweighted_residual=unweighted,
                   final_eigenvalue=final_eigen,minimum_probability=minprob,
                   drift=drift,recurrent=recurrence,capped=capped)
    Ap=m.A@p[:,last]
    e0=np.max(Ap,axis=0)
    et=tau*(logsumexp(Ap/tau,axis=0)-np.log(n))+tau*np.sum(xlogy(p[:,last],n*p[:,last]),axis=0)
    resolved=label in ['converged','limit_cycle_candidate','persistent_oscillation','nonuniform_stationary_candidate']
    rec.update(label=label,resolved=resolved,label_matches=bool(resolved and ((label=='converged')==(rate<0))),
               oscillation_amplitude=amp,previous_amplitude=oldamp,amplitude_drift=drift,
               state_norm_tail_max=lastnorm,previous_state_norm_max=oldnorm,
               reward_absmax=float(np.max(np.abs(m.Q@Z[:n-1,last]))),
               logit_absmax=float(np.max(np.abs(X[:,last]))),
               distance_uniform_l1_max=float(np.max(distance[last])),final_speed=speed,
               period_cv=cv,period_observed=float(np.mean(intervals)) if len(intervals) else None,
               minimum_probability=minprob,unweighted_bt_residual=unweighted,
               final_max_real_eigenvalue=final_eigen,exploitability_E0=float(np.trapezoid(e0,ts[last])/(ts[last][-1]-ts[last][0])),
               regularized_gap_Etau=float(np.trapezoid(et,ts[last])/(ts[last][-1]-ts[last][0])),cyclic_share_kappa=1.,
               wall_seconds=time.monotonic()-began,solver_message=tail.message)
    # Keep enough final periods for independent visual inspection, all starts.
    pick=np.linspace(0,len(t_dense)-1,257,dtype=int)
    samples=[dict(start_id=start_id,alpha_id=aid,t=float(t_dense[j]),p=densep[:,j].tolist()) for j in pick]
    return rec,samples


def write_csv(path,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)


def summarize(rows):
    groups={}
    for r in rows: groups.setdefault(r['alpha_id'],[]).append(r)
    cells=[]
    for aid,rs in groups.items():
        stable=rs[0]['max_real_eigenvalue']<0
        small=[r for r in rs if r['start_kind']=='radial' and r['start_size']<=.002]
        small_converged=any(r['label']=='converged' for r in small)
        candidates=[r for r in rs if r['start_size']>.002 and r['label'] in
                    ['limit_cycle_candidate','persistent_oscillation','nonuniform_stationary_candidate']]
        uncertain=any(r['label'] in ['unresolved','escape_threshold','solver_failure','boundary_slow'] for r in rs)
        cells.append(dict(alpha_id=aid,alpha=rs[0]['alpha'],stable=stable,
                          bistable_candidate=stable and small_converged and bool(candidates),
                          unresolved=uncertain,starts=len(rs),nonuniform_candidates=len(candidates),
                          boundary_slow=any(r['label']=='boundary_slow' for r in rs)))
    resolved=[r for r in rows if r.get('resolved',False)]
    # bistable_cells are measured finite-horizon candidates; certification remains
    # a follow-up. Unknown cells are exposed instead of silently reported negative.
    met=dict(bistable_cells=sum(c['bistable_candidate'] for c in cells),
             unresolved_cells=sum(c['unresolved'] for c in cells),
             boundary_slow_cells=sum(c['boundary_slow'] for c in cells),
             stable_unresolved_cells=sum(c['stable'] and c['unresolved'] for c in cells),
             trajectories=len(rows),alpha_cells=len(cells),
             label_agreement=sum(r['label_matches'] for r in rows)/len(rows),
             resolved_label_agreement=(sum(r['label_matches'] for r in resolved)/len(resolved)) if resolved else None,
             unresolved_trajectories=len(rows)-len(resolved),
             solver_failures=sum(r['label']=='solver_failure' for r in rows),
             slow_trajectories=sum(r['slow'] for r in rows))
    return met,cells


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--n',type=int,required=True); parser.add_argument('--c',type=float,required=True)
    parser.add_argument('--tau',type=float,default=.05); parser.add_argument('--edge',choices=['lower','upper'],required=True)
    parser.add_argument('--shard',type=int,default=0); parser.add_argument('--shards',type=int,default=6)
    parser.add_argument('--workers',type=int,default=16); parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args(); began=time.monotonic()
    if not 0<=args.shard<args.shards: raise ValueError('invalid shard')
    # Every arm qualifies the model before allowing its trajectories to count.
    check=controls()
    m=Model(args.n,args.c,args.tau); edge=m.edges()[args.edge=='upper']
    coeff=m.hopf(edge)
    out=Path(os.environ['LOOP_RUN_DIR']); runid=os.environ['LOOP_RUN_ID']
    resultdir=out/'shared'/'results'/'hopf'; figdir=out/'shared'/'figures'
    resultdir.mkdir(parents=True,exist_ok=True); figdir.mkdir(parents=True,exist_ok=True)
    prefix=f'n{args.n}-c{args.c:g}-{args.edge}-shard{args.shard}-{runid}'
    (resultdir/f'{prefix}-coefficient.json').write_text(json.dumps(dict(n=args.n,c=args.c,tau=args.tau,
        edge=args.edge,alpha=edge,**coeff,qualification=check),indent=2))
    grid=[v for j,v in enumerate(alpha_grid(edge)) if j%args.shards==args.shard]
    init=starts(m)
    if args.smoke:
        # One stable and one unstable setting, including a boundary start.
        grid=[('smoke-outside',edge*.5 if args.edge=='lower' else edge*2,'smoke'),
              ('smoke-inside',edge*1.5 if args.edge=='lower' else edge/1.5,'smoke')]
        init=[init[0],init[20],init[-1]]
    tasks=[(args.n,args.c,args.tau,a,aid,kind,args.edge,edge,sid,size,sk,z)
           for aid,a,kind in grid for sid,size,sk,z in init]
    # Each completed trajectory is checkpointed remotely before marking progress.
    # A preempted host discards its local run directory; restore completed cells
    # from the arm's persistent store without repeating them.
    journal=resultdir/f'{prefix}-rows.jsonl'; tails=resultdir/f'{prefix}-tails.jsonl'
    store=Store(f'n{args.n}-c{args.c:g}-{args.edge}-shard{args.shard}of{args.shards}-smoke{args.smoke}')
    saved=store.restore()
    rows=[entry['row'] for entry in saved]
    journal.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    tails.write_text(''.join(json.dumps(sample)+'\n' for entry in saved for sample in entry['samples']))
    completed={(r['alpha_id'],r['start_id']) for r in rows}
    tasks=[t for t in tasks if (t[4],t[8]) not in completed]
    total=len(tasks)+len(rows)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        future_map={pool.submit(integrate_one,t):t for t in tasks}
        for future in as_completed(future_map):
            row,samples=future.result()
            store.save_task(row,samples)
            rows.append(row)
            with journal.open('a') as f: f.write(json.dumps(row,allow_nan=False)+'\n')
            with tails.open('a') as f:
                for sample in samples: f.write(json.dumps(sample,allow_nan=False)+'\n')
            progress=dict(fraction=len(rows)/total,metrics=dict(completed_trajectories=len(rows),
                oscillation_amplitude=row.get('oscillation_amplitude'),max_real_eigenvalue=row['max_real_eigenvalue']))
            with (out/'progress.jsonl').open('a') as f: f.write(json.dumps(progress)+'\n')
            print(json.dumps(progress),flush=True)
    rows.sort(key=lambda r:(r['alpha_id'],r['start_id']))
    metrics,cells=summarize(rows)
    if metrics['solver_failures']:
        raise RuntimeError(f"{metrics['solver_failures']} integrations failed; raw evidence retained")
    metrics.update(control_max_error=check['control_max_error'],first_lyapunov_coefficient=coeff['l1'])
    write_csv(resultdir/f'{prefix}-trajectories.csv',rows)
    write_csv(resultdir/f'{prefix}-cells.csv',cells)
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(6,4))
    for kind,marker,color in [('radial','o','#0072B2'),('boundary','x','#D55E00')]:
        valid=[r for r in rows if r['start_kind']==kind and 'oscillation_amplitude' in r]
        ax.scatter([r['alpha']/edge for r in valid],[r['oscillation_amplitude'] for r in valid],
                   s=10,alpha=.45,marker=marker,color=color,label=kind)
    ax.axvline(1.,color='black',lw=.8); ax.set_xscale('log'); ax.set_yscale('symlog',linthresh=1e-6)
    ax.set(xlabel='Reward speed / edge speed',ylabel='Largest policy peak-to-peak amplitude',
           title=f'n={args.n}, c={args.c:g}, {args.edge} edge (shard {args.shard})')
    ax.legend(); fig.tight_layout()
    for ext in ['png','pdf']: fig.savefig(figdir/f'{prefix}.{ext}',dpi=180)
    plt.close(fig)
    state={key:max((r.get(key,0.) for r in rows),default=0.) for key in
        ['exploitability_E0','regularized_gap_Etau','max_real_eigenvalue','oscillation_amplitude','cyclic_share_kappa']}
    state.update(hopf_type=coeff['type'],scope='finite-horizon multistart evidence; counts are candidates',
                 first_lyapunov_coefficient=coeff['l1'],unresolved_cells=metrics['unresolved_cells'])
    result=dict(metrics=metrics,state=state,cost=0.,tracking_url=None,
                wall_seconds=time.monotonic()-began,compute_unit_note='CPU-only; zero accelerator-hours',
                artifacts=store.uri+'/keep/',parameters=vars(args))
    (resultdir/f'{prefix}-result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    store.upload_tree(out/'shared')
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result),flush=True)


if __name__=='__main__': main()
