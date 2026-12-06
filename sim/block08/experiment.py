"""Run only on compute hosts: sampled MLP experiments and tabular controls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import softmax, logsumexp, xlogy
import torch

from .model import (Network, alpha_grid, circular, configure_step, direction,
                    features, kernel, linearization, losses, sampled_counts)
from .n01_reference import Model, formula, trajectory

N, TAU, BATCH = 9, .05, 4096


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
    tmp.replace(path)


class Store:
    def __init__(self):
        self.root=Path(os.environ['LOOP_RUN_DIR'])
        self.root.mkdir(parents=True,exist_ok=True)
        self.run=os.environ['LOOP_RUN_ID']
        self.bucket=None
        uri=os.environ.get('LOOP_GCS_DIR','')
        if uri:
            if not uri.startswith('gs://'):
                raise RuntimeError('Block 8 CPU launch requires its GCS store')
            from google.cloud import storage
            bucket,prefix=uri[5:].split('/',1)
            self.bucket=storage.Client().bucket(bucket)
            self.prefix=prefix.rstrip('/')+'/keep/block08/'

    def put(self,path):
        if self.bucket:
            self.bucket.blob(self.prefix+str(path.relative_to(self.root))).upload_from_filename(str(path))

    def restore(self,path):
        if self.bucket and not path.exists():
            blob=self.bucket.blob(self.prefix+str(path.relative_to(self.root)))
            if blob.exists():
                path.parent.mkdir(parents=True,exist_ok=True)
                blob.download_to_filename(str(path))

    def progress(self,fraction,metrics):
        # Workers use one O_APPEND write per line, so lines cannot interleave.
        line=(json.dumps({'fraction':float(fraction),'metrics':metrics},allow_nan=False)+'\n').encode()
        fd=os.open(self.root/'progress.jsonl',os.O_CREAT|os.O_WRONLY|os.O_APPEND,0o644)
        try:
            os.write(fd,line)
        finally:
            os.close(fd)

    def result(self,metrics,state,tracking_url=None,**kwargs):
        path=self.root/'result.json'
        write_json(path,dict(metrics=metrics,state=state,cost=0.,tracking_url=tracking_url,**kwargs))
        self.put(path)
        print(json.dumps({'metrics':metrics,'tracking_url':tracking_url}),flush=True)


def observation(t,r,x,A):
    p=softmax(x); ap=A@p
    e0=float(ap.max())
    etau=float(TAU*(logsumexp(ap/TAU)-math.log(N)+np.sum(xlogy(p,p*N))))
    return [float(t),e0,etau,float(np.abs(p-1/N).sum()),*p.tolist(),*r.tolist(),*x.tolist()]


def classify(trace,complete=True,sampled=True):
    a=np.asarray(trace)
    tail=a[a[:,0]>=.8*a[-1,0]]
    complete=bool(complete and len(tail)>=10)
    amplitude=float(np.ptp(tail[:,1]))
    h=max(1,len(tail)//2)
    ratio=float(np.ptp(tail[h:,1])/max(np.ptp(tail[:h,1]),1e-15)) if len(tail)>1 else 0.
    if sampled:
        converged=bool(tail[:,3].max()<.01 and amplitude<.01)
        persistent=bool(amplitude>=.01 and .5<ratio<2.)
    else:
        converged=bool(tail[:,3].max()<1e-6 and np.ptp(tail[:,4:13],axis=0).sum()<1e-6)
        persistent=bool(np.ptp(tail[:,4:13],axis=0).sum()>1e-5 and .5<ratio<2.)
    label=('converged' if converged else ('limit cycle' if persistent else 'diverged')) if complete else 'unresolved'
    return dict(label=label,label_resolved=bool(complete),tail_samples=len(tail),
                exploitability_E0=float(tail[:,1].mean()),regularized_gap_Etau=float(tail[:,2].mean()),
                oscillation_amplitude=amplitude,E0_quantile_range=float(np.diff(np.quantile(tail[:,1],[.05,.95]))[0]),
                tail_half_amplitude_ratio=ratio,l1_tail_max=float(tail[:,3].max()),
                policy_range_sum=float(np.ptp(tail[:,4:13],axis=0).sum()),
                min_policy=float(tail[:,4:13].min()))


def save_artifacts(store,stem,trace,row,extra=None):
    directory=store.root/'shared/results/block8'
    directory.mkdir(parents=True,exist_ok=True)
    data=np.asarray(trace)
    np.savez_compressed(directory/(stem+'.npz'),trace=data,
                        columns=np.array(['time','E0','Etau','l1']+[f'p{i}' for i in range(N)]+
                                         [f'r{i}' for i in range(N)]+[f'x{i}' for i in range(N)]))
    write_json(directory/(stem+'.json'),dict(row=row,extra=extra or {}))
    with (directory/(stem+'.csv')).open('w') as f:
        writer=csv.writer(f); writer.writerow(['time','E0','Etau','l1']+[f'p{i}' for i in range(N)])
        writer.writerows(data[:,:13])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(7,2.8))
    axes[0].plot(data[:,0],data[:,1],color='#0072B2',lw=.7)
    axes[0].axvspan(.8*data[-1,0],data[-1,0],alpha=.12,color='#E69F00')
    axes[0].set(xlabel='Policy time (step × iterations)',ylabel=r'Exploitability $E_0$')
    axes[1].plot(data[:,0],data[:,4:13],lw=.5)
    axes[1].set(xlabel='Policy time',ylabel='Response probability')
    fig.suptitle(f"{row.get('optimizer','population')}; alpha={row['alpha']:.4g}; {row['label']}",fontsize=9)
    fig.tight_layout()
    figures=store.root/'shared/figures'; figures.mkdir(parents=True,exist_ok=True)
    for ext in ('png','pdf'):
        path=figures/(stem+'.'+ext); fig.savefig(path,dpi=180); store.put(path)
    plt.close(fig)
    for path in directory.glob(stem+'.*'):
        store.put(path)


def train_worker(config,size):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(config['seed'])
    store=Store(); feat=features(); P=circular(); A=P-.5
    alpha=alpha_grid()[config['point']]
    rnet=Network(feat,size*direction()); xnet=Network(feat,size*direction())
    Kr,Kx=kernel(rnet,feat),kernel(xnet,feat)
    dt,ev=configure_step(Kr,Kx,alpha,TAU,P,config['step_scale'])
    tabular=formula(N,.2,TAU,alpha,1.)
    rate=float(ev.real.max())
    requested=max(100.,30/max(abs(tabular['formula_rate']),1e-12),30/max(abs(rate),1e-12))
    horizon=min(1e6,requested)
    total_steps=int(math.ceil(horizon/dt))
    if config.get('smoke'):
        total_steps=40; horizon=total_steps*dt
    optclass=torch.optim.SGD if config['optimizer']=='sgd' else torch.optim.Adam
    ropt=optclass(rnet.parameters(),lr=alpha*dt)
    xopt=optclass(xnet.parameters(),lr=dt)
    rng=np.random.default_rng(config['seed'])
    stem=f"{config['optimizer']}_{config['point']}_start{size:g}_{store.run}"
    checkpoint=store.root/'checkpoints'/(f'{config["optimizer"]}_{config["point"]}_{size:g}.pt')
    # A later resubmission may extend the wall-time budget without changing dynamics.
    dynamics_config={k:v for k,v in config.items() if k!='budget_h'}
    config_hash=hashlib.sha256(json.dumps({**dynamics_config,'size':size},sort_keys=True).encode()).hexdigest()
    store.restore(checkpoint)
    step=0; elapsed_previous=0.; trace=[]; resumed_from_step=0
    runid=hashlib.sha256((store.run+stem).encode()).hexdigest()[:20]
    if checkpoint.exists():
        saved=torch.load(checkpoint,weights_only=False,map_location='cpu')
        if saved['config_hash']!=config_hash:
            raise RuntimeError('Checkpoint configuration mismatch: refusing to resume changed dynamics')
        rnet.load_state_dict(saved['reward']); xnet.load_state_dict(saved['policy'])
        ropt.load_state_dict(saved['ropt']); xopt.load_state_dict(saved['xopt'])
        rng.bit_generator.state=saved['rng']; torch.set_rng_state(saved['torch_rng'])
        step=saved['step']; trace=saved['trace']; elapsed_previous=saved['elapsed']
        resumed_from_step=step
        runid=saved['wandb_id']
    import wandb
    run=wandb.init(project='cs329h-cycles',mode='online',id=runid,resume='allow',
                   name=stem,config={**config,'size':size,'alpha':alpha,'dt':dt,'horizon':horizon,
                                     'batch':BATCH,'tau':TAU,'initial_kernel_rate':rate},
                   settings=wandb.Settings(init_timeout=90))
    if not run.url or run.settings.mode!='online':
        raise RuntimeError('Online W&B is required; no valid online run URL')
    start=time.monotonic(); last_saved=start; last_log=start
    stride=max(1,min(200,int(math.ceil(total_steps/10000))))
    maxseconds=config['budget_h']*3600-45

    def observe():
        with torch.no_grad():
            r=rnet(feat).numpy(); x=xnet(feat).numpy()
        if not np.isfinite(r).all() or not np.isfinite(x).all():
            raise FloatingPointError('Nonfinite network outputs: numerical failure, not a trajectory label')
        if not trace or trace[-1][0] != step*dt:
            trace.append(observation(step*dt,r,x,A))

    def save():
        checkpoint.parent.mkdir(parents=True,exist_ok=True)
        tmp=checkpoint.with_suffix('.tmp')
        torch.save(dict(config_hash=config_hash,reward=rnet.state_dict(),policy=xnet.state_dict(),
                        ropt=ropt.state_dict(),xopt=xopt.state_dict(),rng=rng.bit_generator.state,
                        torch_rng=torch.get_rng_state(),step=step,trace=trace,
                        elapsed=elapsed_previous+time.monotonic()-start,wandb_id=runid),tmp)
        tmp.replace(checkpoint); store.put(checkpoint)

    observe()
    while step < total_steps:
        if step%100==0 and time.monotonic()-start+elapsed_previous>=maxseconds:
            break
        r=rnet(feat); x=xnet(feat)
        p=x.detach().softmax(0).numpy()
        counts,wins=sampled_counts(p,P,BATCH,rng)
        reward_loss,policy_loss=losses(r,x,counts,wins,TAU)
        ropt.zero_grad(set_to_none=True); xopt.zero_grad(set_to_none=True)
        (reward_loss+policy_loss).backward()
        ropt.step(); xopt.step()
        step+=1
        if step%stride==0:
            observe()
        if step%100==0:
            now=time.monotonic()
            if now-last_log>=10:
                observe(); obs=trace[-1]
                m=dict(start_size=size,step=step,exploitability_E0=obs[1],regularized_gap_Etau=obs[2],
                       policy_time=step*dt,target_policy_time=horizon,loss_reward=float(reward_loss.detach()),
                       loss_policy=float(policy_loss.detach()))
                run.log(m,step=step); store.progress(min(.99,step/total_steps),m); last_log=now
            if now-last_saved>=120:
                observe(); save(); last_saved=now
    observe(); save()
    complete=step>=total_steps and requested<=1e6 and not config.get('smoke')
    row=classify(trace,complete,sampled=True)
    row.update(optimizer=config['optimizer'],point=config['point'],alpha=alpha,start_size=size,
               seed=config['seed'],batch=BATCH,tau=TAU,dt=dt,reward_lr=alpha*dt,steps=step,
               resumed_from_step=resumed_from_step,step_scale=config['step_scale'],smoke=bool(config.get('smoke')),
               requested_horizon=requested,target_horizon=horizon,observed_horizon=step*dt,
               efolds_tabular=step*dt*abs(tabular['formula_rate']),efolds_initial_kernel=step*dt*abs(rate),
               max_real_eigenvalue=rate,tabular_max_real_eigenvalue=tabular['formula_rate'],
               cyclic_share_kappa=1.,budget_exhausted=bool(step<total_steps),horizon_capped=bool(requested>1e6),
               label_agreement=float(row['label_resolved'] and ((row['label']=='converged')==tabular['formula_stable'])),
               label_agreement_upper=float(not row['label_resolved'] or ((row['label']=='converged')==tabular['formula_stable'])),
               cpu_wall_hours=(elapsed_previous+time.monotonic()-start)/3600,tracking_url=run.url,
               control_qualification='requires matched population control; no T4 theorem applies directly to MLP or Adam')
    extra=dict(initial_reward_kernel=Kr.tolist(),initial_policy_kernel=Kx.tolist(),
               final_reward_kernel=kernel(rnet,feat).tolist(),final_policy_kernel=kernel(xnet,feat).tolist(),
               initial_eigenvalues=[[float(v.real),float(v.imag)] for v in ev],
               features=feat.numpy().tolist(),tabular_prediction=tabular)
    save_artifacts(store,stem,trace,row,extra)
    run.summary.update(row); run.finish()
    return row


def control(config):
    """Independent autograd direct-logit ODE vs the n01 population trajectory."""
    torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
    store=Store(); alpha=alpha_grid()[config['point']]
    model=Model(N,.2,TAU,alpha,1.); Q=model.Q
    reference=trajectory((N,.2,TAU,alpha,1.,.001))
    if not reference['solver_success']:
        raise RuntimeError('Reference integration failed: '+reference['solver_message'])
    P=torch.tensor(circular())
    def rhs(t,y):
        r=torch.tensor(Q@y[:8],requires_grad=True)
        x=torch.tensor(Q@y[8:],requires_grad=True)
        p=x.detach().softmax(0); counts=p[:,None]*p[None,:]
        lr,lx=losses(r,x,counts,counts*P,TAU)
        gr,gx=torch.autograd.grad(lr+lx,(r,x))
        return np.r_[-alpha*Q.T@gr.numpy(),-Q.T@gx.numpy()]
    # Nonzero-state check catches errors concealed by the uniform fixed point.
    y=.1*np.random.default_rng(0).normal(size=16)
    error=float(np.max(np.abs(rhs(0,y)-model.rhs(0,y))))
    if error>1e-10:
        raise AssertionError(f'Autograd flow does not reproduce n01: {error}')
    horizon=reference['horizon']; rng=np.random.default_rng(0)
    # Consume n01's direction draw so tail timestamps match its RNG convention.
    rng.normal(size=N)
    tail=.8*horizon+.2*horizon*np.sort(np.r_[0.,rng.uniform(size=4094),1.])
    times=np.unique(np.r_[np.linspace(0,.8*horizon,1000),tail])
    initial=np.tile(.001*(Q.T@direction()),2)
    sol=solve_ivp(rhs,(0,horizon),initial,t_eval=times,method='LSODA',jac=model.jac,rtol=1e-10,atol=1e-12)
    if not sol.success or not np.isfinite(sol.y).all():
        raise RuntimeError('Autograd control failed: '+sol.message)
    trace=[observation(t,Q@z[:8],Q@z[8:],model.A) for t,z in zip(sol.t,sol.y.T)]
    row=classify(trace,True,False)
    # Apply n01's exact operational label using its irregular tail and policy amplitudes.
    p=softmax(Q@sol.y[8:,-4096:],axis=0)
    amplitude=float(np.ptp(p,axis=1).sum())
    residual=float(np.linalg.norm(rhs(horizon,sol.y[:,-1]),ord=np.inf))
    conv=bool(np.abs(p-1/N).sum(axis=0).max()<1e-6 and amplitude<1e-6 and residual<1e-6)
    ratio=float(np.ptp(p[:,2048:],axis=1).sum()/max(np.ptp(p[:,:2048],axis=1).sum(),1e-15))
    label='converged' if conv else ('limit cycle' if amplitude>1e-5 and .5<ratio<2 else 'diverged')
    row.update(alpha=alpha,point=config['point'],optimizer='population autograd',label=label,
               label_agreement=float(label==reference['label']),control_pass=float(label==reference['label']),
               autograd_flow_error=error,reference_label=reference['label'],max_real_eigenvalue=reference['max_real_eigenvalue'],
               cyclic_share_kappa=1.,reference_commit='df8185c5066118b50bfa64d7f4ce1b56e8c1ddf4')
    stem=f"control_{config['point']}_{store.run}"
    save_artifacts(store,stem,trace,row,dict(n01_reference=reference))
    metrics={k:row[k] for k in ('label_agreement','control_pass','oscillation_amplitude','autograd_flow_error')}
    store.progress(1.,metrics); store.result(metrics,row)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--point',choices=('below','lower','center','upper','above'),default='center')
    parser.add_argument('--optimizer',choices=('sgd','adam'),default='sgd')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--budget-h',type=float,default=.5)
    parser.add_argument('--step-scale',type=float,default=1.)
    parser.add_argument('--control',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args(); config=vars(args)
    store=Store(); store.progress(0.,{'point':args.point,'optimizer':args.optimizer})
    if args.control:
        control(config); return
    sizes=(.001,) if args.smoke else (.001,1.)
    with ProcessPoolExecutor(max_workers=len(sizes),mp_context=multiprocessing.get_context('spawn')) as pool:
        futures=[pool.submit(train_worker,config,size) for size in sizes]
        rows=[f.result() for f in futures]
        if args.smoke:
            previous=rows[0]
            rows=[pool.submit(train_worker,config,sizes[0]).result()]
            assert rows[0]['resumed_from_step']==previous['steps']
            assert rows[0]['steps']==previous['steps'], 'Resume repeated already completed updates'
            assert rows[0]['oscillation_amplitude']==previous['oscillation_amplitude']
    small=rows[0]
    names=('label_agreement','label_agreement_upper','oscillation_amplitude')
    metrics={k:small[k] for k in names}
    metrics.update(resolved_share=float(np.mean([r['label_resolved'] for r in rows])),
                   trajectory_count=len(rows),cpu_wall_hours=max(r['cpu_wall_hours'] for r in rows))
    if args.smoke:
        metrics['smoke_pass']=1.
        metrics['checkpoint_resume_pass']=1.
    state={k:small.get(k) for k in ('exploitability_E0','regularized_gap_Etau','max_real_eigenvalue',
                                   'oscillation_amplitude','cyclic_share_kappa','label')}
    state.update(rows=rows,scope='smoke only' if args.smoke else 'sampled neural trajectories',
                 uncertainty='Operational stochastic labels; noise-driven oscillations are not proof of deterministic cycles.',
                 amplitude_ratio_center_outside='Reader must join center and outside rows by optimizer and start size; no ratio from one arm.')
    section=store.root/'shared/results/sections'/f'block8_{args.optimizer}_{args.point}_{store.run}.md'
    section.parent.mkdir(parents=True,exist_ok=True)
    section.write_text(f'''# Block 8: {args.optimizer}, {args.point}

Measured trajectories and kernel matrices are in results/block8/*_{store.run}.json,
with CSV/NPZ traces and figures/*_{store.run}.png and .pdf. W&B: {small['tracking_url']}.
Primary metrics use start size .001; size 1 is an exploratory basin check.
Metrics: {json.dumps(metrics)}.
The common step is fixed from the initial SGD kernel spectrum; Adam uses the
same learning-rate ratio, so a moved edge may also involve finite-step effects.
Require the same-point population-autograd control to match n01's label before
accepting these readings. A missing window calls for the empirical-kernel
follow-up, not a theorem conflict. Initial prior: 65% for center E0 amplitude
at least .01 and 60% for SGD label agreement at least .8; the reader updates
these using all five arms. Unresolved runs have score bounds [0,1] and do not
close this block. Center/outside amplitude ratios require the five-point join.
''')
    store.put(section); store.progress(1.,metrics)
    store.result(metrics,state,small['tracking_url'],artifacts_prefix='keep/block08/shared',
                 accelerator_hours=0.,cpu_wall_hours=metrics['cpu_wall_hours'])


if __name__=='__main__':
    main()
