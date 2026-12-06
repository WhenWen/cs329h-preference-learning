"""Frozen F1 grid. Run with bash sim/n01/run.sh, on compute hosts only."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import runpy
import time

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.linalg import helmert
from scipy.special import expit, logsumexp, softmax, xlogy

ALPHAS = np.logspace(-2, 4, 25)
LAMBDAS = (0., .25, .5, .75, 1.)
RTOL, ATOL = 1e-10, 1e-12
CAP = 1e6


def circular(n, c):
    d = (np.arange(n)[None, :] - np.arange(n)[:, None]) % n
    return .5 + c * np.where(d == 0, 0., np.where(d <= (n-1)//2, 1., -1.))


def basis(n):
    return helmert(n, full=False).T


class Model:
    def __init__(self, n, c, tau, alpha, lam):
        self.n, self.tau, self.alpha, self.lam = n, tau, alpha, lam
        self.P = circular(n, c)
        self.A = self.P - .5
        self.Q = basis(n)
        self.m = n-1

    def unpack(self, y):
        r, x = self.Q @ y[:self.m], self.Q @ y[self.m:]
        p = softmax(x)
        mu = (1-self.lam)/self.n + self.lam*p
        S = expit(r[:,None]-r[None,:])
        return r,x,p,mu,S

    def rhs(self, t, y):
        r,x,p,mu,S = self.unpack(y)
        g = mu*((S-self.P)@mu)
        return np.concatenate((-self.alpha*(self.Q.T@g), y[:self.m]/self.tau-y[self.m:]))

    def jac(self, t, y):
        r,x,p,mu,S = self.unpack(y)
        W = np.outer(mu,mu)*S*(1-S)
        H = np.diag(W.sum(axis=1))-W
        Dmu = np.diag((S-self.P)@mu)+mu[:,None]*(S-self.P)
        K = self.lam*Dmu@(np.diag(p)-np.outer(p,p))
        I = np.eye(self.m)
        return np.block([[-self.alpha*self.Q.T@H@self.Q, -self.alpha*self.Q.T@K@self.Q],
                         [I/self.tau,-I]])


def formula(n,c,tau,alpha,lam):
    beta = float(np.max(np.abs(np.linalg.eigvals(circular(n,c)-.5).imag)))
    u = alpha/(4*n)
    omega = 4*lam*beta/(n*tau)
    rate = (-(u+1)+np.sqrt(complex((u-1)**2,4*u*omega)).real)/2
    low = high = None
    if omega > 2:
        # Reciprocal roots avoid cancellation for narrow/very wide windows.
        high_u = (omega**2-2+omega*math.sqrt(omega**2-4))/2
        low, high = 4*n/high_u, 4*n*high_u
    return dict(beta_max=beta,u=u,omega=omega,formula_rate=float(rate),
                formula_stable=bool(omega**2 < (u+1)**2/u),
                alpha_edge_low=low,alpha_edge_high=high)


def observation_times(horizon, rng):
    # Compute interior samples separately and set endpoints exactly: summing
    # .8*T + .2*T can round above T, making solve_ivp reject the entire cell.
    interior = horizon * (.8 + .2 * np.sort(rng.uniform(size=4094)))
    return np.r_[.8*horizon, interior, horizon]


def trajectory(task):
    n,c,tau,alpha,lam,size = task
    begin = time.monotonic()
    model = Model(n,c,tau,alpha,lam)
    spec = np.linalg.eigvals(model.jac(0,np.zeros(2*(n-1))))
    rate = float(spec.real.max())
    requested = 30/abs(rate) if rate != 0 else float('inf')
    horizon = min(CAP,max(100.,requested))
    rng = np.random.default_rng(0)
    direction = rng.normal(size=n)
    direction -= direction.mean()
    direction /= np.linalg.norm(direction)
    y0 = np.tile(size*(model.Q.T@direction),2)
    f = formula(n,c,tau,alpha,lam)
    row = dict(n=n,c=c,tau=tau,alpha=alpha,lam=lam,start_size=size,
               **f,max_real_eigenvalue=rate,horizon=horizon,
               requested_horizon=requested if np.isfinite(requested) else None,
               efolds=horizon*abs(rate),slow=bool(requested>CAP),
               jacobian_match=bool((rate<0)==f['formula_stable']),
               jacobian_rate_error=abs(rate-f['formula_rate']))
    # Independent, irregular tail observation times prevent exact stroboscopic aliasing.
    tail_times = observation_times(horizon, rng)
    try:
        sol = solve_ivp(model.rhs,(0,horizon),y0,method='LSODA',jac=model.jac,
                        rtol=RTOL,atol=ATOL,t_eval=tail_times)
        if not sol.success or sol.y.shape[1] != len(tail_times) or not np.isfinite(sol.y).all():
            raise RuntimeError(sol.message)
        logits = model.Q@sol.y[n-1:]
        p = softmax(logits,axis=0)
        ap = model.A@p
        distance = np.abs(p-1/n).sum(axis=0)
        amplitude = float(np.ptp(p,axis=1).sum())
        E0 = ap.max(axis=0)
        Etau = tau*(logsumexp(ap/tau,axis=0)-math.log(n)) + tau*np.sum(xlogy(p,p*n),axis=0)
        residual = float(np.linalg.norm(model.rhs(horizon,sol.y[:,-1]),ord=np.inf))
        # Thresholds apply to the observed tail, never to the predicted sign.
        converged = bool(distance.max()<1e-6 and amplitude<1e-6 and residual<1e-6)
        amp1 = float(np.ptp(p[:,:2048],axis=1).sum())
        amp2 = float(np.ptp(p[:,2048:],axis=1).sum())
        ratio = amp2/max(amp1,1e-15)
        persistent = amplitude>1e-5 and .5<ratio<2.
        label = 'converged' if converged else ('limit cycle' if persistent else 'diverged')
        # "limit cycle" is the preregistered operational oscillation label, not proof of periodicity.
        row.update(label=label,solver_success=True,solver_message=sol.message,
                   exploitability_E0=float(E0.mean()),exploitability_E0_final=float(E0[-1]),
                   regularized_gap_Etau=float(Etau.mean()),regularized_gap_Etau_final=float(Etau[-1]),
                   l1_distance=float(distance[-1]),l1_tail_max=float(distance.max()),
                   oscillation_amplitude=amplitude,tail_half_amplitude_ratio=ratio,
                   residual=residual,tail_state_norm_max=float(np.abs(sol.y).max()),
                   tail_min_policy=float(p.min()),cyclic_share_kappa=1.,
                   nfev=int(sol.nfev),njev=int(sol.njev),tail_samples=len(tail_times),
                   final_centered_coordinates=sol.y[:,-1].tolist())
        row['label_match'] = bool(converged==f['formula_stable'])
    except Exception as e:
        # A numerical failure is never counted as a scientific divergence.
        row.update(label='solver_failure',solver_success=False,solver_message=repr(e),label_match=False)
    row['wall_seconds'] = time.monotonic()-begin
    return row


def boundary_record(group):
    g = group.sort_values('alpha')
    assert len(g)==25
    expected = ~g.formula_stable.to_numpy(dtype=bool)
    observed = (g.label!='converged').to_numpy(dtype=bool)
    valid = g.solver_success.to_numpy(dtype=bool)
    # Match the count of transitions as well as their locations; empty windows
    # count only if all labels agree. An edge outside the grid is censored.
    pred_edges=np.flatnonzero(np.diff(expected.astype(int)))
    obs_edges=np.flatnonzero(np.diff(observed.astype(int)))
    matched=bool(valid.all() and expected[0]==observed[0] and expected[-1]==observed[-1]
                 and len(pred_edges)==len(obs_edges)
                 and np.all(np.abs(pred_edges-obs_edges)<=1))
    return dict(n=int(g.n.iloc[0]),c=float(g.c.iloc[0]),tau=float(g.tau.iloc[0]),
                lam=float(g.lam.iloc[0]),start_size=float(g.start_size.iloc[0]),
                boundary_match=matched,predicted_edges=pred_edges.tolist(),observed_edges=obs_edges.tolist(),
                has_interior_boundary=bool(len(pred_edges)),
                slow=bool(g.slow.any()),solver_success=bool(valid.all()))


def summarize(frame):
    small = frame[frame.start_size==.001]
    large = frame[frame.start_size==1.]
    boundaries = [boundary_record(g) for _,g in frame.groupby(['n','c','tau','lam','start_size'])]
    b=pd.DataFrame(boundaries)
    metrics={
        'label_agreement':float(small.label_match.mean()),
        'label_agreement_large':float(large.label_match.mean()),
        'jacobian_agreement':float(small.jacobian_match.mean()),
        'boundary_match_share':float(b[(b.start_size==.001)&(b.lam==1)].boundary_match.mean()),
        'boundary_match_share_mixed':float(b[(b.start_size==.001)&(b.lam<1)].boundary_match.mean()),
        'jacobian_max_rate_error':float(small.jacobian_rate_error.max()),
        'solver_success_share':float(frame.solver_success.mean()),
        'slow_share':float(small.slow.mean()),'trajectory_count':int(len(frame)),
    }
    for suffix,g in [('',small),('_large',large),('_onpolicy',small[small.lam==1]),('_mixed',small[small.lam<1])]:
        metrics['label_agreement'+suffix]=float(g.label_match.mean())
        metrics['label_agreement'+suffix+'_slow_lower']=float((g.label_match & ~g.slow).mean())
        metrics['label_agreement'+suffix+'_slow_upper']=float((g.label_match | g.slow).mean())
    metrics['boundary_match_share_slow_lower']=float((b[(b.start_size==.001)&(b.lam==1)].boundary_match & ~b[(b.start_size==.001)&(b.lam==1)].slow).mean())
    metrics['boundary_match_share_slow_upper']=float((b[(b.start_size==.001)&(b.lam==1)].boundary_match | b[(b.start_size==.001)&(b.lam==1)].slow).mean())
    for suffix,selected in [('_mixed',b[(b.start_size==.001)&(b.lam<1)]),
                            ('_large',b[(b.start_size==1)&(b.lam==1)]),
                            ('_mixed_large',b[(b.start_size==1)&(b.lam<1)])]:
        metrics['boundary_match_share'+suffix]=float(selected.boundary_match.mean())
        metrics['boundary_match_share'+suffix+'_slow_lower']=float((selected.boundary_match & ~selected.slow).mean())
        metrics['boundary_match_share'+suffix+'_slow_upper']=float((selected.boundary_match | selected.slow).mean())
    state={name:float(frame[name].max()) for name in
           ['exploitability_E0','regularized_gap_Etau','max_real_eigenvalue','oscillation_amplitude','cyclic_share_kappa'] if name in frame}
    state['aggregation']='Maximum over all trajectories; full per-cell state is in CSV.'
    return metrics,state,boundaries


class Store:
    def __init__(self):
        self.root=Path(os.environ['LOOP_RUN_DIR'])
        self.root.mkdir(parents=True,exist_ok=True)
        self.run=os.environ.get('LOOP_RUN_ID','manual')
        self.bucket=None
        prefix=os.environ.get('LOOP_GCS_DIR','')
        if prefix.startswith('gs://'):
            from google.cloud import storage
            name,self.prefix=prefix[5:].split('/',1)
            self.bucket=storage.Client().bucket(name)
        elif prefix:
            raise ValueError('n01 requires the CPU GCS pool: '+prefix)

    def put(self,path):
        if self.bucket:
            self.bucket.blob(self.prefix.rstrip('/')+'/keep/'+str(path.relative_to(self.root))).upload_from_filename(str(path))

    def restore(self):
        if self.bucket:
            base=self.prefix.rstrip('/')+'/keep/checkpoints/'
            for blob in self.bucket.list_blobs(prefix=base):
                path=self.root/'checkpoints'/blob.name[len(base):]
                path.parent.mkdir(parents=True,exist_ok=True)
                blob.download_to_filename(str(path))

    def progress(self,fraction,metrics):
        with (self.root/'progress.jsonl').open('a') as f:
            f.write(json.dumps(dict(fraction=fraction,metrics=metrics))+'\n')

    def result(self,metrics,state,**extra):
        payload=dict(metrics=metrics,state=state,cost=0.,tracking_url=None,**extra)
        path=self.root/'result.json'
        path.write_text(json.dumps(payload,indent=2,allow_nan=False))
        self.put(path)
        print(json.dumps(metrics),flush=True)


def plot(frame,destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(8,3.3),sharey=True)
    for ax,size in zip(axes,(.001,1.)):
        g=frame[frame.start_size==size]
        for label,color,marker in [('converged','#0072B2','o'),('limit cycle','#D55E00','^'),('diverged','#CC79A7','x'),('solver_failure','black','x')]:
            h=g[g.label==label]
            ax.scatter(h.u,h.omega,s=13,c=color,marker=marker,label=label,alpha=.7)
        us=np.geomspace(frame.u.min(),frame.u.max(),500)
        ax.plot(us,(us+1)/np.sqrt(us),'k-',lw=1,label='T4(c) / D1 boundary')
        ax.set(xscale='log',xlabel=r'$u=\alpha/(4n)$',title=f'Start size {size:g}',ylim=(-.15,float(frame.omega.max())*1.15+.3))
    axes[0].set_ylabel(r'$\omega=4\lambda\beta_{max}/(n\tau)$')
    axes[1].legend(fontsize=6,loc='upper right')
    fig.tight_layout()
    for ext in ('png','pdf'):
        fig.savefig(str(destination)+'.'+ext,dpi=200,bbox_inches='tight')
    plt.close(fig)


def control(store,smoke=False):
    from sim.n01.test_contract import check,check_aggregation
    check_aggregation()
    errors,rows=check()
    metrics=dict(control_pass=1.,jacobian_agreement=1.,boundary_match_share=1.,
                 label_agreement=float(np.mean([r['label_match'] for r in rows])),
                 jacobian_fd_max_error=max(errors))
    artifact=store.root/'shared/results/block1'/f'control_{store.run}.json'
    artifact.parent.mkdir(parents=True,exist_ok=True)
    artifact.write_text(json.dumps(dict(rows=rows,jacobian_errors=errors,trajectory_measurement_source='r0018'),indent=2))
    store.put(artifact)
    if not smoke:
        captured=io.StringIO()
        with contextlib.redirect_stdout(captured):
            runpy.run_path('sim/check.py')
            runpy.run_path('sim/check2.py')
        text=captured.getvalue()
        original=artifact.with_suffix('.txt')
        original.write_text(text)
        store.put(original)
        # Reproduce original script outputs and check numerical identities/rates.
        import re
        slopes=[float(x) for x in re.findall(r'\|p_DPO - p_IPO\(tau/4\)\|_1 = ([0-9.e+-]+)',text)]
        assert len(slopes)==3 and all(5<slopes[i]/slopes[i+1]<10 for i in range(2)),text
        identities=re.findall(r'dE/dt numeric ([+\-0-9.]+)  formula ([+\-0-9.]+)',text)
        assert len(identities)==3 and all(abs(float(a)-float(b))<2e-7 for a,b in identities),text
        assert text.count('T1 order match: True')==3,text
        metrics['check2_cubic_ratio_min']=min(slopes[i]/slopes[i+1] for i in range(2))
    store.progress(1.,metrics)
    store.result(metrics,dict(exploitability_E0=max(r['exploitability_E0'] for r in rows),
                  regularized_gap_Etau=max(r['regularized_gap_Etau'] for r in rows),
                  max_real_eigenvalue=max(r['max_real_eigenvalue'] for r in rows),
                  oscillation_amplitude=max(r['oscillation_amplitude'] for r in rows),cyclic_share_kappa=1.),
                  qualification='Control only; grid readings require this control to pass.')


def download_json(uri):
    from google.cloud import storage
    if not uri.startswith('gs://'):
        raise ValueError('Expected GCS URI: '+uri)
    bucket,key=uri[5:].split('/',1)
    return json.loads(storage.Client().bucket(bucket).blob(key).download_as_bytes())


def qualified_control(source):
    result=download_json(source.rstrip('/')+'/keep/result.json')
    assert result['metrics']['control_pass']==1., 'Unqualified control'
    # Discover the control artifact rather than assume a resubmission's run ID.
    from google.cloud import storage
    name,prefix=source[5:].split('/',1)
    bucket=storage.Client().bucket(name)
    blobs=list(bucket.list_blobs(prefix=prefix.rstrip('/')+'/keep/shared/results/block1/control_'))
    records=[b for b in blobs if b.name.endswith('.json')]
    assert len(records)==1, [b.name for b in records]
    payload=json.loads(records[0].download_as_bytes())
    return result,payload,blobs


def reuse_control(store,source):
    from sim.n01.test_contract import check_aggregation
    check_aggregation()
    result,payload,blobs=qualified_control(source)
    for blob in blobs:
        path=store.root/'shared/results/block1'/Path(blob.name).name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(blob.download_as_bytes())
        store.put(path)
    # Verify plot rendering using real control trajectories, without rerunning them.
    figure=store.root/'shared/figures'/('control_'+store.run)
    figure.parent.mkdir(parents=True,exist_ok=True)
    plot(pd.DataFrame(payload['rows']),figure)
    for path in figure.parent.glob(figure.name+'.*'):
        store.put(path)
    store.progress(1.,result['metrics'])
    store.result(result['metrics'],result['state'],measurement_source=source,
                 note='Reuses the completed control; checks aggregation fixtures and figure rendering.')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--control',action='store_true')
    parser.add_argument('--reuse-control')
    parser.add_argument('--control-source')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--n',type=int,choices=(3,5,9))
    parser.add_argument('--tau',type=float,choices=(.05,.1,.3))
    parser.add_argument('--c',type=float,choices=(.05,.1,.2,.3,.45))
    parser.add_argument('--workers',type=int,default=16)
    args=parser.parse_args()
    store=Store()
    store.progress(0.,{})
    if args.reuse_control:
        reuse_control(store,args.reuse_control)
        return
    if args.control or args.smoke:
        control(store,args.smoke)
        return
    if any(v is None for v in (args.n,args.tau,args.c)):
        parser.error('grid requires --n --tau --c')
    store.restore()
    tasks=[(args.n,args.c,args.tau,float(a),lam,s) for a in ALPHAS for lam in LAMBDAS for s in (.001,1.)]
    checkpoint=store.root/'checkpoints'
    checkpoint.mkdir(exist_ok=True)
    rows=[]
    pending=[]
    reused={}
    if args.control_source:
        _,payload,_=qualified_control(args.control_source)
        for row in payload['rows']:
            key=tuple(row[k] for k in ('n','c','tau','alpha','lam','start_size'))
            reused[key]=dict(row,measurement_source=args.control_source)
    for task in tasks:
        key=hashlib.sha256(json.dumps(task).encode()).hexdigest()[:20]
        path=checkpoint/(key+'.json')
        if task in reused and not path.exists():
            path.write_text(json.dumps(reused[task],allow_nan=False))
            store.put(path)
        if path.exists():
            row=json.loads(path.read_text())
            if row['solver_success']:
                rows.append(row)
                continue
        pending.append((task,path))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(trajectory,task):path for task,path in pending}
        for future in as_completed(futures):
            row=future.result()
            path=futures[future]
            path.write_text(json.dumps(row,allow_nan=False))
            store.put(path)
            rows.append(row)
            store.progress(len(rows)/len(tasks),dict(completed=len(rows),solver_failures=sum(not r['solver_success'] for r in rows)))
    frame=pd.DataFrame(rows).sort_values(['alpha','lam','start_size'])
    metrics,state,boundaries=summarize(frame)
    stem=f'f1_n{args.n}_tau{args.tau:g}_c{args.c:g}_{store.run}'
    table=store.root/'shared/results/block1'/f'{stem}.csv'
    table.parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(table,index=False)
    table.with_suffix('.json').write_text(json.dumps(dict(metrics=metrics,state=state,boundaries=boundaries),indent=2,allow_nan=False))
    figure=store.root/'shared/figures'/stem
    figure.parent.mkdir(parents=True,exist_ok=True)
    plot(frame,figure)
    section=store.root/'shared/results/sections'/f'block1_{stem}.md'
    section.parent.mkdir(parents=True,exist_ok=True)
    section.write_text(f'''# Block 1 shard {stem}

Measured: {len(frame)} trajectories, all 25 alpha values, five lambda values and two starts.
Population two-timescale flow; n={args.n}, c={args.c}, tau={args.tau}. LSODA rtol={RTOL:g}, atol={ATOL:g}.
Horizon max(100,30/|max Re eigenvalue|), capped at 1e6. Capped cells are flagged slow and counted both ways.
The fixed direction is default_rng(0).normal(n), centered and unit-normalized; both r and x use it.
The limit-cycle label means persistent tail oscillation (not a mathematical claim of periodicity).
Convergence requires tail max L1 distance, policy range sum, and final vector-field infinity norm all <1e-6.
Oscillation requires range sum >1e-5 and last-half / first-half range between 0.5 and 2.
Other nonconverged trajectories are labeled diverged; solver failures are separate and invalidate the arm.
Boundaries match if all transitions match within one alpha index and endpoint labels agree; absent windows must agree too.
The formula predicts local stability only; size-1 agreement is an exploratory basin check.

Measured metrics: `{json.dumps(metrics,sort_keys=True)}`.
Derived prediction: T4(c), with omega scaled by lambda for D1.
Prior confidence: 95% Jacobian correctness, 80% at least 95% small-start trajectory agreement (theory.md).
Posterior assessment belongs to the reader after the control and every shard finish; no result is a proof.
Data: `results/block1/{stem}.csv`; figure: `figures/{stem}.png` and `.pdf`.
Control qualification is required before these readings count as scientific evidence.
''')
    for path in (store.root/'shared').rglob('*'):
        if path.is_file():
            store.put(path)
    if not frame.solver_success.all():
        raise RuntimeError('Numerical failures saved for diagnosis; not a valid completed grid arm')
    store.result(metrics,state,artifacts_prefix='keep/shared',boundaries=boundaries)


if __name__=='__main__':
    main()
