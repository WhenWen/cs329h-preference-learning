"""Block 3 arm: exact spectra plus both-start nonlinear trajectories on frozen cells.

Raw artifacts are under LOOP_RUN_DIR/shared/results/block3 and mirrored to LOOP_GCS_DIR.
Reader must copy these artifacts to the campaign's shared directory before citing numbers.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.special import softmax
from scipy.signal import find_peaks
from core import ALPHAS, LAMBDAS, family, basis, hodge, fixed_point, flow, jacobian, components, gaps


def simulate(task):
    P = np.asarray(task['P'])
    r = np.asarray(task['r'])
    tau,lam,a = task['tau'],task['lam'],task['alpha']
    V = basis(len(P))
    d = V.shape[1]
    zstar = np.r_[V.T@r,V.T@(r/tau)]
    J = jacobian(zstar,P,tau,lam,a,V)
    eig = np.linalg.eigvals(J)
    m = float(eig.real.max())
    # A numerical sign unresolved at this tolerance is not called a window.
    sign_tol = max(1e-10,100*np.finfo(float).eps*np.linalg.norm(J,2))
    unstable, spectral_slow = bool(m>sign_tol), bool(abs(m)<=sign_tol)
    horizon_raw = 30/max(abs(m),1e-300)
    cap = task.get('horizon_cap',1e6)
    horizon = task.get('horizon_override',min(cap,max(100.,horizon_raw)))
    slow = bool(spectral_slow or horizon_raw>horizon)
    direction = np.random.default_rng(0).normal(size=len(P))
    direction -= direction.mean()
    direction /= np.linalg.norm(direction)
    direction = V.T@direction
    rows, traces = [], []
    for size in task.get('starts',[1e-3,1.]):
        z0 = zstar+size*np.r_[direction,direction]
        # 801 samples cover the full last 20%; adaptive LSODA steps still resolve
        # all oscillations internally. A second sampling below tests aliasing.
        ts = np.r_[0.,np.linspace(.8*horizon,horizon,801)]
        fine_t = np.linspace(.8*horizon,horizon,4097)
        eval_t = np.unique(np.r_[ts,fine_t])
        if task.get('record_growth',False):
            eval_t = np.unique(np.r_[eval_t,np.geomspace(min(1e-5,horizon),horizon,257)])
        fun = lambda t,z: flow(z,P,tau,lam,a,V)
        jac = lambda t,z: jacobian(z,P,tau,lam,a,V)
        def escaped(t,z):
            return 1e6-np.linalg.norm(z)
        escaped.terminal = True
        escaped.direction = -1
        start = time.monotonic()
        sol = solve_ivp(fun,[0,horizon],z0,method=task.get('method','LSODA'),jac=jac,
                        rtol=1e-10,atol=1e-12,t_eval=eval_t,events=escaped,dense_output=False)
        if not sol.success:
            raise RuntimeError(f'Integration failed {task["key"]}, size={size}: {sol.message}')
        diverged = bool(len(sol.t_events[0]))
        if diverged:
            sample = sol.y_events[0][-1][:,None]
            times = sol.t_events[0][-1:]
        else:
            times = ts[1:]
            sample = sol.y[:,np.searchsorted(eval_t,ts[1:])]
        ps = softmax(V@sample[d:,:],axis=0)
        pstar = softmax(r/tau)
        dist = np.sum(abs(ps-pstar[:,None]),axis=0)
        amplitude = float(np.max(np.ptp(ps,axis=1)))
        full_distance = float(np.max(np.linalg.norm(sample-zstar[:,None],axis=0)))
        final_residual = float(np.max(abs(fun(times[-1],sample[:,-1]))))
        converged = bool(full_distance<1e-5 and dist.max()<1e-7)
        periodic = False
        recurrence = None
        period = None
        if amplitude>1e-6 and len(times)>20:
            # Resample the tail at 4097 points before assigning a period. Peaks
            # must repeat in time, amplitude, and the entire policy vector.
            fine_p = softmax(V@sol.y[d:,np.searchsorted(eval_t,fine_t)],axis=0)
            channel = int(np.argmax(np.ptp(fine_p,axis=1)))
            peaks,_ = find_peaks(fine_p[channel],prominence=amplitude*.1)
            if len(peaks)>=5:
                peaks = peaks[-8:]
                periods = np.diff(fine_t[peaks])
                recurrence = float(np.max(np.sum(abs(fine_p[:,peaks[1:]]-fine_p[:,peaks[:-1]]),axis=0)))
                period = float(np.mean(periods))
                periodic = bool(np.std(periods)/period<.05 and recurrence<max(1e-5,.05*amplitude))
        label = 'diverged' if diverged else 'converged' if converged else 'limit cycle' if periodic else 'unresolved'
        matches = (label=='converged') if not unstable else (label in ('limit cycle','diverged'))
        uncertain = slow or label=='unresolved'
        growth = float(np.max(np.linalg.norm(sol.y-zstar[:,None],axis=0))/(np.sqrt(2)*size))
        c5_neutral = bool(abs(m)<=1e-8*np.linalg.norm(J,2))
        growth_confirmed = bool(unstable and size==1e-3 and growth>=100 and not c5_neutral)
        c5_agreement = bool(not c5_neutral and ((matches and not uncertain) or growth_confirmed))
        e0,et = gaps(ps[:,-1],P,tau)
        row = {k:v for k,v in task.items() if k not in ('P','r','key','starts')}
        row.update(start_size=size,max_real_eigenvalue=m,spectral_sign_tolerance=sign_tol,
                   unstable=unstable,slow=slow,horizon=horizon,horizon_required=horizon_raw,
                   label=label,agreement_lower=int(matches and not uncertain),
                   agreement_upper=int(matches or uncertain),exploitability_E0=e0,
                   regularized_gap_Etau=et,oscillation_amplitude=amplitude,
                   l1_distance_final=float(dist[-1]),l1_distance_tail_max=float(dist.max()),
                   centered_state_distance_tail_max=full_distance,final_flow_residual=final_residual,
                   recurrence_error=recurrence,period=period,nfev=int(sol.nfev),njev=int(sol.njev),
                   elapsed_seconds=time.monotonic()-start,
                   c5_neutral=c5_neutral,growth_factor=growth,c5_growth_confirmed=growth_confirmed,
                   agreement_c5=int(c5_agreement),
                   eigenvalues=json.dumps([[float(e.real),float(e.imag)] for e in eig]))
        rows.append(row)
        take = np.linspace(0,len(times)-1,min(32,len(times))).astype(int)
        traces.append({'key':task['key'],'start_size':size,'t':times[take].tolist(),'p':ps[:,take].T.tolist(),
                       'z_final':sample[:,-1].tolist(),'t_final':float(times[-1])})
    return {'key':task['key'],'rows':rows,'traces':traces}


def storage():
    uri = os.environ.get('LOOP_GCS_DIR','')
    if not uri:
        return None,None
    if not uri.startswith('gs://'):
        raise RuntimeError('Block 3 CPU artifacts require the campaign gs:// store')
    from google.cloud import storage as gcs
    bucket,_,prefix = uri[5:].partition('/')
    return gcs.Client().bucket(bucket),prefix.rstrip('/')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind',choices=['F4','BT','probit'],default='F4')
    ap.add_argument('--kappa',type=float,default=.5)
    ap.add_argument('--strength',type=float,default=1)
    ap.add_argument('--tau',type=float,default=.1)
    ap.add_argument('--draw-start',type=int,default=0)
    ap.add_argument('--draw-count',type=int,default=5)
    ap.add_argument('--workers',type=int,default=16)
    ap.add_argument('--chips',type=int,default=2)
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--reuse-store',default=None)
    args = ap.parse_args()
    started = time.monotonic()
    run = os.environ['LOOP_RUN_ID']
    out = Path(os.environ['LOOP_RUN_DIR'])
    raw = out/'shared'/'results'/'block3'
    raw.mkdir(parents=True,exist_ok=True)
    figures = out/'shared'/'figures'
    figures.mkdir(parents=True,exist_ok=True)
    bucket,prefix = storage()
    def upload(path):
        if bucket is not None:
            rel = str(path.relative_to(out))
            bucket.blob(prefix+'/'+rel).upload_from_filename(str(path))
    def progress(fraction,metrics):
        with (out/'progress.jsonl').open('a') as f:
            f.write(json.dumps({'fraction':fraction,'metrics':metrics})+'\n')
        print(json.dumps({'fraction':fraction,'metrics':metrics}),flush=True)
    progress(0,{})
    checkpoints = raw/'checkpoint.json'
    completed = {}
    if bucket is not None:
        blob = bucket.blob(prefix+'/'+str(checkpoints.relative_to(out)))
        if blob.exists():
            completed = json.loads(blob.download_as_text())
    if args.reuse_store:
        from google.cloud import storage as gcs
        source_bucket,_,source_prefix = args.reuse_store.removeprefix('gs://').partition('/')
        source = gcs.Client().bucket(source_bucket)
        blob = source.blob(source_prefix.rstrip('/')+'/shared/results/block3/checkpoint.json')
        reused = json.loads(blob.download_as_text())
        for key, value in reused.items():
            for row in value['rows']:
                assert row['kind']==args.kind and row['strength']==args.strength and row['tau']==args.tau
                assert row['kappa_target']==(args.kappa if args.kind=='F4' else None)
                row['reused_from_store'] = args.reuse_store
            completed.setdefault(key,value)
    tasks, matrices = [], []
    for draw in range(args.draw_start,args.draw_start+args.draw_count):
        P,Y,truth = family(args.kind,args.kappa,args.strength,draw)
        kappa = hodge(Y)
        roots = []
        for lam in ([0.,1.] if args.smoke else LAMBDAS):
            r,residual = fixed_point(P,args.tau,lam,truth)
            _,mu,_,H,K = components(r,r/args.tau,P,lam)
            V = basis(len(P))
            hmin = float(np.linalg.eigvalsh(V.T@H@V).min())
            ratio = float(np.linalg.norm(V.T@K@V,2)/(args.tau*hmin)) if hmin>0 else None
            roots.append({'lambda':lam,'r':r.tolist(),'p':softmax(r/args.tau).tolist(),
                          'residual_unweighted':residual,'min_mu':float(mu.min()),
                          'min_hessian_eigenvalue':hmin,'t4b_ratio':ratio})
            for alpha in ([.01,40.,1e4] if args.smoke else ALPHAS):
                key = f'{draw}:{lam}:{alpha:.14g}'
                task = dict(key=key,P=P.tolist(),r=r.tolist(),kind=args.kind,
                            kappa_target=args.kappa if args.kind=='F4' else None,
                            cyclic_share_kappa=kappa,strength=args.strength,draw=draw,
                            tau=args.tau,lam=lam,alpha=float(alpha),
                            fixed_point_residual=residual,t4b_ratio=ratio)
                tasks.append(task)
        matrices.append({'draw':draw,'P':P.tolist(),'Y':Y.tolist(),'roots':roots})
    matrix_file = raw/f'matrices_{run}.json'
    matrix_file.write_text(json.dumps({'configuration':vars(args),'matrices':matrices}))
    upload(matrix_file)
    task_keys = {t['key'] for t in tasks}
    completed = {k:v for k,v in completed.items() if k in task_keys}
    pending = [t for t in tasks if t['key'] not in completed]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(simulate,t):t['key'] for t in pending}
        for future in as_completed(futures):
            answer = future.result()
            completed[answer['key']] = answer
            if len(completed)%10==0 or len(completed)==len(tasks):
                checkpoints.write_text(json.dumps(completed))
                upload(checkpoints)
                progress(len(completed)/len(tasks),{'cells_completed':len(completed)})
    rows = [r for t in tasks for r in completed[t['key']]['rows']]
    df = pd.DataFrame(rows)
    table = raw/f'cells_{run}.csv'
    df.to_csv(table,index=False)
    upload(table)
    # A task represents one alpha cell; do not double-count the two starts.
    cells = df[df.start_size==.001]
    windows = []
    for (draw,lam),g in cells.groupby(['draw','lam']):
        g = g.sort_values('alpha')
        mask = g.unstable.to_numpy()
        loga = np.log10(g.alpha.to_numpy())
        indexes = np.flatnonzero(mask)
        segments = np.split(indexes,np.flatnonzero(np.diff(indexes)>1)+1) if len(indexes) else []
        low,high,censored = 0.,0.,False
        for seg in segments:
            i,j = int(seg[0]),int(seg[-1])
            low += loga[j]-loga[i]
            high += loga[min(j+1,len(loga)-1)]-loga[max(i-1,0)]
            censored |= i==0 or j==len(loga)-1
        windows.append({'draw':int(draw),'lambda':float(lam),'has_window':bool(mask.any()),
                        'width_log10_lower':float(low),'width_log10_upper_in_grid':float(high),
                        'censored':censored,'segments':len(segments)})
    windowfile = raw/f'windows_{run}.json'
    windowfile.write_text(json.dumps(windows))
    upload(windowfile)
    control_bt = (args.kind=='BT') or (args.kind=='F4' and args.kappa==0)
    metrics = {'bt_window_cells':int(cells.unstable.sum()) if control_bt else 0,
               'probit_window_cells':int(cells.unstable.sum()) if args.kind=='probit' else 0,
               'label_agreement':float(df.agreement_lower.mean()),
               'label_agreement_upper':float(df.agreement_upper.mean()),
               'trajectory_count':len(df),'spectral_cell_count':len(cells),
               'slow_trajectories':int(df.slow.sum()),'unresolved_trajectories':int((df.label=='unresolved').sum()),
               'window_share_by_kappa':float(cells.groupby('draw').unstable.any().mean()),
               'kappa_star_candidate':args.kappa if args.kind=='F4' and args.tau==.05 and cells.unstable.any() else None}
    state = {k:float(df[k].max()) for k in ['exploitability_E0','regularized_gap_Etau','max_real_eigenvalue','oscillation_amplitude','cyclic_share_kappa']}
    state.update(configuration=vars(args),scope='two-timescale explicit reward learning; independent of alpha fixed points',
                 aggregation='window share is any lambda window per draw in this shard; use windows JSON for stratified and pooled read',
                 prior='BT no-window 0.97; probit no-window 0.85; label agreement >=.95 0.80; update after combining shards',
                 evidence='measured; null kappa_star_candidate means no candidate in this shard, not absence globally')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,
                         'axes.prop_cycle':plt.cycler(color=['#0072B2','#E69F00','#009E73','#CC79A7','#D55E00'])})
    fig,ax = plt.subplots(figsize=(5,3.4))
    for lam,g in cells.groupby('lam'):
        curve = g.groupby('alpha').max_real_eigenvalue.max()
        ax.semilogx(curve.index,curve.values,label=f'lambda={lam:g}')
    ax.axhline(0,color='black',lw=.7)
    ax.set(xlabel='Relative reward speed alpha',ylabel='Largest real eigenvalue',
           title=f'{args.kind}, strength={args.strength:g}, tau={args.tau:g}'+(f', kappa={args.kappa:g}' if args.kind=='F4' else ''))
    ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ['png','pdf']:
        dest = figures/f'block3_{run}.{ext}'
        fig.savefig(dest,dpi=180)
        upload(dest)
        # The store prunes binary artifacts outside keep/ after node closure.
        if bucket is not None:
            bucket.blob(prefix+'/keep/figures/'+dest.name).upload_from_filename(str(dest))
    result = {'metrics':metrics,'state':state,'cost':0.,
              'cpu_chip_hours':args.chips*(time.monotonic()-started)/3600,
              'tracking_url':None,'artifact_prefix':os.environ.get('LOOP_GCS_DIR'),
              'artifact_files':[str(p.relative_to(out)) for p in raw.iterdir()],
              'windows':windows,'configuration':vars(args)}
    (out/'result.json').write_text(json.dumps(result,allow_nan=False))
    upload(out/'result.json')
    progress(1,metrics)

if __name__=='__main__':
    main()
