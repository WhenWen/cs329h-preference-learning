"""One handed-over start per CPU arm; qualification, interventions, gated continuation."""
import argparse
import csv
import hashlib
import json
import math
import os
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from sim.n13b.model import Model
from sim.n13b.storage import Store,source_blob,clean
from sim.n13b.engine import original_hopf_start,integrate,variant,basin_one
from sim.n13b.orbits import continue_branch

HERE=Path(__file__).parent
STATE_KEYS=('exploitability_E0','regularized_gap_Etau','max_real_eigenvalue','oscillation_amplitude','cyclic_share_kappa')


def prepare(store,par,wall):
    cached=store.root/'checkpoints/initial.json'
    if cached.exists():return json.loads(cached.read_text())
    if par['source']=='n13':
        m=Model(par['n'],par['c'],par['tau'],par['alpha'],par['lam'])
        y=original_hopf_start(par)
        replay=integrate(m,y,par['horizon'],'replay',wall=wall,stop_converged=False)
        if not replay['completed']:raise RuntimeError('replay wall-censored; resume original store')
        result=dict(y=replay['y_final'],source_time=par['horizon'],origin='reconstructed missing reward state by replay',
            source_run=par['source_run'],replay_oscillation_amplitude=replay['oscillation_amplitude'],
            old_oscillation_amplitude=float(par['parent']['oscillation_amplitude']))
    else:
        candidates=[]
        # Download only existing checkpoint objects. Permission/read errors propagate.
        for factor in (10,100):
            key=f"checkpoints/cell{par['cell_id']:03d}_{factor}H.npz"
            b=source_blob(par['source_store'],key)
            if not b.exists():continue
            path=store.root/'checkpoints'/f'parent-{factor}H.npz';path.parent.mkdir(exist_ok=True)
            b.download_to_filename(str(path))
            with np.load(path) as s:
                candidates.append((float(s['t']),s['y'].tolist(),key))
        if not candidates:raise RuntimeError('required parent checkpoint unavailable: '+par['source_store'])
        t,y,key=max(candidates,key=lambda v:v[0])
        result=dict(y=y,source_time=t,origin='latest available parent checkpoint',source_run=par['source_run'],
                    source_object=par['source_store']+'/keep/'+key)
    store.json(Path('checkpoints/initial.json'),result)
    return result


def branch_job(task):
    par,orbit,name,direction,wall=task
    if name=='alpha':
        v=math.log(par['alpha']);factory=lambda x:Model(par['n'],par['c'],par['tau'],math.exp(x),par['lam'])
    elif name=='tau':
        v=math.log(par['tau']);factory=lambda x:Model(par['n'],par['c'],math.exp(x),par['alpha'],par['lam'])
    else:
        v=par['lam']
        def factory(x):
            if not 0<=x<=1:raise ValueError('lambda boundary')
            return Model(par['n'],par['c'],par['tau'],par['alpha'],x)
    initial=dict(orbit,parameter=v)
    return continue_branch(factory,initial,name,direction,steps=64,deadline=time.monotonic()+wall,step=.05 if name!='lambda' else .01)


def plotting(store,par,variants,branches,basins):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(10,3))
    rows=[r for r in variants if r['tag'].startswith('lambda') or r['tag']=='original']
    rows.sort(key=lambda r:r['lam'])
    axes[0].plot([r['lam'] for r in rows],[r['oscillation_amplitude'] for r in rows],'o-',color='#0072B2')
    axes[0].set(xlabel='Sampling mixture lambda',ylabel='Tail policy amplitude',title='Finite-horizon interventions')
    axes[1].plot([r['lam'] for r in rows],[max(r['min_probability'],1e-300) for r in rows],'o-',color='#D55E00')
    axes[1].set(xlabel='Sampling mixture lambda',ylabel='Minimum tail probability',yscale='log')
    for branch in branches:
        if branch['parameter_name']=='alpha':
            ps=branch['points'];axes[2].plot([math.exp(p['parameter']) for p in ps],[p['state_amplitude'] for p in ps],'o-',markersize=3)
    model=Model(par['n'],par['c'],par['tau'],par['alpha'],par['lam'])
    beta=float(np.max(abs(np.linalg.eigvals(model.A).imag)))
    omega=4*par['lam']*beta/(par['n']*par['tau'])
    if omega>2:
        high_u=(omega*omega-2+omega*np.sqrt(omega*omega-4))/2
        lo,hi=4*par['n']/high_u,4*par['n']*high_u
        axes[2].axvspan(lo,hi,color='gray',alpha=.15,label='Locally unstable')
        axes[2].axvline(par['alpha'],color='black',linestyle=':',lw=.8)
        axes[2].legend(fontsize=6)
    axes[2].set(xlabel='Reward speed alpha',ylabel='Periodic state amplitude',xscale='log',title='Qualified branches only')
    fig.suptitle(f"{par['id']} n={par['n']}, c={par['c']}, tau={par['tau']}")
    fig.tight_layout();dest=store.root/'shared/figures'/('n13b-'+store.run);dest.parent.mkdir(exist_ok=True,parents=True)
    for ext in ('png','pdf'):
        path=dest.with_suffix('.'+ext);fig.savefig(path,dpi=180);store.put(path)
    plt.close(fig)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--index',type=int);ap.add_argument('--control',action='store_true')
    ap.add_argument('--smoke',action='store_true');ap.add_argument('--workers',type=int,default=16)
    ap.add_argument('--wall',type=float,default=1050.);args=ap.parse_args()
    began=time.monotonic();store=Store();store.restore();store.progress(0,{'stage':'qualification'})
    if args.control:
        from sim.n13b.test_numerics import check
        control=check();control['label_agreement']=1.
        payload=dict(metrics=control,state={k:0. for k in STATE_KEYS},cost=0.,tracking_url=None)
        store.json(Path('shared/results/n13b')/store.run/'control.json',payload)
        store.progress(1,control);store.json(Path('result.json'),payload);return
    if args.index is None:ap.error('--index required')
    manifest=json.loads((HERE/'manifest.json').read_text());par=manifest[args.index]
    store.json(Path('shared/results/n13b')/store.run/'input.json',dict(parameters=par,manifest_sha256=hashlib.sha256((HERE/'manifest.json').read_bytes()).hexdigest()))
    # A cheap per-arm analytic qualification; full shooting control is a separate arm.
    m=Model(par['n'],par['c'],par['tau'],par['alpha'],par['lam']);z=np.zeros(2*m.m)
    assert np.linalg.norm(m.rhs(0,z))<1e-10 and m.jac(0,z).shape==(2*m.m,2*m.m)
    initial=prepare(store,par,wall=min(240,args.wall*.23))
    store.progress(.05,{'stage':'classifying','source_time':initial['source_time']})
    y0=initial['y'];wall=25. if args.smoke else min(420.,args.wall*.4)
    cap=1e4 if args.smoke else 1e7
    specs=[('original',par['lam'],par['alpha'],par['tau'])]
    for lam in (1.,.999,.99,.97,.95,.9):
        if lam!=par['lam']:specs.append((f'lambda-{lam:g}',lam,par['alpha'],par['tau']))
    specs += [(f'alpha-{f:g}',par['lam'],f*par['alpha'],par['tau']) for f in (.5,2.)]
    specs += [(f'tau-{f:g}',par['lam'],par['alpha'],f*par['tau']) for f in (.9,1.1)]
    if args.smoke:specs=specs[:2]+[('lambda-0.9',.9,par['alpha'],par['tau'])]
    results=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending=[]
        for tag,lam,alpha,tau in specs:
            path=store.root/'checkpoints'/(tag+'-classified.json')
            if path.exists():
                row=json.loads(path.read_text())
                if row['completed']:results.append(row);continue
            pending.append(pool.submit(variant,(par,y0,tag,lam,alpha,tau,wall,cap)))
        for future in as_completed(pending):
            results.append(future.result())
            store.progress(.05+.55*len(results)/len(specs),dict(stage='classifying',completed_variants=len(results),total_variants=len(specs)))
    original=next(r for r in results if r['tag']=='original')
    branches=[];basins=[];orbit=original.get('orbit',{})
    if orbit.get('accepted') and orbit.get('stable') and not args.smoke and par['branch_owner']==args.index:
        # Only an independently closed attracting orbit enters branch/basin work.
        jobs=[('alpha',-1),('alpha',1),('tau',-1),('tau',1),('lambda',-1)]
        with ProcessPoolExecutor(max_workers=min(args.workers,5)) as pool:
            fs={pool.submit(branch_job,(par,orbit,name,direction,min(150,args.wall*.15))):(name,direction) for name,direction in jobs}
            for f in as_completed(fs):
                branch=f.result();branches.append(branch)
                store.json(Path('checkpoints')/f"branch-{branch['parameter_name']}-{branch['direction']}.json",branch)
                store.progress(.60+.12*len(branches)/len(jobs),{'stage':'continuation','branches':len(branches)})
        # 200 starts, seed 0, with the two centered vectors independently isotropic.
        rng=np.random.default_rng(0);jobs=[]
        for j in range(200):
            d=rng.normal(size=(2,par['n']));d-=d.mean(axis=1,keepdims=True);d/=np.linalg.norm(d,axis=1,keepdims=True)
            radius=np.exp(rng.uniform(math.log(1e-3),math.log(3.)))
            seed=np.r_[m.Q.T@(radius*d[0]),m.Q.T@(radius*d[1])]
            path=store.root/'checkpoints'/f'basin-{j:03}-result.json'
            if path.exists():basins.append(json.loads(path.read_text()))
            else:jobs.append((par,j,seed,orbit,12.))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for f in as_completed([pool.submit(basin_one,task) for task in jobs]):
                row=f.result();basins.append(row);store.json(Path('checkpoints')/f"basin-{row['start']:03}-result.json",row)
                if len(basins)%10==0:store.progress(.72+.25*len(basins)/200,{'stage':'basins','starts':len(basins)})
    # Strictly explained original-start fraction; no silent exclusion of censoring.
    cls=original['classification'];lambda_branches=[b for b in branches if b['parameter_name']=='lambda']
    bifurcation=any(f.get('qualified',False) for b in lambda_branches for f in b['fold_candidates'])
    explained=cls in ('starvation_transient','slow_return') or (cls=='interior_periodic_orbit' and bifurcation)
    metrics=dict(label_agreement=float(explained),assigned_starts=1,explained_starts=int(explained),
        original_label_agreement=float(not original['converged']),linear_label_agreement=float(original['converged']==(original['max_real_eigenvalue']<0)),
        interior_periodic_orbits=int(cls=='interior_periodic_orbit'),lambda_fold_candidates=int(bifurcation),
        observed_returns=int(original['converged']),unresolved_starts=int(not explained),
        completed_variants=sum(r['completed'] for r in results),variants=len(results),
        wall_censored_variants=sum(not r['completed'] for r in results),basin_starts=len(basins))
    for label in ('uniform','periodic_orbit','unresolved'):
        metrics['basin_'+label+'_count']=sum(b['label']==label for b in basins)
        metrics['basin_'+label+'_share']=metrics['basin_'+label+'_count']/200 if basins else None
    if basins:
        # Uniform Beta(1,1) prior, unresolved mass exposed separately, not forced into either basin.
        from scipy.stats import beta
        k=metrics['basin_periodic_orbit_count'];u=metrics['basin_unresolved_count']
        metrics['basin_cycle_posterior_mean_lower']=(k+1)/202
        metrics['basin_cycle_posterior_mean_upper']=(k+u+1)/202
        metrics['basin_cycle_90pct_lower']=float(beta.ppf(.05,k+1,201-k))
        metrics['basin_cycle_90pct_upper']=float(beta.ppf(.95,k+u+1,201-k-u))
    state={k:original[k] for k in STATE_KEYS}
    state.update(classification=cls,classification_complete=explained,lambda_bifurcation_pending=cls=='interior_periodic_orbit' and not bifurcation,
        scope='Finite numerical evidence, not proof; label_agreement is strict explained-start coverage, not the original linear score.')
    payload=dict(metrics=metrics,state=state,cost=0.,tracking_url=None,parameters=par,initial=initial,
        variants=results,branches=branches,basins=basins,wall_seconds=time.monotonic()-began,
        metric_definition='One assigned original start. Explanation requires direct return, or a closed stable orbit plus a lambda turning-point candidate. Other outcomes score 0; all original labels retained.',
        original_score_provenance={'n13':{'agreement':.5184163943,'denominator':29376,'source':'shared/results/hopf/final-j0084/original_scores.csv'},
            'n01e':{'agreement':5371/5625,'denominator':5625,'source':'r3279 via sim/n01e/parent_metrics.json'}},
        prior='About 50-60% that at least one n13 candidate is lasting coexistence, from n13 final review. No new posterior on all cases until aggregation.',
        complete=bool(explained and all(r['completed'] for r in results)),smoke=args.smoke,
        branch_owner_index=par['branch_owner'],branch_owner_note='Only the designated start per parameter cell runs continuation/basins. Other closed orbits remain available for phase-aligned matching or distinct-orbit follow-up.')
    store.json(Path('shared/results/n13b')/store.run/'analysis.json',payload)
    plotting(store,par,results,branches,basins)
    section=f'''## N13b {par['id']} — partial, arm {store.run}

Measured: original-start class `{cls}`; {metrics['completed_variants']}/{metrics['variants']} intervention histories completed. {len(branches)} branch traces; {len(basins)}/200 conditional basin starts.
Strict explained-start score {metrics['label_agreement']} with denominator 1. Original and linear scores are separate fields. A wall cap or failed corrector remains unresolved. A sampling-floor disappearance alone does not establish starvation. A fold is a numerical candidate, not a mathematical certificate.
Data: `results/n13b/{store.run}/analysis.json`; histories alongside it. Figure: `figures/n13b-{store.run}.png` and `.pdf`.
This is a partial contribution, not completion of the nonlinear convergence map.
'''
    path=store.root/'shared/results/sections'/f'n13b-{store.run}.md';path.parent.mkdir(exist_ok=True,parents=True);path.write_text(section);store.put(path)
    store.progress(1.,metrics);store.json(Path('result.json'),payload)
    print(json.dumps(clean(metrics)),flush=True)

if __name__=='__main__':main()
