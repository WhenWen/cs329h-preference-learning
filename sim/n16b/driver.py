"""Population dynamics on frozen n16 judge matrices. Numerical work: compute hosts only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import linprog, root, least_squares
from scipy.special import expit, softmax
from scipy.sparse.csgraph import connected_components

from sim.n02 import block2 as flow
from sim.n04c import damped
from sim.t5 import core

TAUS = np.logspace(-3, 0, 13)
ALPHAS = np.logspace(-2, 4, 25)
DATA = Path(__file__).parent / 'data' / 'sources.json'


def clean(v):
    if isinstance(v, dict): return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v, (list,tuple)): return [clean(x) for x in v]
    if isinstance(v, np.ndarray): return clean(v.tolist())
    if isinstance(v, (np.bool_,)): return bool(v)
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (np.floating,float)): return float(v) if np.isfinite(v) else None
    return v


def write(path, obj):
    Path(path).write_text(json.dumps(clean(obj), indent=2, allow_nan=False))


def progress(out, fraction, **metrics):
    with (out/'progress.jsonl').open('a') as f:
        f.write(json.dumps(clean(dict(fraction=fraction,metrics=metrics)))+'\n')


def matrix_info(P, tol=1e-12):
    P=np.asarray(P); n=len(P); A=P-.5
    if P.shape != (n,n) or not np.all(np.isfinite(P)) or np.max(abs(P+P.T-1))>1e-10:
        raise ValueError('Invalid reciprocal matrix')
    if np.any(P<=0) or np.any(P>=1): raise ValueError('P must be interior; no silent clipping')
    weak=np.flatnonzero(np.all(A>=-tol,axis=1)).tolist()
    strict=np.flatnonzero(np.all(A+np.eye(n)>tol,axis=1)).tolist()
    k, labels=connected_components((A>tol).astype(int),directed=True,connection='strong')
    cycle=bool(any(np.sum(labels==v)>1 for v in range(k)))
    kwargs=dict(A_ub=A,b_ub=np.zeros(n),A_eq=np.ones((1,n)),b_eq=[1.],bounds=(0.,None),method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    lp=linprog(np.zeros(n),**kwargs)
    if not lp.success: raise RuntimeError(lp.message)
    support=[]
    for i in range(n):
        c=np.zeros(n); c[i]=-1
        r=linprog(c,**kwargs)
        if not r.success: raise RuntimeError(r.message)
        if r.x[i]>1e-7: support.append(i)
    scores=P.mean(1); winners=np.flatnonzero(scores>=scores.max()-tol).tolist()
    outside=bool(any(i not in support for i in winners))
    category='a' if not weak else ('b' if outside else ('c' if cycle else 'other'))
    return dict(set=category,weak_winners=weak,strict_winners=strict,cycle=cycle,
                borda_scores=scores,borda_winners=winners,borda_outside=outside,
                all_borda_outside=all(i not in support for i in winners),
                maximal_lottery=lp.x,support_union=support,lottery_E0=float(max(A@lp.x)),
                cyclic_share_kappa=core.hodge_kappa(P))


def selection():
    records=json.loads(DATA.read_text()); infos=[]
    cached=DATA.with_name('selection.json')
    if cached.exists():
        snapshot=json.loads(cached.read_text())
        if snapshot['source_sha256']!=hashlib.sha256(DATA.read_bytes()).hexdigest():
            raise RuntimeError('Selection manifest does not match source snapshot')
        return records, [], snapshot['selected'], snapshot['matched']
    for idx,r in enumerate(records):
        info=matrix_info(r['matrices']['logit_average'])
        infos.append(dict(index=idx,id=r['id'],judge=r['judge'],source_run=r['source_run'],**info))
    selected=[x for x in infos if x['set'] in ('a','b')]
    candidates=[x for x in infos if x['set']=='c']
    if candidates:
        ids=np.random.default_rng(0).choice(len(candidates),min(16,len(candidates)),replace=False)
        selected += [candidates[i] for i in sorted(ids)]
    selected.sort(key=lambda x:x['index'])
    chosen={x['index'] for x in selected}
    # Matched judges are static robustness, with exact prompt and response alignment.
    keys={(records[x['index']]['id'],tuple(records[x['index']]['models'])) for x in selected}
    matched=[x for x in infos if x['index'] not in chosen and (records[x['index']]['id'],tuple(records[x['index']]['models'])) in keys]
    return records, infos, selected, matched


def fixed_point(P,tau,lam,algo,x0=None):
    """Continuation in tau, using unweighted BT moments to avoid sampling underflow."""
    P=np.asarray(P); n=len(P); U=core.tangent_basis(n); A=P-.5
    x=np.zeros(n) if x0 is None else np.asarray(x0).copy()
    schedule=np.geomspace(max(1.,tau),tau,25) if x0 is None else [tau]
    for t in schedule:
        def fun(y, jac=False):
            xx=U@y; p=softmax(xx); mu=(1-lam)/n+lam*p
            C=np.diag(p)-np.outer(p,p)
            if algo=='ipo':
                f=xx-A@mu/t
                J=np.eye(n)-lam*A@C/t
            else:
                S=expit(t*(xx[:,None]-xx[None,:])); R=S-P; W=S*(1-S)
                f=R@mu
                L=np.diag(W@mu)-W*mu[None,:]
                J=t*L+lam*R@C
            return U.T@J@U if jac else U.T@f
        sol=root(fun,U.T@x,jac=lambda y:fun(y,True),tol=1e-11)
        y=sol.x
        if not np.isfinite(y).all() or np.max(abs(fun(y)))>1e-10:
            opt=least_squares(fun,U.T@x,jac=lambda y:fun(y,True),xtol=1e-14,ftol=1e-14,gtol=1e-14,max_nfev=1000)
            y=opt.x
        for _ in range(8):
            if np.max(abs(fun(y)))<1e-14: break
            delta=np.linalg.lstsq(fun(y,True),fun(y),rcond=None)[0]
            if np.max(abs(fun(y-delta)))<np.max(abs(fun(y))): y-=delta
            else: break
        x=U@y
        p=softmax(x); mu=(1-lam)/n+lam*p
        residual=float(np.max(abs((expit(t*(x[:,None]-x[None,:]))-P)@mu))) if algo=='dpo' else float(np.max(abs(x-(A@mu/t-np.mean(A@mu/t)))))
        if residual>1e-9 or not np.isfinite(x).all():
            raise RuntimeError(f'{algo} fixed point failed tau={t} residual={residual}')
    return x,residual


def flow_jacobian(m,x,alpha):
    """Reward differences and log-p odds relative to the largest-p coordinate."""
    n=m.n; a=int(np.argmax(x)); keep=[i for i in range(n) if i!=a]
    B=np.eye(n)[:,keep]; D=np.eye(n)[keep]-np.eye(n)[a]
    J=m.flow_jac_full(np.r_[m.tau*x,x],alpha)
    L=np.block([[D,np.zeros_like(D)],[np.zeros_like(D),D]])
    R=np.block([[B,np.zeros_like(B)],[np.zeros_like(B),B]])
    return L@J@R


def mp_flow(m,x,alpha,dps=80):
    import mpmath as mp
    with mp.workdps(dps):
        n=m.n; a=int(np.argmax(x)); keep=[i for i in range(n) if i!=a]
        xx=[mp.mpf(float(v)) for v in x]; tau=mp.mpf(float(m.tau)); lam=mp.mpf(float(m.lam))
        pp=[mp.exp(v-max(xx)) for v in xx]; den=sum(pp); pp=[v/den for v in pp]
        mu=[(1-lam)/n+lam*v for v in pp]
        S=mp.matrix([[1/(1+mp.exp(-tau*(xx[i]-xx[j]))) for j in range(n)] for i in range(n)])
        R=mp.matrix([[S[i,j]-mp.mpf(float(m.P[i,j])) for j in range(n)] for i in range(n)])
        W=mp.matrix([[S[i,j]*(1-S[i,j]) for j in range(n)] for i in range(n)])
        H=mp.matrix(n); K=mp.matrix(n)
        for i in range(n):
            for j in range(n):
                H[i,j]=-mu[i]*W[i,j]*mu[j]
                if i==j: H[i,j]+=mu[i]*sum(W[i,k]*mu[k] for k in range(n))
                K[i,j]=sum(((sum(R[i,k]*mu[k] for k in range(n)) if i==l else 0)+mu[i]*R[i,l])*lam*pp[l]*((1 if l==j else 0)-pp[j]) for l in range(n))
        J=mp.matrix(2*(n-1))
        for ii,i in enumerate(keep):
            for jj,j in enumerate(keep):
                J[ii,jj]=-alpha*(H[i,j]-H[a,j]); J[ii,jj+n-1]=-alpha*(K[i,j]-K[a,j])
                J[ii+n-1,jj]=(1/tau if ii==jj else 0)
                J[ii+n-1,jj+n-1]=(-1 if ii==jj else 0)
        vals=mp.eig(J,left=False,right=False)
        return float(max(mp.re(v) for v in vals))


def spectrum(J, high=None):
    rate=float(np.max(np.linalg.eigvals(J).real)); threshold=1e-8*float(np.linalg.norm(J,2)); prec=53
    if abs(rate)<=threshold*10:
        import mpmath as mp
        if high is not None: rate=high()
        else:
            with mp.workdps(80): rate=float(max(mp.re(v) for v in mp.eig(mp.matrix(J.tolist()),left=False,right=False)))
        prec=266
    return rate,('unstable' if rate>threshold else ('stable' if rate<-threshold else 'sign-unresolved')),prec


def strict_score(rows,start='small'):
    rr=[r for r in rows if r.get('start')==start and r.get('score_eligible',True)]
    return sum(bool(r.get('agree',False)) for r in rr)/len(rr) if rr else None


def common_task(task):
    P=np.array(task['P']); tau=task['tau']; lam=task.get('lam',1.)
    return P,tau,lam


def trajectory(task):
    P,tau,lam=common_task(task); x=np.array(task['x']); alpha=task['alpha']; n=len(P)
    m=flow.Model(P,tau,lam); J=flow_jacobian(m,x,alpha)
    rate,pred,prec=spectrum(J,lambda:mp_flow(m,x,alpha))
    size=task['size']; zstar=np.r_[tau*x,x]
    d=flow.unit_direction(n,2*n); z0=zstar+size*d
    target=max(100.,30/max(abs(rate),1e-300)); T=min(1e9,target)
    t0=time.monotonic(); cap=task.get('cell_seconds',30.)
    U=np.eye(n)-1/n
    def dev(z):
        zz=z-zstar
        return np.linalg.norm(np.r_[U@zz[:n],U@zz[n:]])
    def f(t,z):
        if time.monotonic()-t0>cap: raise TimeoutError('per-cell runtime cap')
        return m.flow_rhs(z,alpha)
    def jac(t,z): return m.flow_jac_full(z,alpha)
    convtol=1e-9*max(1,float(max(abs(x))))
    def converged(t,z): return dev(z)-convtol
    converged.terminal=True; converged.direction=-1
    def growth(t,z): return dev(z)-100*size
    growth.terminal=(size==1e-3 and pred=='unstable'); growth.direction=1
    result=dict(max_real_eigenvalue=rate,theory=pred,precision_bits=prec,jacobian_norm=float(np.linalg.norm(J,2)),horizon=T,required_horizon=target,agree=False,label='unresolved',resolved=False)
    for method in ('LSODA','Radau'):
        try:
            freq=float(np.max(np.abs(np.linalg.eigvals(J).imag)))
            n_tail=int(min(20000,max(401,.2*T*freq/(2*np.pi)*20)))
            times=np.unique(np.r_[np.linspace(0,.8*T,100,endpoint=False),np.linspace(.8*T,T,n_tail)])
            sol=solve_ivp(f,(0,T),z0,method=method,jac=jac,rtol=1e-10,atol=1e-13,t_eval=times,events=[converged,growth])
            if not sol.success: continue
            terminal=next((e[0] for e in sol.y_events if len(e)),None) if sol.status==1 else None
            end=terminal if terminal is not None else sol.y[:,-1]
            ended_conv=bool(len(sol.t_events[0])); grew=bool(len(sol.t_events[1]))
            full=sol.status==0 and target<=1e9
            tail=sol.y[n:,sol.t>=.8*T]
            amp=float(np.ptp(softmax(tail,axis=0),axis=1).max()) if tail.shape[1]>1 else None
            pe=softmax(end[n:]); label='converged' if ended_conv or dev(end)<convtol else ('local_growth' if grew and sol.status==1 else ('not_converged' if full else 'slow'))
            resolved=label in ('converged','local_growth','not_converged') and pred!='sign-unresolved'
            agree=resolved and ((pred=='stable' and label=='converged') or (pred=='unstable' and ((grew and size==1e-3) or label=='not_converged')))
            fate='fixed_point' if label=='converged' else ('local_growth_only' if label=='local_growth' else ('boundary_approach_candidate' if pe.min()<1e-10 else ('interior_oscillation_candidate' if amp is not None and amp>1e-6 else 'unresolved')))
            result.update(nonlinear_fate=fate,label=label,resolved=resolved,agree=agree,grew100=grew,oscillation_amplitude=amp,exploitability_E0=m.E0(pe),regularized_gap_Etau=m.Etau(pe),p_end=pe,final_deviation=dev(end),solver=method,t_end=float(sol.t_events[0][0] if ended_conv else (sol.t_events[1][0] if sol.status==1 else sol.t[-1])))
            break
        except TimeoutError:
            result.update(label='timeout'); break
        except Exception as e: result.update(error=str(e),label='solver_fail')
    return [dict(task,**result)]


def maps(task):
    P,tau,lam=common_task(task); x=np.array(task['x']); algo=task['algo']; n=len(P)
    sys=damped.System(P,np.ones(n)/n,tau,lam,algo); D=sys.D(x); ev=np.linalg.eigvals(D)
    beta=float(max(abs(ev.imag))); bc=2/(1+beta**2)
    exact=float(np.min(2*(1-ev.real)/((1-ev.real)**2+ev.imag**2)))
    center=bc if lam==1 else exact
    rows=[]
    for b in sorted(set([.01,.1,.5]+[center*v for v in (.95,.99,1.01,1.05)])):
        rad=damped.spectral(ev,b); neutral=abs(rad-1)<=1e-8*max(1,np.linalg.norm((1-b)*np.eye(n-1)+b*D,2))
        need=int(min(1e12,np.ceil(30/max(abs(np.log(max(rad,1e-300))),1e-300))))
        for size in (1e-3,1.):
            rows.append(dict(b=b,scale=size,budget=max(1000,need),pred_stable=rad<1,radius=rad,neutral=neutral))
    recs=damped.iterate(sys,x,rows,1_000_000,time.time()+task.get('cell_seconds',30.))
    output=[]
    for row,rec in zip(rows,recs):
        conv=rec['final_dev']<1e-9*max(1,float(max(abs(x))))
        grew=rec['max_dev']>=100*row['scale']
        full=rec['end'] in ('converged_early','budget')
        resolved=(conv or full or (grew and row['scale']==1e-3 and not row['pred_stable'])) and not row['neutral'] and rec['bt_residual_max']<1e-8
        agree=resolved and (conv if row['pred_stable'] else (grew or not conv))
        output.append(dict(task,**row,**rec,start='small' if row['scale']==1e-3 else 'large',
                           resolved=resolved,agree=agree,label='converged' if conv else ('not_converged' if resolved else 'unresolved'),
                           theory='sign-unresolved' if row['neutral'] else ('stable' if row['pred_stable'] else 'unstable'),
                           b_crit_law=bc,b_crit_exact=exact,law_applicable=lam==1,b_gt_one=row['b']>1,score_eligible=row['b']<=1,
                           law_agrees_exact=bool((row['b']<bc)==(row['radius']<1)) if lam==1 else None,
                           max_abs_real_D=float(max(abs(ev.real))),oscillation_amplitude=rec['tail_amp'],
                           exploitability_E0=sys.E0(rec['p_end']),regularized_gap_Etau=sys.Etau(rec['p_end'])))
    return output


def averaged(task):
    P,tau,lam=common_task(task); x=np.array(task['x']); n=len(P); algo=task['algo']
    model=core.Model(P,np.ones(n)/n,tau,algo)
    # Enforce a wall limit inside BR calls, including implicit-solver retries.
    t0=time.monotonic(); original=model.br
    def br(mu):
        if time.monotonic()-t0>task.get('cell_seconds',30.): raise TimeoutError('averaged runtime cap')
        return original(mu)
    model.br=br
    direction=damped.direction(n); starts=np.stack([softmax(x+s*direction) for s in (1e-3,1.)])
    try:
        rec=core.run_flows(model,starts,horizons=(60.,300.,1500.),conv_tol=1e-9)
        result=[]; fp=softmax(x)
        for i,start in enumerate(('small','large')):
            pe=rec['end'][i]; dist=float(abs(pe-fp).sum()); good=bool(rec['ok'][i] and rec['converged'][i] and dist<1e-7 and model.bt_max_err<1e-8)
            result.append(dict(task,start=start,agree=good,resolved=bool(rec['ok'][i]),label='converged' if good else 'unresolved',
                               theory='stable',theory_scope='T5a global' if algo=='ipo' else 'G2 local; global DPO is a hypothesis',
                               horizon=rec['T'][i],fixed_point_l1=dist,p_end=pe,bt_residual_max=model.bt_max_err,
                               oscillation_amplitude=rec['amp'][i],exploitability_E0=model.E_0(pe[None])[0],regularized_gap_Etau=model.E_tau(pe[None])[0]))
        return result
    except Exception as e:
        return [dict(task,start=s,agree=False,resolved=False,label='timeout' if isinstance(e,TimeoutError) else 'solver_fail',error=str(e)) for s in ('small','large')]


def execute(task):
    try: return {'flow':trajectory,'map':maps,'averaged':averaged}[task['kind']](task)
    except Exception:
        base=dict(task,agree=False,resolved=False,label='error',error=traceback.format_exc())
        if task['kind']=='flow': return [base]
        # Every requested small/large cell must remain in the denominator even on early failure.
        return [dict(base,start=s) for s in ('small','large') for _ in range(7 if task['kind']=='map' else 1)]


def nash_set_distance(P,p):
    n=len(P); A=np.asarray(P)-.5; eye=np.eye(n)
    result=linprog(np.r_[np.zeros(n),np.ones(n)],
                   A_ub=np.block([[A,np.zeros_like(A)],[eye,-eye],[-eye,-eye]]),
                   b_ub=np.r_[np.zeros(n),p,-p],A_eq=np.r_[np.ones(n),np.zeros(n)][None],
                   b_eq=[1.],bounds=(0,None),method='highs')
    if not result.success: raise RuntimeError(result.message)
    return float(result.fun)


def static_rows(record, indices, primary=True):
    rows=[]; solutions={}
    views=('logit_average','first','reverse')
    for view in views:
        P=np.array(record['matrices'][view]); n=len(P); info=matrix_info(P)
        off,err=core.bt_fit_batch(P,np.ones((1,n))/n,tol=1e-14)
        r_off=off[0]; scores=np.array(info['borda_scores']); bwin=info['borda_winners']
        borda=np.zeros(n); borda[bwin]=1/len(bwin)
        for ti in indices:
            tau=float(TAUS[ti]); cache={}
            for lam in ((1.,.5) if view=='logit_average' and primary else (1.,)):
                for algo in ('ipo','dpo'):
                    row=dict(view=view,tau=tau,tau_index=ti,lam=lam,algo=algo,
                             offpolicy_bt_residual=float(err[0]),borda_winners=bwin,
                             borda_rank_agrees_bt=bool(np.all((r_off[:,None]-r_off[None,:])[scores[:,None]-scores[None,:]>1e-10]>-1e-10)),
                             support_union=info['support_union'],matrix_set=info['set'])
                    try:
                        x,res=fixed_point(P,tau,lam,algo); p=softmax(x)
                        sys=damped.System(P,np.ones(n)/n,tau,lam,algo)
                        top=np.flatnonzero(p>=p.max()-1e-10).tolist()
                        row.update(ok=True,residual=res,x=x,p=p,top=top,top_disjoint_borda=not any(i in bwin for i in top),
                                   l1_maximal_lottery=float(abs(p-np.array(info['maximal_lottery'])).sum()),
                                   l1_nash_set=nash_set_distance(P,p),
                                   l1_borda_winner_policy=float(abs(p-borda).sum()),
                                   l1_offpolicy_bt=float(abs(p-softmax(r_off/tau)).sum()),
                                   ranks_changed_borda=int(np.sum(np.argsort(-p)!=np.argsort(-scores))),
                                   exploitability_E0=sys.E0(p),regularized_gap_Etau=sys.Etau(p),min_p=float(p.min()))
                        cache[(lam,algo)]=p
                        if view=='logit_average': solutions[(ti,lam,algo)]=(x,res)
                    except Exception as e: row.update(ok=False,error=str(e))
                    rows.append(row)
            if (1.,'dpo') in cache and (1.,'ipo') in cache:
                target_row=next(r for r in reversed(rows) if r['algo']=='dpo' and r['lam']==1.)
                target_row['l1_dpo_ipo']=float(abs(cache[(1.,'dpo')]-cache[(1.,'ipo')]).sum())
                try:
                    p4,_=fixed_point(P,tau/4,1.,'ipo')
                    target_row['l1_dpo_ipo_tau4']=float(abs(cache[(1.,'dpo')]-softmax(p4)).sum())
                except Exception as e: target_row['ipo_tau4_error']=str(e)
    return rows,solutions


def build_tasks(P,indices,solutions,seconds):
    tasks=[]; missing=[]
    def add(kind,ti,lam,algo,**kw):
        task=dict(kind=kind,P=P,tau=float(TAUS[ti]),tau_index=ti,lam=lam,algo=algo,cell_seconds=seconds,**kw)
        if (ti,lam,algo) in solutions:
            task['x']=solutions[(ti,lam,algo)][0]; tasks.append(task)
        else:
            r=dict(task,agree=False,resolved=False,label='fixed_point_failure')
            if kind=='flow': missing.append(r)
            else: missing.extend(dict(r,start=s,probe_index=i) for s in ('small','large') for i in range(7 if kind=='map' else 1))
    for ti in indices:
        for lam in (1.,.5):
            for alpha in ALPHAS:
                for start,size in (('small',1e-3),('large',1.)):
                    add('flow',ti,lam,'dpo',alpha=float(alpha),start=start,size=size)
            for algo in ('ipo','dpo'): add('map',ti,lam,algo)
        for algo in ('ipo','dpo'): add('averaged',ti,1.,algo)
    return tasks,missing


def stripped(row): return {k:v for k,v in row.items() if k not in ('P','x','cell_seconds')}


def summarize(rows,fps,info):
    small=[r for r in rows if r.get('start')=='small' and r.get('score_eligible',True)]
    resolved=[r for r in small if r.get('resolved')]
    unstable=[r for r in rows if r['kind']=='flow' and r.get('theory')=='unstable']
    top=[r for r in fps if r['view']=='logit_average' and r['lam']==1 and r['tau_index']==0]
    metrics=dict(label_agreement=strict_score(rows),label_agreement_large=strict_score(rows,'large'),
                 label_agreement_resolved=sum(bool(r.get('agree')) for r in resolved)/len(resolved) if resolved else None,
                 n_small=len(small),n_agree=sum(bool(r.get('agree')) for r in small),
                 n_unresolved=sum(not r.get('resolved',False) for r in small),
                 definite_unstable_cells=len(unstable),tau_critical=max((r['tau'] for r in unstable),default=None),
                 n_fixed_point_failures=sum(not r.get('ok',False) for r in fps))
    for kind in ('flow','map','averaged'):
        rr=[r for r in rows if r['kind']==kind]
        metrics['label_agreement_'+kind]=strict_score(rr)
    for algo in ('dpo','ipo'):
        rr=[r for r in top if r['algo']==algo]
        metrics['set_b_small_tau_winner_change_'+algo]=float(bool(rr and rr[0].get('ok') and rr[0].get('top_disjoint_borda'))) if info['set']=='b' and rr else None
        metrics['set_b_small_tau_winner_resolved_'+algo]=bool(rr and rr[0].get('ok')) if info['set']=='b' and rr else None
    state={}
    for key in ('exploitability_E0','regularized_gap_Etau','max_real_eigenvalue','oscillation_amplitude'):
        vals=[float(r[key]) for r in rows if r.get(key) is not None and np.isfinite(r[key])]
        state[key]=float(np.median(vals)) if vals else None
    state['cyclic_share_kappa']=info['cyclic_share_kappa']
    state['tau_critical_scope']='Largest sampled definite instability, null if none; unresolved cells are not unstable'
    return metrics,state


def figure(out,rows,title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(9,3.4),sharey=True)
    colors={'converged':'#0072B2','local_growth':'#D55E00','not_converged':'#D55E00'}
    for ax,lam in zip(axs,(1.,.5)):
        rr=[r for r in rows if r['kind']=='flow' and r.get('start')=='small' and r['lam']==lam]
        for r in rr:
            ax.scatter(r['alpha'],r['tau'],c=colors.get(r.get('label'),'#999999'),marker='o' if r.get('agree') else 'x',s=18)
        ax.set(xscale='log',yscale='log',xlabel='Reward/policy speed alpha',title=f'Sampling lambda={lam}')
    axs[0].set_ylabel('KL strength tau')
    from matplotlib.lines import Line2D
    handles=[Line2D([],[],color=c,marker='o',linestyle='',label=label) for label,c in [('Converged','#0072B2'),('Growth / nonconvergence','#D55E00'),('Unresolved','#999999')]]
    handles.append(Line2D([],[],color='black',marker='x',linestyle='',label='Strict-score failure'))
    fig.legend(handles=handles,loc='lower center',ncol=4,fontsize=7)
    fig.suptitle(title,fontsize=9); fig.tight_layout(rect=(0,.08,1,1))
    for ext in ('png','pdf'): fig.savefig(out/f'phase.{ext}',dpi=180)
    plt.close(fig)


def run_shard(args,out,start):
    """Each primary matrix occurs in one shard, each temperature in one arm."""
    import subprocess,sys
    from sim.n16b.check import run
    run()  # Scientific controls gate production even if separate preflight is delayed.
    records,infos,selected,matched=selection()
    cohort=matched if args.robustness else selected
    chosen=[r for j,r in enumerate(cohort) if j % args.shards == args.shard]
    if not chosen: raise RuntimeError('Empty matrix shard: no valid scientific result')
    write(out/'selection.json',dict(selected=chosen,selected_total=len(selected),matched_total=len(matched),
                                   source_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest()))
    results=[]; failed=[]
    for j,rec in enumerate(chosen):
        dest=out/f"matrix-{rec['index']}"; dest.mkdir(exist_ok=True)
        env=dict(os.environ,LOOP_RUN_DIR=str(dest))
        cmd=[sys.executable,'-m','sim.n16b.driver','--index',str(rec['index']),'--tau-indices']+[str(t) for t in args.tau_indices]
        cmd+=['--workers',str(args.workers),'--chips',str(args.chips),'--cell-seconds',str(args.cell_seconds)]
        if args.robustness: cmd+=['--static-only']
        with (dest/'worker.log').open('w') as log:
            run_result=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
        if run_result.returncode or not (dest/'result.json').exists():
            failed.append(rec)
        else: results.append(json.loads((dest/'result.json').read_text()))
        progress(out,(j+1)/len(chosen),matrices_done=j+1,matrices_total=len(chosen),matrix_errors=len(failed))
    write(out/'matrix-errors.json',failed)
    if failed:
        # Preserve successful outputs but do not let a missing matrix disappear from the denominator.
        raise RuntimeError(f'{len(failed)} matrix subprocesses failed; retained successful partial artifacts')
    if not results: raise RuntimeError('No matrix results')
    if args.robustness:
        metrics=dict(label_agreement=None,static_only=True,matrices=len(results))
    else:
        ns=sum(r['metrics']['n_small'] for r in results); na=sum(r['metrics']['n_agree'] for r in results)
        metrics=dict(label_agreement=na/ns,n_small=ns,n_agree=na,matrices=len(results),
                     n_unresolved=sum(r['metrics']['n_unresolved'] for r in results),
                     definite_unstable_cells=sum(r['metrics']['definite_unstable_cells'] for r in results),
                     tau_critical=max((r['metrics']['tau_critical'] for r in results if r['metrics']['tau_critical'] is not None),default=None))
    state={key:None for key in ('exploitability_E0','regularized_gap_Etau','max_real_eigenvalue','oscillation_amplitude','cyclic_share_kappa')}
    for key in state:
        vals=[r['state'][key] for r in results if r['state'].get(key) is not None]
        state[key]=float(np.median(vals)) if vals else None
    state.update(shard=args.shard,shards=args.shards,tau_indices=args.tau_indices,wall_seconds=time.monotonic()-start,
                 scope='Selected cases, not prevalence; see per-matrix results for stratum, judge and all metrics')
    write(out/'result.json',dict(metrics=metrics,state=state,cost=0.,tracking_url=None,cpu_chip_hours=args.chips*state['wall_seconds']/3600))
    progress(out,1.,**metrics)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--check',action='store_true'); ap.add_argument('--index',type=int)
    ap.add_argument('--tau-indices',type=int,nargs='+',default=list(range(13)))
    ap.add_argument('--shard',type=int); ap.add_argument('--shards',type=int,default=32); ap.add_argument('--robustness',action='store_true')
    ap.add_argument('--workers',type=int,default=32); ap.add_argument('--chips',type=int,default=4)
    ap.add_argument('--cell-seconds',type=float,default=30.); ap.add_argument('--static-only',action='store_true')
    args=ap.parse_args(); out=Path(os.environ['LOOP_RUN_DIR']); out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic(); progress(out,0,phase='imports_complete')
    if args.shard is not None:
        run_shard(args,out,start)
        return
    if args.check:
        from sim.n16b.check import run
        run()
        # Reproduce original campaign numerical controls with their exact source.
        import subprocess,sys
        for file in ('sim/check.py','sim/check2.py'):
            r=subprocess.run([sys.executable,file],capture_output=True,text=True)
            (out/(Path(file).stem+'.log')).write_text(r.stdout+r.stderr)
            if r.returncode: raise RuntimeError('Original campaign control failed: '+file)
        records,infos,selected,matched=selection()
        write(out/'selection.json',dict(source_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),all=infos,selected=selected,matched=matched))
        if not selected: raise RuntimeError('No eligible real matrices')
        # Exercise real small-tau fixed points and complete trajectory/map/averaging contracts.
        sample=next((r for r in selected if r['set']=='b'),selected[0]); P=np.array(records[sample['index']]['matrices']['logit_average'])
        fps,sols=static_rows(records[sample['index']],[0,8])
        if any(not r.get('ok') for r in fps): raise RuntimeError('Real fixed-point smoke failed')
        tasks,_=build_tasks(P,[8],sols,15.)
        probes=[next(t for t in tasks if t['kind']==k) for k in ('flow','map','averaged')]
        cells=[]
        for t in probes: cells+=execute(t)
        if any(r.get('label') in ('error','solver_fail') for r in cells): raise RuntimeError('Trajectory smoke failed')
        write(out/'smoke-fixed.json',fps); write(out/'smoke-cells.json',[stripped(r) for r in cells])
        metrics=dict(label_agreement=strict_score(cells),control_pass=1.,source_records=len(records),selected=len(selected),matched=len(matched),
                     selected_a=sum(r['set']=='a' for r in selected),selected_b=sum(r['set']=='b' for r in selected),selected_c=sum(r['set']=='c' for r in selected))
        state=dict(exploitability_E0=None,regularized_gap_Etau=None,max_real_eigenvalue=None,oscillation_amplitude=None,cyclic_share_kappa=None,scope='Numerical preflight, excluded from empirical prediction aggregation')
    else:
        if args.index is None: ap.error('--index is required')
        records=json.loads(DATA.read_text()); record=records[args.index]; P=np.array(record['matrices']['logit_average'])
        info=matrix_info(P); sensitivity=matrix_info(P,tol=1e-3)
        write(out/'matrix.json',dict(record=record,classification=info,tie_sensitivity_1e3=sensitivity,source_index=args.index))
        fps,solutions=static_rows(record,args.tau_indices,not args.static_only)
        write(out/'fixed-points.json',fps); progress(out,.05,phase='fixed_points',failures=sum(not r.get('ok') for r in fps))
        tasks,rows=build_tasks(P,args.tau_indices,solutions,args.cell_seconds) if not args.static_only else ([],[])
        with (out/'cells.jsonl').open('w') as f:
            for r in rows: f.write(json.dumps(clean(stripped(r)))+'\n')
            if tasks:
                with ProcessPoolExecutor(max_workers=args.workers) as pool:
                    futures=[pool.submit(execute,t) for t in tasks]
                    for j,future in enumerate(as_completed(futures)):
                        got=future.result(); rows+=got
                        for r in got: f.write(json.dumps(clean(stripped(r)))+'\n')
                        f.flush(); progress(out,.05+.9*(j+1)/len(tasks),tasks_done=j+1,tasks_total=len(tasks),label_agreement=strict_score(rows))
        if args.static_only:
            # Static robustness carries no dynamics score, never a surrogate success.
            metrics=dict(label_agreement=None,n_fixed_point_failures=sum(not r.get('ok') for r in fps),static_only=True)
            state=dict(exploitability_E0=None,regularized_gap_Etau=None,max_real_eigenvalue=None,oscillation_amplitude=None,cyclic_share_kappa=info['cyclic_share_kappa'])
            for key in ('exploitability_E0','regularized_gap_Etau'):
                vals=[r[key] for r in fps if r.get('ok') and r.get(key) is not None]
                state[key]=float(np.median(vals)) if vals else None
        else:
            if not rows: raise RuntimeError('No dynamics cells')
            metrics,state=summarize(rows,fps,info); figure(out,rows,f"{record['judge']} / {record['id']} / set {info['set']}")
        state.update(source_run=record['source_run'],source_index=args.index,prompt=record['id'],judge=record['judge'],set=info['set'],source_sha256=record['source_sha256'],tau_indices=args.tau_indices)
    state['wall_seconds']=time.monotonic()-start
    write(out/'result.json',dict(metrics=metrics,state=state,cost=0.,tracking_url=None,cpu_chip_hours=args.chips*state['wall_seconds']/3600))
    progress(out,1.,**metrics)
    print(json.dumps(clean(dict(metrics=metrics,state=state))),flush=True)


if __name__=='__main__': main()
