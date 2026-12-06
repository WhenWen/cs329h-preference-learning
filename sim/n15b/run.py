"""n15b extension. Numerical work runs only on a compute host."""
import argparse
import csv
import hashlib
import json
import math
from multiprocessing import Pool
import os
from pathlib import Path
import time

import numpy as np
from scipy.special import expit
from sim.n15 import compare as old
from sim.r3 import dyn
from sim.block3.core import family as f4_family

METHODS = ('nashmd', 'nashmd_decay', 'omwu', 'avg_const', 'avg_harm', 'avg_pow')
TAUS = (.05, .1, .3)

class Method(old.Method):
    def __init__(self, *args):
        super().__init__(*args)
        self.qps = 2 if self.name in ('omwu', 'eg') else 1
        self._cached_xb = self._cached_value = None

    def step(self, z, t):
        if self.name == 'omwu':
            x, xb = z[:self.n], z[self.n:]
            if self._cached_xb is not None and np.array_equal(xb,self._cached_xb):
                previous = self._cached_value
            else:
                previous = self.M(old.sm(xb))
            a, s = 1-self.step_size*self.tau, self.step_size
            xb1 = old.cen(a*x+s*(self.tau*self.lr+previous))
            current = self.M(old.sm(xb1))
            x1 = old.cen(a*x+s*(self.tau*self.lr+current))
            self._cached_xb, self._cached_value = xb1.copy(), current.copy()
            return np.concatenate([x1,xb1])
        if self.name in ('nashmd', 'nashmd_decay'):
            eta = self.step_size if self.name == 'nashmd' else 2 / (self.tau * (t + 2))
            xm = old.cen((1-eta*self.tau)*z + eta*self.tau*self.lr)
            return old.cen(xm + eta*self.M(old.sm(xm)))
        return super().step(z, t)

class Signal:
    def __init__(self, P, kind):
        self.P, self.A, self.kind = P, P-.5, kind
        self.r = None
        self.calls = 0
        self.max_residual = 0.

    def __call__(self, p):
        self.calls += 1
        if self.kind == 'ipo':
            return self.A @ p
        if np.any(p < 0) or not np.isfinite(p).all():
            raise ValueError('Invalid sampling policy')
        r, err = dyn.r_star(self.P, p, self.r, tol=1e-13)
        if err > 1e-10:
            r, err = dyn.r_star(self.P, p, None, tol=1e-13)
        if not np.isfinite(r).all() or err > 1e-9:
            raise RuntimeError(f'BT unweighted residual {err}')
        self.r = r
        self.max_residual = max(self.max_residual, err)
        return r

    def derivative(self, p):
        return self.A if self.kind == 'ipo' else dyn.dr_star(self.P, p, self(p))


def matrix(fam, index):
    if fam in ('F2','F3'):
        name, P = old.matrices(fam)[index]
        return name, P
    if fam == 'F4':
        k, s, draw = index//60, (index%60)//20, index%20
        kappa, strength = (0.,.25,.5,.75,1.)[k], (.5,1.,2.)[s]
        P, _, _ = f4_family('F4', kappa, strength, draw)
        return f'F4_k{kappa:g}_s{strength:g}_d{draw}', P
    if fam == 'Arena':
        obj = json.loads(Path('data/n15b/arena.json').read_text())
        if obj['hash_r1_format'] != '671fa39bd44b7377':
            raise ValueError('Wrong n11 matrix')
        P = np.array(obj['P'])
        # n11 finish_P: upper triangle clipping and exact complementation.
        U = np.triu(np.clip(P, .001, .999),1)
        P = U + np.tril(1-U.T,-1) + .5*np.eye(len(P))
        return 'Arena_671fa39bd44b7377', P
    raise ValueError(fam)


def equilibrium(P, kind, tau):
    mod = dyn.Model(P)
    x = np.zeros(len(P))
    for t in np.geomspace(max(1.,tau), tau, 12):
        x, err, ok = mod.fixed_point(kind, float(t), x)
        if not ok or err > 1e-8:
            raise RuntimeError(f'{kind} equilibrium residual {err} at {t}')
    # Independent, unweighted validation.
    sig = Signal(P,kind)
    res = np.max(np.abs(old.cen(x - sig(old.sm(x))/tau)))
    if res > 1e-8:
        raise RuntimeError(f'{kind} reference failed validation: {res}')
    return x


def spectrum(meth, xfix, sig):
    n, V = meth.n, old.basis(meth.n)
    p = old.sm(xfix)
    if meth.name.startswith('avg'):
        J = dyn.jsm(p) @ sig.derivative(p) / meth.tau
        J = V.T @ J @ V
        if meth.name == 'avg_const':
            J = (1-meth.step_size)*np.eye(n-1)+meth.step_size*J
        else:
            ev = np.linalg.eigvals(J-np.eye(n-1))
            return None, float(ev.real.max()), ev
    elif meth.name in ('nashmd','nashmd_decay'):
        if meth.name == 'nashmd_decay':
            return None, None, np.array([])
        b = meth.step_size*meth.tau
        q = old.sm((1-b)*xfix+b*meth.lr)
        J = (1-b)*(np.eye(n)+meth.step_size*sig.derivative(q)@dyn.jsm(q))
        J = V.T @ J @ V
    elif meth.name == 'omwu':
        s, a = meth.step_size, 1-meth.step_size*meth.tau
        D = V.T @ (sig.derivative(p) @ dyn.jsm(p)) @ V
        I = np.eye(n-1)
        J = np.block([[a*(I+s*D),s*s*(D@D)],[a*I,s*D]])
    else:
        raise ValueError(meth.name)
    ev = np.linalg.eigvals(J)
    return float(np.abs(ev).max()), float(ev.real.max()), ev


def trajectory(meth, x0, pfix, P, cap, deadline, small=False):
    z = meth.init(x0)
    meth._cached_xb = meth._cached_value = None
    A, rho = P-.5, np.ones(len(P))/len(P)
    d0 = float(np.abs(meth.state_policy(z)-pfix).sum())
    records = []
    first = sustained = first_mu = sustained_mu = None
    first_seconds = sustained_seconds = first_queries = sustained_queries = None
    threshold = max(1e-10, d0*math.exp(-10)) if small else 1e-10
    calls_start, t0 = meth.M.calls, time.perf_counter()
    update_calls = 0
    status = 'cap'
    for t in range(cap+1):
        ps = meth.state_policy(z)
        p = meth.policy(z)
        if not np.isfinite(p).all() or not np.isfinite(z).all():
            raise RuntimeError('Nonfinite trajectory')
        gap = old.E_tau(p,A,meth.tau,rho)
        mgap = old.E_tau(ps,A,meth.tau,rho)
        dist = float(np.abs(ps-pfix).sum())
        for field, val in [('policy',gap),('state',mgap)]:
            if field == 'policy':
                if val < 1e-6:
                    if first is None:
                        first = t; first_seconds = time.perf_counter()-t0; first_queries = update_calls
                    if sustained is None:
                        sustained = t; sustained_seconds = time.perf_counter()-t0; sustained_queries = update_calls
                else:
                    sustained = None; sustained_seconds = None; sustained_queries = None
            else:
                if val < 1e-6:
                    if first_mu is None: first_mu = t
                    if sustained_mu is None: sustained_mu = t
                else: sustained_mu = None
        if t < 200 or t % max(1,cap//1000) == 0 or t == cap:
            records.append((t,ps.copy(),p.copy(),gap,mgap,update_calls))
        if t >= 200 and dist < threshold:
            status = 'fixed_point'; break
        if t == cap: break
        if time.monotonic() >= deadline:
            status = 'time_censored'; break
        before = meth.M.calls
        z = meth.step(z,t)
        update_calls += meth.M.calls-before
    if records[-1][0] != t:
        records.append((t,ps.copy(),p.copy(),gap,mgap,update_calls))
    tail = [r for r in records if r[0] >= .8*t]
    arr = np.array([r[1] for r in tail])
    amp = float(np.ptp(arr,axis=0).max()) if len(arr)>1 else None
    return dict(iterations=t,status=status,d0=d0,d_final=dist,
                seconds=time.perf_counter()-t0,update_signal_calls=update_calls,
                all_signal_calls=meth.M.calls-calls_start,
                first_Etau_step=first,sustained_Etau_step=sustained,
                seconds_to_Etau=first_seconds,sustained_seconds_to_Etau=sustained_seconds,
                queries_to_Etau=first_queries,
                sustained_queries_to_Etau=sustained_queries,
                first_state_Etau_step=first_mu,sustained_state_Etau_step=sustained_mu,
                final_policy=p.tolist(),final_state_policy=ps.tolist(),
                exploitability_E0=old.E_0(p,A),regularized_gap_Etau=gap,
                state_regularized_gap_Etau=mgap,oscillation_amplitude=amp,
                tail_gap_max=float(max(r[3] for r in tail)),
                trace=[dict(step=r[0],gap=r[3],state_gap=r[4],queries=r[5]) for r in records[::max(1,len(records)//80)]])


def task_run(task):
    P = np.array(task['P']); tau=task['tau']; kind=task['signal']; nm=task['method']; step=task['step']
    n=len(P); lr=np.full(n,-np.log(n)); start=time.monotonic()
    sig=Signal(P,kind); meth=Method(nm,sig,tau,lr,step)
    xs=np.array(task['xsig']); xfix=xs.copy()
    if nm == 'nashmd':
        b=step*tau
        # Geometric mixture q has temperature tau/(1-b); p has logits x_q/(1-b).
        xfix=equilibrium(P,kind,tau/(1-b))/(1-b)
    radius, maxre, eig = spectrum(meth,xfix,sig)
    zs = old.fixed_state(meth,xfix)
    if nm not in ('nashmd_decay',):
        residual=float(np.max(abs(meth.step(zs,10**9)-zs)))
        if residual>1e-8: raise RuntimeError(f'method fixed-point residual {residual}')
    else: residual=None
    if radius is not None:
        pred='converged' if radius<1-1e-8 else 'not_converged' if radius>1+1e-8 else 'unknown'
        need=30/max(abs(math.log(max(radius,1e-300))),1e-12)
        horizon=min(task['cap'],max(200,int(math.ceil(need))))
        slow=need>task['cap']
    else:
        # T5a supports IPO averaging; DPO extrapolations are explicitly Jacobian predictions.
        pred='converged' if (nm=='nashmd_decay' and kind=='ipo') or (maxre is not None and maxre<-1e-8) else 'unknown'
        horizon=task['cap']; slow=True
    direction=old.fixed_direction(n)
    small=trajectory(meth,xfix+1e-3*direction,old.sm(xfix),P,horizon,start+task['budget_s']/2,True)
    converged=small['d_final']<=max(1e-10,small['d0']*math.exp(-10))
    grew=small['d_final']>small['d0']*10
    resolved=pred!='unknown' and (converged or (pred=='not_converged' and grew))
    obs='converged' if converged else 'not_converged' if grew else 'unresolved'
    sig.r=None
    large=trajectory(meth,xs+direction,old.sm(xfix),P,task['cap'],time.monotonic()+task['budget_s']/2)
    return dict(cell=task['cell'],family=task['family'],signal=kind,tau=tau,method=nm,step=step,
                paper_step=task['paper'],n=n,pred=pred,obs=obs,resolved=resolved,slow=slow,
                agrees=resolved and pred==obs,spectral_radius=radius,max_real_eigenvalue=maxre,
                eigenvalues=[[float(e.real),float(e.imag)] for e in eig],
                fixed_point_residual=residual,method_fixed_point=old.sm(xfix).tolist(),
                signal_fixed_point=old.sm(xs).tolist(),nash_fixed_point=task['p_tau'],
                cyclic_share_kappa=task['kappa'],bt_max_unweighted_residual=sig.max_residual,
                small=small,large=large,elapsed_seconds=time.monotonic()-start)


def qualify():
    checks=[]
    P=old.f2_matrix(.05,.2,.45); tau=.1; lr=np.full(3,-np.log(3))
    for kind in ('ipo','dpo'):
        x=equilibrium(P,kind,tau)
        for nm,step in [('omwu',.2),('nashmd',.2),('avg_const',.1)]:
            xf=x if nm!='nashmd' else equilibrium(P,kind,tau/(1-step*tau))/(1-step*tau)
            sig=Signal(P,kind); m=Method(nm,sig,tau,lr,step)
            rad,_,_=spectrum(m,xf,sig)
            numeric=old.map_radius(m,old.fixed_state(m,xf))
            assert abs(rad-numeric)<2e-5,(kind,nm,rad,numeric)
            checks.append(abs(rad-numeric))
        sig=Signal(P,kind)
        p=np.array([1-2e-15,1e-15,1e-15]); r=sig(p)
        if kind=='dpo': assert np.max(abs((expit(r[:,None]-r[None,:])-P)@p))<1e-9
    name, real=matrix('Arena',0)
    assert len(real)==36
    for fam, idx in [('F4',0),('F4',299),('Arena',0)]:
        _, Q=matrix(fam,idx)
        assert np.max(abs(Q+Q.T-1))<1e-14
        for kind in ('ipo','dpo'):
            x=equilibrium(Q,kind,.05)
            if kind=='ipo': assert old.E_tau(old.sm(x),Q-.5,.05,np.ones(len(Q))/len(Q))<1e-10
    return dict(control_pass=1.,label_agreement=1.,max_spectrum_error=max(checks)), dict(
        exploitability_E0=None,regularized_gap_Etau=None,max_real_eigenvalue=None,
        oscillation_amplitude=None,cyclic_share_kappa=None)


def clean(obj):
    if isinstance(obj,dict): return {k:clean(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)): return [clean(v) for v in obj]
    if isinstance(obj,np.ndarray): return clean(obj.tolist())
    if isinstance(obj,(np.floating,float)): return float(obj) if np.isfinite(obj) else None
    if isinstance(obj,np.integer): return int(obj)
    if isinstance(obj,np.bool_): return bool(obj)
    return obj


def write_json(path,obj):
    path.write_text(json.dumps(clean(obj),allow_nan=False,indent=1)+'\n')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--family',choices=['F2','F3','F4','Arena'],required=True)
    ap.add_argument('--index',type=int,default=0)
    ap.add_argument('--tau',type=float,required=True)
    ap.add_argument('--signal',choices=['ipo','dpo'],default='ipo')
    ap.add_argument('--methods',default=','.join(METHODS))
    ap.add_argument('--cap',type=int,default=100000)
    ap.add_argument('--workers',type=int,default=16)
    ap.add_argument('--budget-s',type=float,default=300)
    ap.add_argument('--smoke',action='store_true')
    a=ap.parse_args(); start=time.monotonic()
    out=Path(os.environ['LOOP_RUN_DIR']); out.mkdir(parents=True,exist_ok=True)
    rid=os.environ.get('LOOP_RUN_ID','unknown')
    def progress(f,metrics):
        with (out/'progress.jsonl').open('a') as fp: fp.write(json.dumps(dict(fraction=f,metrics=metrics))+'\n')
    progress(0.,{})
    name,P=matrix(a.family,a.index)
    xi=equilibrium(P,'ipo',a.tau)
    xs=xi if a.signal=='ipo' else equilibrium(P,'dpo',a.tau)
    meta=dict(cell=name,family=a.family,P=P.tolist(),tau=a.tau,signal=a.signal,
              xsig=xs.tolist(),p_tau=old.sm(xi).tolist(),kappa=old.cyclic_share(P),
              source_hash=hashlib.sha256(P.tobytes()).hexdigest(),configuration=vars(a))
    write_json(out/f'{rid}-matrix.json',meta)
    tasks=[]
    for nm in a.methods.split(','):
        grid=[(0.,True)] if nm=='nashmd_decay' else old.step_grid(nm,a.tau,P,a.cap,len(P))
        if a.smoke: grid=grid[-1:]
        for step,paper in grid:
            tasks.append(dict(meta,method=nm,step=step,paper=paper,cap=a.cap,budget_s=a.budget_s))
    rows=[]
    with Pool(a.workers) as pool:
        for row in pool.imap_unordered(task_run,tasks):
            rows.append(row)
            with (out/f'{rid}-rows.jsonl').open('a') as fp: fp.write(json.dumps(clean(row),allow_nan=False)+'\n')
            progress(len(rows)/len(tasks),dict(completed=len(rows),total=len(tasks)))
    if not rows: raise RuntimeError('No rows')
    flat=[]
    for r in rows:
        scalars={k:v for k,v in r.items() if not isinstance(v,(dict,list))}
        for size in ('small','large'):
            for k,v in r[size].items():
                if not isinstance(v,(dict,list)): scalars[f'{size}_{k}']=v
        flat.append(scalars)
    with (out/f'{rid}-cells.csv').open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(flat[0]))
        writer.writeheader(); writer.writerows(flat)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(6,3.5))
    colors=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#56B4E9']
    for nm,color in zip(a.methods.split(','),colors):
        rr=min((r for r in rows if r['method']==nm),key=lambda r:r['large']['regularized_gap_Etau'])
        trace=rr['large']['trace']
        ax.loglog([max(1,t['queries']) for t in trace],
                  [max(1e-15,t['gap']) for t in trace],label=nm,color=color)
    ax.axhline(1e-6,color='black',lw=.7,ls='--')
    ax.set(xlabel='Update signal calls',ylabel='Regularized gap E_tau',
           title=f'{name}, tau={a.tau:g}, {a.signal.upper()}\nLowest final-gap setting for each method')
    ax.legend(fontsize=7); fig.tight_layout()
    for ext in ('png','pdf'): fig.savefig(out/f'{rid}-gap.{ext}',dpi=150)
    plt.close(fig)
    resolved=[r for r in rows if r['resolved']]
    agreements=sum(r['agrees'] for r in rows)
    metrics=dict(label_agreement=agreements/len(rows),label_agreement_resolved=(agreements/len(resolved) if resolved else None),
                 label_agreement_upper=(agreements+len(rows)-len(resolved))/len(rows),
                 rows=len(rows),resolved_rows=len(resolved),unresolved_rows=len(rows)-len(resolved))
    for nm in a.methods.split(','):
        rr=[r for r in rows if r['method']==nm]
        reached=[r['large']['sustained_queries_to_Etau'] for r in rr if r['large']['sustained_queries_to_Etau'] is not None]
        metrics[f'best_sustained_queries_{nm}']=min(reached) if reached else None
        metrics[f'final_gap_min_{nm}']=min(r['large']['regularized_gap_Etau'] for r in rr)
    state={k:float(np.median([r['large'][k] for r in rows if r['large'][k] is not None]))
           for k in ('exploitability_E0','regularized_gap_Etau','oscillation_amplitude')}
    eigen=[r['max_real_eigenvalue'] for r in rows if r['max_real_eigenvalue'] is not None]
    state.update(max_real_eigenvalue=max(eigen) if eigen else None,cyclic_share_kappa=meta['kappa'],
                 spectrum_convention='Map eigenvalue real parts; stability uses modulus <1. Decreasing averaging uses continuous-time generator real parts.',
                 evidence='measured',n11_matrix_hash='671fa39bd44b7377' if a.family=='Arena' else None)
    write_json(out/'result.json',dict(metrics=metrics,state=state,cost=0.,tracking_url='',
               cpu_seconds=time.monotonic()-start,configuration=vars(a)))
    progress(1.,metrics)
    print(json.dumps(clean(metrics)),flush=True)

if __name__=='__main__':
    main()
