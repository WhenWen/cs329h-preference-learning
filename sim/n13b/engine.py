"""Accepted-step integrations with restarts, wall censoring and full-state tails."""
import json
import math
import time
from pathlib import Path
import numpy as np
from scipy.integrate import LSODA
from scipy.special import softmax,logsumexp,xlogy
from sim.n13b.model import Model
from sim.n13b.storage import Store
from sim.n13b.history import summarize
from sim.n13b.orbits import shoot


def original_hopf_start(par):
    # Exact initialisation in n13 67ca98ab: replay is necessary because r was not saved.
    m=Model(par['n'],par['c'],par['tau'],par['alpha'],1.)
    rng=np.random.default_rng(0); n=m.n
    for j,size in enumerate(np.geomspace(1e-3,3.,30)):
        d=rng.normal(size=(2,n));d-=d.mean(axis=1,keepdims=True);d/=np.linalg.norm(d,axis=1,keepdims=True)
        if j==0:d[1]=d[0]
        if par['start_id']==f'radial-{j:02}':return np.r_[m.Q.T@(size*d[0]),m.Q.T@(size*d[1])]
    for floor in (1e-3,1e-6):
        p=np.full(n,floor);p[0]=1-(n-1)*floor;x=np.log(p);x-=x.mean()
        for sign in (-1,0,1):
            if par['start_id']==f'boundary-{floor:g}-{sign}':
                return np.r_[m.Q.T@(sign*3*x/np.linalg.norm(x)),m.Q.T@x]
    raise ValueError('unknown original start')


def escape_estimate(m,y):
    r,x,p,mu,S=m.unpack(y);D=float(np.ptp(r))
    logT=math.log(m.tau/m.alpha)+D/m.tau
    if m.lam==1:esc=math.exp(min(logT,700))
    else:esc=m.n*D/(m.alpha*(1-m.lam))
    return dict(D0=D,escape_estimate=esc,log_escape_onpolicy=logT,k_assumed=1.,
                initial_min_p=float(p.min()),initial_l1=float(np.abs(p-1/m.n).sum()))


def integrate(m,y0,target,tag,wall=400,rtol=1e-10,atol=1e-12,stop_converged=True,checkpoint=True):
    store=Store();out=store.root/'checkpoints';out.mkdir(exist_ok=True)
    cp=out/(tag+'.npz');done=out/(tag+'.json')
    if checkpoint and done.exists():
        result=json.loads(done.read_text())
        if result['completed']:return result
    t=0.;y=np.array(y0,float);hist_t=[0.];hist_y=[y.copy()]
    if checkpoint and cp.exists():
        with np.load(cp) as s:
            assert abs(float(s['target'])-target)<1e-9*max(1,target)
            t=float(s['t']);y=s['y'];hist_t=s['times'].tolist();hist_y=list(s['states'])
    begin=time.monotonic();last_save=begin;previous_check=0;convergence_hits=0
    rate=float(np.linalg.eigvals(m.jac(0,np.zeros(len(y)))).real.max())
    solver=None;message='target reached';completed=t>=target
    def save():
        if not checkpoint:return
        temp=cp.with_suffix('.tmp.npz')
        np.savez_compressed(temp,t=t,y=y,target=target,times=np.array(hist_t),states=np.array(hist_y))
        temp.replace(cp);store.put(cp)
    if not completed:
        solver=LSODA(m.rhs,t,y,target,rtol=rtol,atol=atol,jac=m.jac)
        while solver.status=='running':
            if time.monotonic()-begin>=wall:
                message='wall-censored';break
            msg=solver.step()
            if solver.status=='failed':raise RuntimeError('LSODA failed: '+str(msg))
            t=float(solver.t);y=solver.y.copy()
            if not np.isfinite(y).all():raise RuntimeError('nonfinite state')
            hist_t.append(t);hist_y.append(y.copy())
            # Retain the most recent accepted steps densely, and a thinned early history.
            if len(hist_t)>49152:
                keep=list(range(0,32768,2))+list(range(32768,len(hist_t)))
                hist_t=[hist_t[i] for i in keep];hist_y=[hist_y[i] for i in keep]
            if stop_converged and rate<0 and t-previous_check>max(1.,min(100.,.1/max(abs(rate),1e-12))):
                previous_check=t
                if np.max(abs(y))<1e-8 and np.linalg.norm(m.rhs(t,y),ord=np.inf)<1e-9:convergence_hits+=1
                else:convergence_hits=0
                if convergence_hits>=3:
                    # Earlier large tail motion must not invalidate a witnessed final return.
                    message='uniform return observed';completed=True;break
            if time.monotonic()-last_save>45:save();last_save=time.monotonic()
        if solver.status=='finished':completed=True
    save()
    if len(hist_t)<2:raise RuntimeError('integration produced no history')
    summary=summarize(m,np.array(hist_t),np.array(hist_y))
    if message=='uniform return observed':
        summary['converged']=True
        summary['periodic_candidate']=False
    result=dict(**summary,t_reached=t,target=target,completed=completed,message=message,
                y_final=y.tolist(),wall_seconds=time.monotonic()-begin,history_checkpoint=str(cp.relative_to(store.root)),
                initial_y=np.asarray(y0).tolist(),early_uniform_return=message=='uniform return observed')
    if checkpoint:
        path=store.json(Path('checkpoints')/(tag+'.json'),result)
        # Long histories include reward norms, minimum policy, leader, E0 and E_tau.
        times=np.array(hist_t);states=np.array(hist_y)
        ix=np.unique(np.linspace(0,len(times)-1,min(8192,len(times)),dtype=int))
        z=states[ix];p=softmax(z[:,m.m:]@m.Q.T,axis=1);ap=p@m.A.T
        et=m.tau*(logsumexp(ap/m.tau,axis=1)-math.log(m.n))+m.tau*xlogy(p,p*m.n).sum(axis=1)
        vals=np.column_stack((times[ix],np.linalg.norm(z[:,:m.m],axis=1),p.min(axis=1),p.argmax(axis=1),ap.max(axis=1),et,z,p))
        path=store.root/'shared/results/n13b'/store.run/(tag+'-history.csv');path.parent.mkdir(parents=True,exist_ok=True)
        np.savetxt(path,vals,delimiter=',',header='t,reward_norm,min_p,leading_index,E0,Etau,'+','.join('z'+str(i) for i in range(z.shape[1]))+','+','.join('p'+str(i) for i in range(m.n)),comments='')
        store.put(path)
    return result


def variant(task):
    par,y0,tag,lam,alpha,tau,wall,cap=task
    m=Model(par['n'],par['c'],tau,alpha,lam);est=escape_estimate(m,np.array(y0))
    rate=np.linalg.eigvals(m.jac(0,np.zeros(2*m.m))).real.max()
    requested=max(100.,30/max(abs(rate),1e-12),2*est['escape_estimate'])
    target=min(cap,requested)
    result=integrate(m,y0,target,tag,wall=wall)
    result.update(tag=tag,lam=lam,alpha=alpha,tau=tau,**est,requested_target=requested,horizon_capped=requested>cap)
    result['classification']='unresolved'
    if result['converged']:
        result['classification']='starvation_transient' if est['initial_min_p']<1e-4 and est['initial_l1']>.1 else 'slow_return'
    elif result['heteroclinic_candidate']:result['classification']='heteroclinic_candidate'
    elif result['reward_growth_ratio']>1.2 and result['reward_norm_max']>100:result['classification']='reward_divergence_candidate'
    if result['periodic_candidate']:
        factory=lambda _:Model(par['n'],par['c'],tau,alpha,lam)
        orbit=shoot(factory,0.,np.array(result['orbit_seed']),result['period'],deadline=time.monotonic()+min(90,wall))
        result['orbit']=orbit
        if orbit.get('accepted') and orbit.get('stable'):result['classification']='interior_periodic_orbit'
        else:result['classification']='recurrence_unverified'
    Store().json(Path('checkpoints')/(tag+'-classified.json'),result)
    return result


def basin_one(task):
    par,j,seed_y,orbit,wall=task
    m=Model(par['n'],par['c'],par['tau'],par['alpha'],par['lam'])
    # This operational basin estimate has a stated finite horizon and explicit unresolved mass.
    est=escape_estimate(m,seed_y)
    target=min(1e7,max(100.,30/max(abs(np.linalg.eigvals(m.jac(0,np.zeros(2*m.m))).real.max()),1e-12),20*orbit['period'],2*est['escape_estimate']))
    result=integrate(m,seed_y,target,f'basin-{j:03}',wall=wall,checkpoint=False)
    label='unresolved';distance=None
    if result['converged']:label='uniform'
    elif result['periodic_candidate']:
        states=np.array(orbit['orbit_states']);distance=float(np.min(np.linalg.norm(states-np.array(result['y_final']),axis=1)))
        # Distance to sampled orbit is bounded by mesh spacing; report that resolution.
        mesh=float(np.max(np.linalg.norm(np.diff(states,axis=0),axis=1)))
        if distance<max(1e-4,mesh) and abs(result['period']/orbit['period']-1)<.03:label='periodic_orbit'
    return dict(start=j,label=label,completed=result['completed'],horizon=result['t_reached'],
                distance_to_orbit=distance,oscillation_amplitude=result['oscillation_amplitude'],initial_y=np.asarray(seed_y).tolist())
