"""Conservative, time-based tail summaries; no label from a predicted sign."""
import math
import numpy as np
from scipy.special import softmax, logsumexp, xlogy
from scipy.signal import find_peaks


def summarize(m, t, y):
    t=np.asarray(t); y=np.asarray(y)
    assert len(t)==len(y) and len(t)>1
    p=softmax(y[:,m.m:]@m.Q.T,axis=1)
    r=y[:,:m.m]@m.Q.T
    escape_threshold=.01/m.n
    escaped=np.flatnonzero(p.min(axis=1)>=escape_threshold)
    escape_time=float(t[escaped[0]]-t[0]) if len(escaped) and p[0].min()<escape_threshold else None
    tail=t >= t[0]+.8*(t[-1]-t[0]); prev=(t>=t[0]+.6*(t[-1]-t[0])) & ~tail
    if tail.sum()<8: tail=np.arange(len(t))>=max(0,len(t)-32)
    pt=p[tail]; yt=y[tail]; tt=t[tail]
    amp=float(np.ptp(pt,axis=0).sum()); dev=np.abs(pt-1/m.n).sum(axis=1)
    speed=float(np.linalg.norm(m.rhs(t[-1],y[-1]),ord=np.inf))
    ap=pt@m.A.T
    e0=ap.max(axis=1)
    et=m.tau*(logsumexp(ap/m.tau,axis=1)-math.log(m.n))+m.tau*xlogy(pt,pt*m.n).sum(axis=1)
    # Require the rewards, logits and policy to approach the uniform fixed point.
    converged=bool(dev.max()<1e-6 and amp<1e-6 and np.max(abs(yt))<1e-5 and speed<1e-7)
    reward=np.linalg.norm(r[tail],axis=1)
    previous=r[prev] if prev.sum()>=2 else r[:max(1,len(r)//2)]
    # A finite bound on r is an observation, not a global boundedness proof.
    reward_growth=float(reward.max()/max(np.linalg.norm(previous,axis=1).max(),1e-12))
    lead=np.argmax(pt,axis=1)
    switches=np.flatnonzero(np.diff(lead)!=0)+1
    # Ignore argmax switches at numerical ties close to uniform.
    switches=np.array([i for i in switches if dev[i]>1e-4],dtype=int)
    dwells=np.diff(tt[switches])
    periodic=False; period=None; cv=None; return_error=None; seed=None
    if len(tt)>16 and amp>1e-5:
        # Uniform interpolation is used only for finding peaks, never to score closure.
        tu=np.linspace(tt[0],tt[-1],min(16385,max(1025,len(tt))))
        coord=int(np.argmax(np.ptp(pt,axis=0)))
        pu=np.interp(tu,tt,pt[:,coord]); peaks,_=find_peaks(pu,prominence=max(.1*np.ptp(pu),1e-6))
        if len(peaks)>=5:
            peaks=peaks[-9:]; periods=np.diff(tu[peaks]); period=float(np.median(periods));cv=float(np.std(periods)/period)
            # Compare full centered state at equally phased peaks. This rejects slow face drift.
            zs=np.array([[np.interp(u,tt,yt[:,j]) for j in range(yt.shape[1])] for u in tu[peaks]])
            scale=max(float(np.linalg.norm(np.ptp(yt,axis=0))),1e-8)
            return_error=float(np.max(np.linalg.norm(np.diff(zs,axis=0),axis=1))/scale)
            mid=len(pt)//2; a1=np.ptp(pt[:mid],axis=0).sum();a2=np.ptp(pt[mid:],axis=0).sum()
            periodic=bool(cv<.02 and return_error<.02 and .9<a2/max(a1,1e-15)<1.1 and pt.min()>1e-10 and reward_growth<1.1)
            seed=zs[-2].tolist()
    # Growing dwell times must compare repeated visits to the same vertex,
    # not adjacent switches between potentially unequal dwell phases.
    visits=tt[switches[lead[switches]==0]] if len(switches) else np.array([])
    v=np.diff(visits); dwell_growth=float(np.median(v[1:]/v[:-1])) if len(v)>=4 else None
    trough_slope=None
    if len(switches)>=5:
        minima=[p[tail][switches[j]:switches[j+1]].min() for j in range(len(switches)-1)]
        trough_slope=float(np.polyfit(np.arange(len(minima)),np.log(np.maximum(minima,1e-300)),1)[0])
    hetero=bool(dwell_growth is not None and dwell_growth>1.1 and trough_slope is not None and trough_slope<-.01)
    return dict(escape_observed_time=escape_time,escape_min_probability_threshold=escape_threshold,converged=converged,periodic_candidate=periodic,period=period,period_cv=cv,
        state_return_relative_error=return_error,orbit_seed=seed,tail_points=int(tail.sum()),
        min_probability=float(pt.min()),reward_norm_max=float(reward.max()),reward_growth_ratio=reward_growth,
        max_state=float(np.max(abs(yt))),final_residual=speed,final_l1=float(dev[-1]),
        leading_switches=int(len(switches)),last_dwells=dwells[-16:].tolist(),same_vertex_dwell_growth=dwell_growth,
        log_trough_slope=trough_slope,heteroclinic_candidate=hetero,
        exploitability_E0=float(e0.mean()),regularized_gap_Etau=float(et.mean()),
        max_real_eigenvalue=float(np.linalg.eigvals(m.jac(0,np.zeros(2*m.m))).real.max()),
        oscillation_amplitude=amp,cyclic_share_kappa=1.)
