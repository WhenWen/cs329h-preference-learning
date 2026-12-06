"""The block07 update, chunked without changing its legacy random stream."""
import numpy as np
from numba import njit, _helperlib
from sim.block07.sample import sm, counts, fit

@njit
def initialize(r,x,seed):
    np.random.seed(seed)
    # The original simulate consumes a direction even when start is zero.
    n=len(r);d=np.random.normal(0.,1.,n);d-=d.mean();d/=np.linalg.norm(d)
    return r.copy(),x.copy()

def rng_get():
    index,values=_helperlib.rnd_get_state(_helperlib.rnd_get_np_state_ptr())
    return [index,list(values)]

def rng_set(state):
    _helperlib.rnd_set_state(_helperlib.rnd_get_np_state_ptr(),(int(state[0]),[int(v) for v in state[1]]))

@njit
def advance(P,tau,lam,alpha,B,alg,h,r0,x0,begin,end,first,stride):
    r=r0.copy();x=x0.copy();n=len(P)
    capacity=max(0,(end-max(begin,first))//stride+1)
    tail=np.empty((capacity,n));states=np.empty((capacity,2*n));used=0
    for t in range(begin,end):
        p=sm(x);mu=(1-lam)/n+lam*p;W,T=counts(mu,P,B)
        if alg=='reward':
            S=1/(1+np.exp(-np.minimum(700.,np.maximum(-700.,r[:,None]-r[None,:]))))
            r-=h*alpha*(W*S-T).sum(1);r-=r.mean()
        else:
            r,status=fit(W,T,alg,r)
            if status:return r,x,tail[:used],states[:used],status
        x=(1-h)*x+h*r/tau;x-=x.mean()
        if not np.isfinite(x).all() or np.max(np.abs(x))>1e6:
            return r,x,tail[:used],states[:used],4
        if t>=first and (t-first)%stride==0:
            tail[used]=sm(x);states[used,:n]=r;states[used,n:]=x;used+=1
    return r,x,tail[:used],states[:used],0
