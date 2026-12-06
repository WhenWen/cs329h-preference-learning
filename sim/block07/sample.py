"""Exact finite-batch sufficient statistics and compiled sampled trajectories."""
import numpy as np
from numba import njit

@njit
def sm(x):
    y=np.exp(x-x.max()); return y/y.sum()

@njit
def counts(mu,P,B):
    n=len(mu); W=np.zeros((n,n)); T=np.zeros((n,n))
    remaining=B; mass=1.
    # Ordered iid draws induce unordered-pair mass 2 mu_i mu_j.
    # The residual category consists of self-pairs, whose gradient is zero.
    for i in range(n):
        for j in range(i+1,n):
            prob=2*mu[i]*mu[j]
            count=np.random.binomial(remaining,min(1.,max(0.,prob/mass))) if remaining else 0
            win=np.random.binomial(count,P[i,j]) if count else 0
            remaining-=count; mass=max(1e-16,mass-prob)
            W[i,j]=W[j,i]=count/(2.*B)
            T[i,j]=win/(2.*B); T[j,i]=(count-win)/(2.*B)
    return W,T

@njit
def fit(W,T,alg,initial):
    n=len(W); r=initial.copy(); r-=r.mean()
    L=np.diag(W.sum(1))-W; gauge=np.ones((n,n))/n
    if np.linalg.eigvalsh(L+gauge).min()<1e-12: return r,1
    if alg=='ipo':
        r=np.linalg.solve(L+gauge,(T-.5*W).sum(1)); return r-r.mean(),0
    # A finite empirical BT MLE exists exactly when the directed win graph
    # is strongly connected (all pairs here are unconstrained centered scores).
    reach=T>0
    for k in range(n):
        for i in range(n):
            for j in range(n):
                reach[i,j]=reach[i,j] or (reach[i,k] and reach[k,j])
    if not reach.all(): return r,2
    for it in range(40):
        S=1/(1+np.exp(-np.minimum(700.,np.maximum(-700.,r[:,None]-r[None,:]))))
        g=(W*S-T).sum(1)
        if np.max(np.abs(g))<1e-10:
            if r.max()-r.min()>30: return r,2
            return r-r.mean(),0
        V=W*S*(1-S); H=np.diag(V.sum(1))-V+gauge
        if np.linalg.eigvalsh(H).min()<1e-13: return r,2
        delta=np.linalg.solve(H,g)
        # Convex Newton with a bounded displacement prevents arithmetic overflow.
        scale=min(1.,2/max(2.,np.max(np.abs(delta))))
        r-=scale*delta; r-=r.mean()
        if r.max()-r.min()>30: return r,2
    return r,3

@njit
def simulate(P,tau,lam,alpha,B,alg,start,steps,seed,h,rstar,xstar):
    np.random.seed(seed)
    n=len(P); d=np.random.normal(0.,1.,n); d-=d.mean(); d/=np.linalg.norm(d)
    # NumPy legacy RNG and default_rng directions differ; caller's convention is
    # fixed here identically for sampled/population maps. Population ODE uses
    # default_rng; runner supplies zero start and explicit matching initial arrays.
    r=rstar+start*d; x=xstar+start*d
    first=int(.8*steps); stride=max(1,int(np.ceil((steps-first)/2000)))
    tail=np.zeros(((steps-first-1)//stride+1,n)); used=0
    for t in range(steps):
        p=sm(x); mu=(1-lam)/n+lam*p; W,T=counts(mu,P,B)
        if alg=='reward':
            S=1/(1+np.exp(-np.minimum(700.,np.maximum(-700.,r[:,None]-r[None,:]))))
            r-=h*alpha*(W*S-T).sum(1); r-=r.mean()
        else:
            r,status=fit(W,T,alg,r)
            if status: return tail[:used],status,t
        x=(1-h)*x+h*r/tau; x-=x.mean()
        if not np.isfinite(x).all() or np.max(np.abs(x))>1e6: return tail[:used],4,t
        if t>=first and (t-first)%stride==0:
            tail[used]=sm(x); used+=1
    return tail[:used],0,steps

@njit
def population_map(P,tau,lam,alg,start,steps,h,rstar,xstar):
    np.random.seed(0); n=len(P); d=np.random.normal(0.,1.,n); d-=d.mean(); d/=np.linalg.norm(d)
    x=xstar+start*d; r=rstar.copy(); first=int(.8*steps)
    stride=max(1,int(np.ceil((steps-first)/2000))); tail=np.zeros(((steps-first-1)//stride+1,n)); used=0
    for t in range(steps):
        mu=(1-lam)/n+lam*sm(x)
        if alg=='ipo': r=(P-.5)@mu; r-=r.mean()
        else:
            W=np.outer(mu,mu); T=W*P; r,status=fit(W,T,'dpo',r)
            if status: return tail[:used],status
        x=(1-h)*x+h*r/tau; x-=x.mean()
        if t>=first and (t-first)%stride==0:
            tail[used]=sm(x); used+=1
    return tail[:used],0
