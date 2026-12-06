"""Population contracts for block 7; no work at import time."""
import numpy as np
from scipy.special import expit, softmax, logsumexp, logit
from scipy.linalg import null_space, solve_discrete_lyapunov
from scipy.optimize import root
from scipy.integrate import solve_ivp

WEIGHTS=((1/3,1/3,1/3),(.4,.35,.25),(.5,.3,.2))

def family(name,n,c,weight):
    if name=='F1':
        d=(np.arange(n)[None,:]-np.arange(n)[:,None])%n
        return .5+c*((d>0)&(d<=(n-1)//2))-c*(d>(n-1)//2)
    u=np.linspace(-1,1,n)
    if name=='BT': return expit(c*(u[:,None]-u[None,:]))
    if name!='F3' or n!=3: raise ValueError('unknown family')
    # Match block 2's population matrices, including utility ordering.
    u=-u
    return sum(w*expit(np.roll(u,k)[:,None]-np.roll(u,k)[None,:]) for k,w in enumerate(WEIGHTS[weight]))

def gradient(P,r,mu):
    return mu*((expit(r[:,None]-r[None,:])-P)@mu)

def equilibrium(P,tau,lam,alg):
    n=len(P); Q=null_space(np.ones((1,n)))
    if alg=='ipo':
        def f(z):
            x=Q@z; mu=(1-lam)/n+lam*softmax(x)
            return Q.T@(x-(P-.5)@mu/tau)
    else:
        def f(z):
            r=Q@z; mu=(1-lam)/n+lam*softmax(r/tau)
            # T1 conditional score equations are equivalent in the interior.
            # Multiplying by mu lets extinct responses hide a large residual.
            return Q.T@((expit(r[:,None]-r[None,:])-P)@mu)
    sol=root(f,np.zeros(n-1),tol=1e-11)
    if max(abs(f(sol.x)))>1e-9: raise RuntimeError('fixed point residual')
    if alg=='ipo':
        x=Q@sol.x; r=tau*x
    else:
        r=Q@sol.x; x=r/tau
        mu=(1-lam)/n+lam*softmax(x)
        conditional=(expit(r[:,None]-r[None,:])-P)@mu
        if not np.isfinite(conditional).all() or max(abs(conditional))>1e-9:
            raise RuntimeError('conditional BT fixed point residual')
    return r,x

def linearization(P,tau,lam,alpha,alg,r,x):
    n=len(P); Q=null_space(np.ones((1,n))); p=softmax(x); mu=(1-lam)/n+lam*p
    S=expit(r[:,None]-r[None,:]); W=np.outer(mu,mu)*S*(1-S)
    H=np.diag(W.sum(1))-W; C=np.diag(p)-np.outer(p,p)
    G=np.diag((S-P)@mu)+mu[:,None]*(S-P)
    K=G@(lam*C); Hc=Q.T@H@Q; Kc=Q.T@K@Q; I=np.eye(n-1)
    if alg=='reward': J=np.block([[-alpha*Hc,-alpha*Kc],[I/tau,-I]])
    elif alg=='dpo': J=-np.linalg.solve(Hc,Kc)/tau-I
    else: J=Q.T@(P-.5)@(lam*C)@Q/tau-I
    return J,Q,Hc,Kc

def quantities(P,p,tau):
    n=len(p); A=P-.5
    gap=tau*logsumexp(A@p/tau)-tau*np.log(n)+tau*np.sum(p*np.log(np.maximum(p*n,1e-300)))
    Y=logit(P); u=Y.mean(1); residual=Y-u[:,None]+u[None,:]
    kappa=np.sum(residual**2)/max(np.sum(Y**2),1e-300)
    return float(max(A@p)),float(gap),float(kappa)

def step_matrix(J,H,K,tau,alpha,h,alg):
    if alg!='reward': return np.eye(len(J))+h*J
    I=np.eye(len(H)); R=I-h*alpha*H; X=-h*alpha*K
    return np.block([[R,X],[h*R/tau,(1-h)*I+h*X/tau]])

def noise_rms(P,tau,lam,alpha,B,alg,r,x,h,J,Q,H,K):
    """Exact one-pair gradient covariance, linearized through the update.

    The empirical optimum covariance for DPO/IPO is a delta-method
    approximation. It is reported as such; no finite-batch unbiasedness claim.
    """
    n=len(P); p=softmax(x); mu=(1-lam)/n+lam*p
    S=expit(r[:,None]-r[None,:]); Cov=np.zeros((n,n))
    for i in range(n):
        for j in range(i+1,n):
            v=np.eye(n)[i]-np.eye(n)[j]
            target=S[i,j] if alg!='ipo' else .5+r[i]-r[j]
            second=P[i,j]*(target-1)**2+(1-P[i,j])*target**2
            Cov+=.5*mu[i]*mu[j]*second*np.outer(v,v)
    mean=gradient(P,r,mu) if alg!='ipo' else mu*(r-mu@r-(P-.5)@mu)
    Cov-=np.outer(mean,mean); Cov=Q.T@Cov@Q/B
    if alg=='reward':
        D=np.vstack([-h*alpha*np.eye(n-1),-h*h*alpha*np.eye(n-1)/tau])
    else:
        HH=H if alg=='dpo' else Q.T@(np.diag(mu)-np.outer(mu,mu))@Q
        D=-h*np.linalg.inv(HH)/tau
    F=step_matrix(J,H,K,tau,alpha,h,alg)
    radius=max(abs(np.linalg.eigvals(F)))
    if radius>=1: return None,float(radius)
    V=solve_discrete_lyapunov(F,D@Cov@D.T)
    Vx=V[-(n-1):,-(n-1):]; C=np.diag(p)-np.outer(p,p)
    rms=np.sqrt(max(0,float(np.trace(C@Q@Vx@Q.T@C))))
    return float(rms),float(radius)

def population(P,tau,lam,alpha,alg,start,horizon,r,x,h):
    n=len(P); d=np.random.default_rng(0).normal(size=n); d-=d.mean(); d/=np.linalg.norm(d)
    if alg=='reward':
        def f(t,z):
            rr=z[:n]; xx=z[n:]; mu=(1-lam)/n+lam*softmax(xx)
            return np.r_[-alpha*gradient(P,rr,mu),rr/tau-xx]
        z0=np.r_[r+start*d,x+start*d]
        sol=solve_ivp(f,(0,horizon),z0,method='Radau',rtol=1e-10,atol=1e-12,
                      t_eval=np.linspace(.8*horizon,horizon,2001))
        if not sol.success: raise RuntimeError(sol.message)
        tail=softmax(sol.y[n:].T,axis=1)
    else:
        # Damped maps use exactly the same step as their sampled counterpart.
        from sim.block07.sample import population_map
        tail,status=population_map(P,tau,lam,alg,0.,int(np.ceil(horizon/h)),h,r+start*d,x+start*d)
        if status: raise RuntimeError('population map failed')
    return tail

def tail_stats(tail,pstar,noise=None):
    amplitude=float(np.sqrt(np.mean(np.sum((tail-tail.mean(0))**2,axis=1))))
    distance=float(np.mean(np.sum(abs(tail-pstar),axis=1)))
    rms=float(np.sqrt(np.mean(np.sum((tail-pstar)**2,axis=1))))
    threshold=1e-5 if noise is None else max(1e-5,3*noise)
    label='converged' if rms<threshold else ('limit cycle' if amplitude>1e-5 else 'unresolved')
    # "limit cycle" is the prereg numerical tail label, not a proof of periodicity.
    return dict(oscillation_amplitude=amplitude,l1_distance=distance,rms_distance=rms,label=label,threshold=threshold)
