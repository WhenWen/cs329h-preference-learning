"""Population fixed-point equations. No dynamics claims are inferred from root finding."""
from functools import lru_cache
import numpy as np
from scipy.linalg import helmert
from scipy.optimize import root, least_squares
from scipy.special import expit, logsumexp, softmax, xlogy


@lru_cache(None)
def basis(n):
    return helmert(n, full=False).T


def equation(z, P, tau, alg, lam=1., nu=None, rho=None):
    n = len(P); Q = basis(n)
    nu = np.ones(n)/n if nu is None else nu
    rho = np.ones(n)/n if rho is None else rho
    x = Q@z; p = softmax(x); mu = (1-lam)*nu+lam*p
    Jp = np.diag(p)-np.outer(p,p)
    if alg == 'ipo':
        return tau*(z-Q.T@np.log(rho))-Q.T@(P-.5)@mu, tau*np.eye(n-1)-lam*Q.T@(P-.5)@Jp@Q
    r = tau*(x-np.log(rho)); S = expit(r[:,None]-r[None,:]); W = S*(1-S)*mu[None,:]
    H = np.diag(W.sum(axis=1))-W
    return Q.T@(S-P)@mu, Q.T@(tau*H+lam*(S-P)@Jp)@Q


def solve(P, tau, alg, lam=1., nu=None, rho=None, start=None):
    n=len(P); Q=basis(n)
    if start is None: start=np.zeros(n-1)
    def f(z): return equation(z,P,tau,alg,lam,nu,rho)
    out=root(f,start,jac=True,method='hybr',options={'xtol':1e-10,'maxfev':1000})
    z=out.x; residual=float(np.max(abs(f(z)[0])))
    if not np.isfinite(residual) or residual>2e-11:
        out=least_squares(lambda z:f(z)[0], start, # A failed hybrid step can saturate the sigmoid; retry the original start.
                          jac=lambda z:f(z)[1],xtol=1e-13,ftol=1e-13,gtol=1e-13,max_nfev=2000)
        z=out.x; residual=float(np.max(abs(f(z)[0])))
    # Check the unprojected DPO stationarity: no tiny-probability gradient masking.
    if alg=='dpo':
        p=softmax(Q@z); nu=np.ones(n)/n if nu is None else nu; rho=np.ones(n)/n if rho is None else rho
        r=tau*(Q@z-np.log(rho)); mu=(1-lam)*nu+lam*p
        residual=max(residual,float(np.max(abs((expit(r[:,None]-r[None,:])-P)@mu))))
    return z,residual,bool(np.isfinite(residual) and residual<1e-9)


def bt_fit(P,mu):
    n=len(P); Q=basis(n)
    def f(z):
        r=Q@z; S=expit(r[:,None]-r[None,:]); W=S*(1-S)*mu[None,:]
        return Q.T@(S-P)@mu, Q.T@(np.diag(W.sum(axis=1))-W)@Q
    out=root(f,np.zeros(n-1),jac=True,options={'xtol':1e-11})
    if np.max(abs(f(out.x)[0]))>1e-11:
        out=least_squares(lambda z:f(z)[0],out.x,jac=lambda z:f(z)[1],gtol=1e-14,ftol=1e-14,xtol=1e-14)
    r=Q@out.x; residual=float(np.max(abs((expit(r[:,None]-r[None,:])-P)@mu)))
    if residual>1e-9: raise RuntimeError(f'BT residual {residual}')
    return r,residual


def gap(P,p,tau,rho=None):
    """E_tau = tau KL(p || BR(p)); stable even when the gap is 1e-15."""
    rho=np.ones(len(p))/len(p) if rho is None else rho
    lp=np.log(p,where=p>0,out=np.full_like(p,-np.inf))
    v=np.log(rho)+(P-.5)@p/tau; lb=v-logsumexp(v)
    mask=p>0; d=lp[mask]-lb[mask]
    if np.max(abs(d))<50 and np.all(mask):
        return float(tau*np.sum(p*(d+np.expm1(-d))))
    return float(tau*(np.sum(xlogy(p,p)-p*lb)))


def cyclic_share(P):
    Y=np.log(P)-np.log1p(-P); u=Y.mean(axis=1); C=Y-(u[:,None]-u[None,:])
    return float(np.sum(C*C)/np.sum(Y*Y)) if np.sum(Y*Y)>0 else 0.


def diagnostics(P,p,tau,alg,lam=1.,nu=None,rho=None):
    n=len(P); Q=basis(n); A=P-.5; Jp=np.diag(p)-np.outer(p,p)
    nu=np.ones(n)/n if nu is None else nu; rho=np.ones(n)/n if rho is None else rho
    mu=(1-lam)*nu+lam*p
    if alg=='ipo':
        D=lam*Q.T@A@Jp@Q/tau-np.eye(n-1)
    else:
        # Implicit derivative of normalized BT stationarity, at the solved reward.
        lp=np.log(np.maximum(p,1e-300)); r=tau*(lp-np.log(rho)); S=expit(r[:,None]-r[None,:])
        W=S*(1-S)*mu[None,:]; H=Q.T@(np.diag(W.sum(axis=1))-W)@Q
        D=-lam*np.linalg.lstsq(H,Q.T@(S-P)@Jp@Q,rcond=1e-14)[0]/tau-np.eye(n-1)
    return {'exploitability_E0':float(max(A@p)), 'regularized_gap_Etau':gap(P,p,tau,rho),
            'max_real_eigenvalue':float(max(np.linalg.eigvals(D).real)),
            'cyclic_share_kappa':cyclic_share(P)}
