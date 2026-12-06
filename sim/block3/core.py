"""Population two-timescale dynamics in an orthonormal centered basis."""
import numpy as np
from scipy.linalg import helmert
from scipy.optimize import root, least_squares
from scipy.special import expit, ndtr, softmax, logsumexp, xlogy

ALPHAS = np.logspace(-2, 4, 25)
LAMBDAS = [0., .25, .5, .75, 1.]

def basis(n):
    return helmert(n, full=False).T

def hodge(Y):
    s = Y.mean(axis=1)
    G = s[:,None]-s[None,:]
    return float(np.sum((Y-G)**2)/np.sum(Y**2))

def family(kind, kappa, strength, draw):
    n = 10
    rng = np.random.default_rng(0)
    if kind != 'F4':
        s = strength * rng.normal(size=n)
        s -= s.mean()
        D = s[:,None]-s[None,:]
        P = expit(D) if kind == 'BT' else ndtr(D)
        # Build complementary pairs from the upper triangle exactly.
        U = np.triu(P,1)
        P = U + np.tril(1-U.T,-1) + .5*np.eye(n)
        Y = np.log(P)-np.log1p(-P)
        return P,Y,s if kind == 'BT' else None
    for _ in range(draw+1):
        s = rng.normal(size=n)
        G = s[:,None]-s[None,:]
        Z = np.triu(rng.normal(size=(n,n)),1)
        Z -= Z.T
        z = Z.mean(axis=1)
        C = Z - (z[:,None]-z[None,:])
    G /= np.linalg.norm(G)
    C /= np.linalg.norm(C)
    Y = np.sqrt(n*(n-1))*strength*(np.sqrt(1-kappa)*G+np.sqrt(kappa)*C)
    return expit(Y),Y,Y.mean(axis=1) if kappa == 0 else None

def components(r, x, P, lam):
    n = len(r)
    p = softmax(x)
    mu = (1-lam)/n + lam*p
    S = expit(r[:,None]-r[None,:])
    E = S-P
    W = S*(1-S)
    w = mu[:,None]*W*mu[None,:]
    H = np.diag(w.sum(axis=1))-w
    Dp = np.diag(p)-np.outer(p,p)
    K = lam*(np.diag(E@mu)+mu[:,None]*E)@Dp
    return p,mu,E,H,K

def fixed_point(P, tau, lam, truth=None):
    n = len(P)
    V = basis(n)
    def equation(q,t,l,with_jac=False):
        r = V@q
        p = softmax(r/t)
        mu = (1-l)/n+l*p
        S = expit(r[:,None]-r[None,:])
        E = S-P
        f = V.T@(E@mu)
        if not with_jac:
            return f
        W = S*(1-S)
        D = np.diag(W@mu)-W*mu[None,:]
        D += l/t*E@(np.diag(p)-np.outer(p,p))
        return V.T@D@V
    if truth is not None:
        r = truth-truth.mean()
    else:
        q = np.zeros(n-1)
        # Continuation avoids underflow roots and follows the branch from off-policy.
        stages = [(1.,0.)]
        stages += [(1.,float(l)) for l in np.linspace(0,lam,5)[1:]]
        stages += [(float(t),lam) for t in np.geomspace(1.,tau,10)[1:]]
        for t,l in stages:
            fun = lambda z: equation(z,t,l)
            jac = lambda z: equation(z,t,l,True)
            sol = root(fun,q,jac=jac,tol=1e-11)
            if np.max(abs(fun(sol.x)))>2e-11:
                sol = least_squares(fun,q,jac=jac,xtol=1e-14,ftol=1e-14,gtol=1e-14,max_nfev=3000)
            if np.max(abs(fun(sol.x)))>1e-9:
                raise RuntimeError(f'fixed point failed tau={t} lambda={l}, residual={fun(sol.x)}')
            q = sol.x
        r = V@q
    p = softmax(r/tau)
    mu = (1-lam)/n+lam*p
    residual = float(np.max(abs((expit(r[:,None]-r[None,:])-P)@mu)))
    if residual > 1e-9:
        raise RuntimeError(f'unweighted stationarity failed: {residual}')
    return r, residual

def flow(z,P,tau,lam,alpha,V):
    d = V.shape[1]
    r,x = V@z[:d],V@z[d:]
    p = softmax(x)
    mu = (1-lam)/len(p)+lam*p
    E = expit(r[:,None]-r[None,:])-P
    return np.r_[-alpha*(V.T@(mu*(E@mu))), z[:d]/tau-z[d:]]

def jacobian(z,P,tau,lam,alpha,V):
    d = V.shape[1]
    _,_,_,H,K = components(V@z[:d],V@z[d:],P,lam)
    return np.block([[-alpha*(V.T@H@V),-alpha*(V.T@K@V)], [np.eye(d)/tau,-np.eye(d)]])

def gaps(p,P,tau):
    v = (P-.5)@p
    return float(v.max()),float(tau*(logsumexp(v/tau)-np.log(len(p))+np.sum(xlogy(p,p*len(p)))))
