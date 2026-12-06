"""Small population solvers, executed only on compute hosts.

Fixed-point equations and analytic Jacobians follow the validated n16b driver
at 086491b. Use an orthonormal centered basis, not an arbitrarily omitted
moment equation, so a low-probability coordinate cannot hide a residual.
"""
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import least_squares, root
from scipy.special import expit, softmax

def bt_target(P,mu):
    n=len(mu);U=null_space(np.ones((1,n)))
    def f(y,jac=False):
        r=U@y;S=expit(r[:,None]-r[None,:]);W=S*(1-S)
        if jac:return U.T@(np.diag(W@mu)-W*mu[None,:])@U
        return U.T@((S-P)@mu)
    sol=root(f,np.zeros(n-1),jac=lambda y:f(y,True),tol=1e-11)
    y=sol.x
    if not np.isfinite(y).all() or np.max(abs(f(y)))>1e-10:
        sol=least_squares(f,np.zeros(n-1),jac=lambda y:f(y,True),xtol=1e-14,ftol=1e-14,gtol=1e-14,max_nfev=1000);y=sol.x
    r=U@y;residual=np.max(abs((expit(r[:,None]-r[None,:])-P)@mu))
    if residual>1e-8:raise RuntimeError(f'BT target residual {residual}')
    return r,float(residual)

def target(P,tau,alg,mu):
    r=(P-.5)@mu if alg=='ipo' else bt_target(P,mu)[0]
    return (r-r.mean())/tau

def fixed(P,tau,alg):
    n=len(P);U=null_space(np.ones((1,n)));A=P-.5;x=np.zeros(n)
    for t in np.geomspace(1.,tau,25):
        def f(y,jac=False):
            xx=U@y;p=softmax(xx);C=np.diag(p)-np.outer(p,p)
            if alg=='ipo':
                v=xx-A@p/t;J=np.eye(n)-A@C/t
            else:
                S=expit(t*(xx[:,None]-xx[None,:]));R=S-P;W=S*(1-S)
                v=R@p;L=np.diag(W@p)-W*p[None,:];J=t*L+R@C
            return U.T@J@U if jac else U.T@v
        sol=root(f,U.T@x,jac=lambda y:f(y,True),tol=1e-11);y=sol.x
        if not np.isfinite(y).all() or np.max(abs(f(y)))>1e-10:
            opt=least_squares(f,U.T@x,jac=lambda y:f(y,True),xtol=1e-14,ftol=1e-14,gtol=1e-14,max_nfev=1000);y=opt.x
        for _ in range(8):
            if np.max(abs(f(y)))<1e-14:break
            delta=np.linalg.lstsq(f(y,True),f(y),rcond=None)[0]
            if np.max(abs(f(y-delta)))<np.max(abs(f(y))):y-=delta
            else:break
        x=U@y;p=softmax(x)
        residual=np.max(abs(x-(A@p/t-np.mean(A@p/t)))) if alg=='ipo' else np.max(abs((expit(t*(x[:,None]-x[None,:]))-P)@p))
        if residual>1e-9 or not np.isfinite(x).all():raise RuntimeError(f'{alg} fixed point residual {residual}')
    return x,float(residual)

def map_jac(P,tau,alg,x,b=.5):
    n=len(P);U=null_space(np.ones((1,n)));p=softmax(x);C=np.diag(p)-np.outer(p,p)
    if alg=='ipo':J=(1-b)*np.eye(n)+b*(P-.5)@C/tau
    else:
        S=expit(tau*(x[:,None]-x[None,:]));W=S*(1-S);L=np.diag(W@p)-W*p[None,:]
        # Implicit derivative of the population BT optimum at its fixed point.
        J=(1-b)*np.eye(n)-b*np.linalg.solve(L+np.ones((n,n))/n,(S-P)@C)/tau
    return U.T@J@U
