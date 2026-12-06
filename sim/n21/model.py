"""Deterministic full-count Davidson likelihood, scalar plus canonical skew embeddings."""
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize
from scipy.linalg import schur

FAMILIES={'rank2':[2], 'gpm':[2,4,8], 'blade_chest_inner':[4,8]}
REGS=[1e-5,1e-3,1e-1,1.]

def scores(x,n,d,i,j):
    s=x[i]-x[j]
    if d:
        z=x[n:n+n*d].reshape(n,d)
        s=s+(z[i,::2]*z[j,1::2]-z[i,1::2]*z[j,::2]).sum(1)
    return s

def logprob(x,n,d,i,j):
    s=scores(x,n,d,i,j)
    logits=np.column_stack([s/2,-s/2,np.full(len(s),x[-1])])
    return logits-logsumexp(logits,axis=1,keepdims=True)

def probabilities(x,n,d,i,j): return np.exp(logprob(x,n,d,i,j))

def objective(x,n,d,i,j,c,reg):
    total=c.sum(); lp=logprob(x,n,d,i,j); p=np.exp(lp)
    delta=(c.sum(1)[:,None]*p-c)/total
    ds=(delta[:,0]-delta[:,1])/2
    g=np.zeros_like(x)
    g[:n]=np.bincount(i,ds,minlength=n)-np.bincount(j,ds,minlength=n)
    if d:
        z=x[n:n+n*d].reshape(n,d); gz=g[n:n+n*d].reshape(n,d)
        for k in range(0,d,2):
            gz[:,k]=np.bincount(i,ds*z[j,k+1],minlength=n)-np.bincount(j,ds*z[i,k+1],minlength=n)
            gz[:,k+1]=-np.bincount(i,ds*z[j,k],minlength=n)+np.bincount(j,ds*z[i,k],minlength=n)
    g[-1]=delta[:,2].sum()
    g[:-1]+=reg*x[:-1]
    return -(c*lp).sum()/total+.5*reg*np.dot(x[:-1],x[:-1]),g

def fit(n,d,i,j,c,reg):
    if c.sum()<=0: raise ValueError('No training votes')
    x=np.zeros(n+n*d+1)
    x[-1]=np.clip(np.log(max(2*c[:,2].sum(),1e-12)/max(c[:,:2].sum(),1e-12)),-30,20)
    if d:
        base=fit(n,0,i,j,c,reg); x[:n]=base['x'][:n]; x[-1]=base['x'][-1]
        A=np.zeros((n,n)); residual=np.log((c[:,0]+.5)/(c[:,1]+.5))-(x[i]-x[j])
        A[i,j]=residual; A[j,i]=-residual
        T,Q=schur(A,output='real'); blocks=[]; k=0
        while k<n-1:
            if abs(T[k,k+1])>1e-10:
                blocks.append((abs(T[k,k+1]),k,T[k,k+1])); k+=2
            else:k+=1
        z=np.random.default_rng(0).normal(0,.001,(n,d))
        for l,(mag,k,sgn) in enumerate(sorted(blocks,reverse=True)[:d//2]):
            z[:,2*l]=Q[:,k]*np.sqrt(mag)
            z[:,2*l+1]=Q[:,k+1]*np.sqrt(mag)*np.sign(sgn)
        x[n:n+n*d]=z.ravel()
    args=(n,d,i,j,c,reg)
    bounds=[(None,None)]*(len(x)-1)+[(-30,20)]
    opt=minimize(objective,x,args=args,jac=True,method='L-BFGS-B',bounds=bounds,
                 options=dict(maxiter=2500,gtol=1e-9,ftol=1e-14,maxls=40,maxcor=20))
    x=opt.x; val,g=objective(x,*args)
    if x[-1]<=-30+1e-7 and g[-1]>0:g[-1]=0
    if x[-1]>=20-1e-7 and g[-1]<0:g[-1]=0
    grad=float(np.max(abs(g)))
    return dict(x=x,d=d,reg=reg,success=bool(np.isfinite(val) and grad<2e-5),
                optimizer_success=bool(opt.success),gradient=grad,objective=float(val),
                iterations=int(opt.nit),message=str(opt.message))
