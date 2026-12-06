"""Population two-timescale flow, with exact cubic Taylor terms at uniform.

Coordinates are orthonormal centered reward and policy-logit coordinates.
Normal form: F(z)=J z + B(z,z)/2 + C(z,z,z)/6 + O(|z|^4).
Reference: Kuznetsov, Elements of Applied Bifurcation Theory, 2nd ed., (5.62).
"""
import numpy as np
from scipy.linalg import helmert, block_diag
from scipy.special import expit, softmax


def normal_form(J, f2, f3):
    """First Lyapunov coefficient with unit right eigenvector and <p,q>=1."""
    ev, vec=np.linalg.eig(J)
    candidates=np.flatnonzero(ev.imag>1e-9)
    k=candidates[np.argmin(np.abs(ev[candidates].real))]
    lam=ev[k]; omega=float(lam.imag); q=vec[:,k]; q/=np.linalg.norm(q)
    lev, lvec=np.linalg.eig(J.T)
    p=lvec[:,np.argmin(np.abs(lev+1j*omega))]
    p=p/np.conj(np.vdot(p,q))
    def B(v,w):
        return f2(v+w)-f2(v)-f2(w)
    def C(v,w,u):
        return f3(v+w+u)-f3(v+w)-f3(v+u)-f3(w+u)+f3(v)+f3(w)+f3(u)
    term=C(q,q,q.conj())-2*B(q,np.linalg.solve(J,B(q,q.conj())))
    term+=B(q.conj(),np.linalg.solve(2j*omega*np.eye(len(J))-J,B(q,q)))
    l1=float(np.vdot(p,term).real/(2*omega))
    others=np.delete(ev,[k,int(np.argmin(np.abs(ev-lam.conjugate())))])
    isolated=bool(len(others)==0 or np.max(others.real)<-1e-7)
    return dict(l1=l1,frequency=omega,real_part=float(lam.real),pair_isolated=isolated,
                eigen_residual=float(max(np.linalg.norm(J@q-1j*omega*q),np.linalg.norm(J.T@p+1j*omega*p))),
                normalization_error=float(abs(np.vdot(p,q)-1)),
                type=('supercritical' if l1<0 else 'subcritical') if isolated and abs(l1)>1e-9 else 'degenerate_or_unqualified')


class Model:
    def __init__(self,n,c,tau=.05):
        self.n,self.c,self.tau=n,c,tau
        idx=(np.arange(n)[None,:]-np.arange(n)[:,None])%n
        self.A=np.where(idx==0,0.,np.where(idx<=(n-1)//2,c,-c))
        self.P=.5+self.A
        self.Q=helmert(n).T
        self.U=block_diag(self.Q,self.Q)
        self.d=2*(n-1)
        self.beta=float(np.max(np.abs(np.linalg.eigvals(self.A).imag)))

    def edges(self):
        om=4*self.beta/(self.n*self.tau)
        if om<=2:
            raise ValueError('No T4(c) instability window')
        # Stable expression avoids cancellation in the lower root.
        hi=(om*om-2+om*np.sqrt(om*om-4))/2
        return 4*self.n/hi,4*self.n*hi

    def flow(self,z,alpha):
        n=self.n
        r=self.Q@z[:n-1]; x=self.Q@z[n-1:]
        p=softmax(x)
        g=p*((expit(r[:,None]-r[None,:])-self.P)@p)
        return np.concatenate((-alpha*(self.Q.T@g),z[:n-1]/self.tau-z[n-1:]))

    def jac_zero(self,alpha):
        n=self.n; I=np.eye(n-1)
        return np.block([[-alpha/(4*n)*I,alpha/(n*n)*(self.Q.T@self.A@self.Q)],
                         [I/self.tau,-I]])

    def jac(self,z,alpha):
        n=self.n; r=self.Q@z[:n-1]; p=softmax(self.Q@z[n-1:])
        S=expit(r[:,None]-r[None,:]); D=S-self.P
        W=np.outer(p,p)*S*(1-S); np.fill_diagonal(W,0.)
        H=np.diag(W.sum(1))-W
        Dx=np.diag(p)-np.outer(p,p)
        K=(np.diag(D@p)+np.diag(p)@D)@Dx
        I=np.eye(n-1)
        return np.block([[-alpha*(self.Q.T@H@self.Q),-alpha*(self.Q.T@K@self.Q)],
                         [I/self.tau,-I]])

    def taylor(self,z,alpha):
        n=self.n; r=self.Q@z[:n-1]; x=self.Q@z[n-1:]
        p0=np.ones(n)/n; p1=x/n
        p2=(x*x-np.mean(x*x))/(2*n)
        p3=(x**3-3*x*np.mean(x*x)-np.mean(x**3))/(6*n)
        D=r[:,None]-r[None,:]; S1=D/4; S3=-(D**3)/48
        t1=-self.A@p1+S1@p0
        t2=-self.A@p2+S1@p1
        g2=p1*t1+p0*t2
        g3=p2*t1+p1*t2+p0*(-self.A@p3+S1@p2+S3@p0)
        zero=np.zeros(n-1,dtype=z.dtype)
        return (np.concatenate((-alpha*(self.Q.T@g2),zero)),
                np.concatenate((-alpha*(self.Q.T@g3),zero)))

    def hopf(self,alpha):
        h=normal_form(self.jac_zero(alpha),lambda z:self.taylor(z,alpha)[0],lambda z:self.taylor(z,alpha)[1])
        eps=1e-5
        right=np.max(np.linalg.eigvals(self.jac_zero(alpha*np.exp(eps))).real)
        left=np.max(np.linalg.eigvals(self.jac_zero(alpha*np.exp(-eps))).real)
        h['crossing_slope_log_alpha']=float((right-left)/(2*eps))
        return h
