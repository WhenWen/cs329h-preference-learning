"""T4-compatible neural losses and local output-space linearization."""
import numpy as np
from scipy.linalg import helmert
import torch
from torch import nn
from torch.nn import functional as F


def center(v):
    return v-v.mean()


def circular(n=9,c=.2):
    d=(np.arange(n)[None,:]-np.arange(n)[:,None])%n
    return .5+c*np.where(d==0,0,np.where(d<=(n-1)//2,1,-1))


def direction():
    d=center(np.random.default_rng(0).normal(size=9))
    return d/np.linalg.norm(d)


def features():
    return torch.tensor(np.random.default_rng(0).normal(size=(9,16)),dtype=torch.float64)


def alpha_grid():
    beta=np.abs(np.linalg.eigvals(circular()-.5)).max()
    omega=4*beta/(9*.05)
    uhi=(omega**2-2+omega*np.sqrt(omega**2-4))/2
    lo,hi=36/uhi,36*uhi
    return dict(below=float(lo/3),lower=float(lo*1.2),center=36.,
                upper=float(hi/1.2),above=float(hi*3))


class Network(nn.Module):
    def __init__(self,feat,target):
        super().__init__()
        self.hidden=nn.Linear(16,64,dtype=torch.float64)
        self.head=nn.Linear(64,1,bias=False,dtype=torch.float64)
        with torch.no_grad():
            h=torch.tanh(self.hidden(feat))
            # Centered target gives exactly the campaign's initial output.
            weights=torch.linalg.lstsq(h,torch.as_tensor(target,dtype=h.dtype),driver='gelsd').solution
            self.head.weight.copy_(weights[None,:])

    def forward(self,feat):
        return center(self.head(torch.tanh(self.hidden(feat))).squeeze(-1))


def losses(r,x,counts,wins,tau):
    """counts/wins are ordered-pair fractions, detached from sampling policy."""
    d=r[:,None]-r[None,:]
    reward=.5*(counts.detach()*F.softplus(d)-wins.detach()*d).sum()
    policy=.5*(center(x)-center(r.detach()/tau)).square().sum()
    return reward,policy


def kernel(net,feat):
    y=net(feat)
    params=tuple(net.parameters())
    rows=[]
    for yi in y:
        grads=torch.autograd.grad(yi,params,retain_graph=True)
        rows.append(torch.cat([g.reshape(-1) for g in grads]))
    J=torch.stack(rows).detach().numpy()
    return J@J.T


def linearization(Kr,Kx,alpha,tau,P):
    n=len(P); Q=helmert(n,full=False).T
    Pi=np.eye(n)-np.ones((n,n))/n
    H=Pi/(4*n); coupling=-(P-.5)/(n*n)
    return np.block([[-alpha*Q.T@Kr@H@Q,-alpha*Q.T@Kr@coupling@Q],
                     [Q.T@Kx@Q/tau,-Q.T@Kx@Q]])


def sampled_counts(p,P,batch,rng):
    """Exactly the law of B iid ordered pairs and Bernoulli preferences."""
    probs=np.outer(p,p).ravel()
    probs=probs/probs.sum()
    counts=rng.multinomial(batch,probs).reshape(P.shape)
    wins=rng.binomial(counts,P)
    return torch.tensor(counts/batch),torch.tensor(wins/batch)


def configure_step(Kr,Kx,alpha,tau,P,step_scale=1.):
    ev=np.linalg.eigvals(linearization(Kr,Kx,alpha,tau,P))
    dt=min(.02,.2/max(1.,np.abs(ev).max()))
    stable=ev[ev.real < -1e-10]
    if len(stable):
        dt=min(dt,float(.25*np.min(-2*stable.real/np.abs(stable)**2)))
    return float(dt*step_scale),ev
