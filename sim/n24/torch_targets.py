"""Residual-qualified batched population targets; no autograd through sampling."""
import torch

@torch.no_grad()
def targets(P,mu,tau,algorithm,initial=None):
    if algorithm=='ipo':
        r=torch.bmm(P-.5,mu.unsqueeze(-1)).squeeze(-1)
        return (r-r.mean(-1,keepdim=True))/tau[:,None],r,0.
    r=torch.zeros_like(mu) if initial is None else initial.clone()
    n=mu.shape[-1];gauge=torch.ones((n,n),device=mu.device,dtype=mu.dtype)/n
    for it in range(80):
        S=torch.sigmoid(r[:,:,None]-r[:,None,:]);f=torch.bmm(S-P,mu.unsqueeze(-1)).squeeze(-1)
        error=f.abs().amax(-1)
        if error.max().item()<1e-10:break
        W=S*(1-S);J=torch.diag_embed(torch.bmm(W,mu.unsqueeze(-1)).squeeze(-1))-W*mu[:,None,:]
        delta=torch.linalg.solve(J+gauge,f.unsqueeze(-1)).squeeze(-1)
        delta/=torch.clamp(delta.abs().amax(-1,keepdim=True)/4,min=1)
        accepted=error<1e-10;candidate=r.clone();scale=torch.ones_like(error)
        for _ in range(16):
            z=r-scale[:,None]*delta;z-=z.mean(-1,keepdim=True)
            fs=torch.bmm(torch.sigmoid(z[:,:,None]-z[:,None,:])-P,mu.unsqueeze(-1)).squeeze(-1).abs().amax(-1)
            good=(fs<error)&~accepted
            candidate[good]=z[good];accepted|=good
            if accepted.all():break
            scale*=.5
        r=candidate
    f=torch.bmm(torch.sigmoid(r[:,:,None]-r[:,None,:])-P,mu.unsqueeze(-1)).squeeze(-1)
    err=f.abs().max().item()
    if not torch.isfinite(r).all() or err>1e-8:raise RuntimeError(f'Population BT target did not qualify: {err}')
    return r/tau[:,None],r,err

@torch.no_grad()
def check():
    from scipy.special import expit
    import numpy as np
    from sim.n24.numerics import bt_target
    device='cuda' if torch.cuda.is_available() else 'cpu'
    P=np.array([[[.5,.8,.2],[.2,.5,.7],[.8,.3,.5]],expit(np.array([-.4,.1,.3])[:,None]-np.array([-.4,.1,.3])[None,:])])
    mu=np.array([[.2,.3,.5],[.01,.89,.1]])
    z,r,e=targets(torch.tensor(P,device=device),torch.tensor(mu,device=device),torch.tensor([.1,.2],device=device,dtype=torch.float64),'dpo')
    for i in range(2):assert np.max(abs(r[i].cpu().numpy()-bt_target(P[i],mu[i])[0]))<1e-7
    return {'batched_bt_control_pass':1.0,'batched_bt_residual':e}
