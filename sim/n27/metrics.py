"""Prompt-level graph and fixed-point measurements. No inference dependencies."""
from itertools import combinations
import numpy as np
from scipy.special import expit, softmax, logsumexp, xlogy
from scipy.optimize import least_squares
from sim.n27.exact_lottery import lottery, certificate_kind
TAUS=(.3,.1,.05)

def graph(L,margin=0.):
    L=np.asarray(L,float); n=len(L); edges=L>margin; np.fill_diagonal(edges,False)
    reach=edges.copy()
    for k in range(n):reach |= reach[:,k,None]&reach[None,k,:]
    strict=[i for i in range(n) if all(edges[i,j] for j in range(n) if i!=j)]
    weak=[i for i in range(n) if all(L[i,j]>=-margin for j in range(n) if i!=j)]
    triads=0
    for i,j,k in combinations(range(n),3):
        triads+=int((edges[i,j] and edges[j,k] and edges[k,i]) or (edges[j,i] and edges[k,j] and edges[i,k]))
    return dict(cycle=bool(np.trace(reach)),strict_winner=strict[0] if strict else None,
                winner_status='strict' if strict else 'weak_only' if weak else 'none',
                weak_winners=weak,circular_triads=triads)

def credit(score,correct):
    score=np.asarray(score); winners=np.flatnonzero(score>=score.max()-1e-8)
    return float(correct in winners)/len(winners)

def gap(A,p,tau):
    return float(tau*(logsumexp(A@p/tau)-np.log(len(p)))+tau*np.sum(xlogy(p,len(p)*p)))

def fit_bt(P,mu):
    n=len(P)
    def fun(y):
        r=np.r_[y,0.]; S=expit(r[:,None]-r[None,:]); return ((S-P)@mu)[:-1]
    sol=least_squares(fun,np.zeros(n-1),xtol=1e-13,ftol=1e-13,gtol=1e-13,max_nfev=1000)
    r=np.r_[sol.x,0.]; r-=r.mean(); residual=float(np.max(abs((expit(r[:,None]-r[None,:])-P)@mu)))
    if residual>1e-8:raise ValueError(f'BT residual {residual}')
    return r

def fixed(P,tau,kind,start=None):
    n=len(P); A=P-.5
    def fun(y):
        x=np.r_[y,0.]; p=softmax(x)
        if kind=='ipo':
            # Difference equations avoid small-probability weighted residuals.
            f=tau*x-A@p; return f[:-1]-f[-1]
        f=(expit(tau*(x[:,None]-x[None,:]))-P)@p
        return f[:-1]-f[-1]
    y0=np.zeros(n-1) if start is None else start
    sol=least_squares(fun,y0,xtol=1e-12,gtol=1e-12,ftol=1e-12,max_nfev=1200)
    x=np.r_[sol.x,0.]; p=softmax(x)
    if kind=='ipo': residual=np.max(abs(p-softmax(A@p/tau)))
    else: residual=np.max(abs((expit(tau*(x[:,None]-x[None,:]))-P)@p))
    return p,sol.x,float(residual)

def eigenvalue(P,p,tau,alpha=16.):
    n=len(P); x=np.log(p); S=expit(tau*(x[:,None]-x[None,:])); C=np.diag(p)-np.outer(p,p)
    W=np.outer(p,p)*S*(1-S); H=np.diag(W.sum(axis=1))-W
    K=np.diag(p)@(S-P)@C
    Q=np.linalg.qr(np.vstack([np.eye(n-1),-np.ones(n-1)]))[0]
    J=np.block([[-alpha*Q.T@H@Q,-alpha*Q.T@K@Q],[np.eye(n-1)/tau,-np.eye(n-1)]])
    return float(np.linalg.eigvals(J).real.max())

def analyze(L,correct):
    L=np.asarray(L,float); n=len(L)
    assert L.shape==(4,4) and np.isfinite(L).all() and np.max(abs(L+L.T))<1e-12
    # Antisymmetrize after expit to eliminate floating nonreciprocity.
    A=(expit(L)-expit(-L))/2; P=A+.5
    g=graph(L); scores=L.mean(axis=1); curl=L-(scores[:,None]-scores[None,:])
    kappa=float(np.sum(curl**2)/np.sum(L**2)) if np.sum(L**2)>0 else 0.
    ml,support=lottery(A); bt=fit_bt(P,np.ones(n)/n); borda=P.mean(axis=1)
    row=dict(g,cyclic_share_kappa=kappa,bt_top1=credit(bt,correct),borda_top1=credit(borda,correct),
        ml_top1=credit(ml,correct),correct_in_ml_support=int(correct in support),ml_policy=ml.tolist(),
        ml_support=support,ml_certificate=certificate_kind(A),bt_rewards=bt.tolist(),
        chosen_pair_accuracy=float(np.mean([L[correct,j]>0 for j in range(n) if j!=correct])),
        cycle_margin_002=graph(A,.02)['cycle'],cycle_margin_005=graph(A,.05)['cycle'],
        exploitability_E0_ml=float(np.max(A@ml)),temperatures=[])
    ipo_start=dpo_start=None
    # Continuation follows a specified solution branch, without asserting uniqueness.
    for tau in (2.,1.,.6,.3,.2,.1,.075,.05):
        ip,ipo_start,ir=fixed(P,tau,'ipo',ipo_start)
        dp,dpo_start,dr=fixed(P,tau,'dpo',dpo_start)
        if tau not in TAUS:continue
        ok_i=ir<1e-8; ok_d=dr<1e-8 and float(dp.min())>1e-250
        row['temperatures'].append(dict(tau=tau,ipo_residual=ir,dpo_residual=dr,
            ipo_resolved=ok_i,dpo_resolved=ok_d,dpo_boundary_underflow=bool(dp.min()<=1e-250),ipo_policy=ip.tolist(),dpo_policy=dp.tolist(),
            ipo_top1=credit(ip,correct) if ok_i else None,dpo_top1=credit(dp,correct) if ok_d else None,
            exploitability_E0_ipo=float(np.max(A@ip)),exploitability_E0_dpo=float(np.max(A@dp)),
            regularized_gap_Etau_ipo=gap(A,ip,tau),regularized_gap_Etau_dpo=gap(A,dp,tau),
            max_real_eigenvalue=eigenvalue(P,dp,tau) if ok_d else None))
    return row

def logits(record,order='logit_average'):
    L=np.zeros((4,4))
    for pair in record['pairs']:
        f=pair['first']['logit']; r=-pair['reverse']['logit']
        v=(f+r)/2 if order=='logit_average' else f if order=='first' else r
        i,j=pair['i'],pair['j']; L[i,j]=v; L[j,i]=-v
    return L
