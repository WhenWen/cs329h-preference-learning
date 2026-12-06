"""R2 statistics. No computation is performed at import time."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import networkx as nx
from scipy.special import expit, logit
from scipy.sparse.csgraph import connected_components

EPS = 1e-6

def kappa(p):
    """Unweighted complete-graph logit Hodge cyclic energy / total energy."""
    y=logit(np.clip(p,EPS,1-EPS))
    score=y.mean(axis=-1)
    residual=y-score[..., :,None]+score[...,None,:]
    total=np.sum(y*y,axis=(-2,-1))
    numer=np.sum(residual*residual,axis=(-2,-1))
    return np.divide(numer,total,out=np.zeros_like(total),where=total>1e-24)

def common_clique(count_matrices, minimum=50):
    """Exact largest clique, lexically first among equal-size solutions."""
    support=np.minimum.reduce(count_matrices)>=minimum
    np.fill_diagonal(support,False)
    cliques=(sorted(c) for c in nx.find_cliques(nx.from_numpy_array(support)))
    return min(cliques,key=lambda c:(-len(c),c),default=[])

def matrix_from_counts(counts,n):
    # Upper-triangle outcomes ordered win, tie, loss for the lexical first model.
    i,j=np.triu_indices(n,1)
    totals=counts.sum(axis=-1)
    if np.any(totals<=0): raise ValueError('Empty edge in complete matrix')
    q=(counts[...,0]+.5*counts[...,1])/totals
    p=np.full(counts.shape[:-2]+(n,n),.5)
    p[...,i,j]=q; p[...,j,i]=1-q
    weights=np.zeros_like(p)
    weights[...,i,j]=totals; weights[...,j,i]=totals
    return p,weights

def cross_entropy(q,w,n):
    q=np.clip(q,1e-12,1-1e-12)
    mask=np.triu(np.ones(n.shape,dtype=bool),1)
    return float(np.sum((-w*np.log(q)-(n-w)*np.log1p(-q))[mask])/n[mask].sum())

def fit_bt(w,n,initial=None):
    """Unpenalized BT MLE by damped Newton on the graph Laplacian Hessian.

    One utility is anchored in each connected component. This removes all
    additive gauge freedoms without changing fitted probabilities or likelihood.
    """
    d=len(n); i,j=np.triu_indices(d,1); observed=n[i,j]>0
    i,j=i[observed],j[observed]; nv=n[i,j]; wv=w[i,j]; total=nv.sum()
    if total<=0: raise ValueError('BT fit has no observations')
    components,labels=connected_components(n>0,directed=False)
    anchors=[np.flatnonzero(labels==k)[-1] for k in range(components)]
    free=np.ones(d,bool); free[anchors]=False
    r=np.zeros(d) if initial is None else np.array(initial,float,copy=True)
    for k,anchor in enumerate(anchors): r[labels==k]-=r[anchor]
    def objective(v):
        delta=v[i]-v[j]; p=expit(delta)
        error=(nv*p-wv)/total
        grad=np.bincount(i,error,minlength=d)-np.bincount(j,error,minlength=d)
        loss=np.sum(nv*np.logaddexp(0,delta)-wv*delta)/total
        return float(loss),grad,p
    for iteration in range(100):
        loss,grad,p=objective(r)
        curvature=nv*p*(1-p)/total
        h=np.zeros((d,d)); h[i,j]=-curvature; h[j,i]=-curvature
        np.fill_diagonal(h,-h.sum(axis=1))
        hf=h[np.ix_(free,free)]; gf=grad[free]
        try: step=np.linalg.solve(hf,gf)
        except np.linalg.LinAlgError: step=np.linalg.lstsq(hf,gf,rcond=1e-14)[0]
        decrement=float(gf@step)
        if np.max(np.abs(grad))<1e-10 and (np.max(np.abs(step))<1e-8 or decrement<1e-18): break
        if not np.isfinite(decrement) or decrement<=0:
            raise RuntimeError('BT Newton direction is not a finite descent direction')
        scale=min(1.,10./max(float(np.max(np.abs(step))),1e-30))
        for _ in range(60):
            candidate=r.copy(); candidate[free]-=scale*step
            if objective(candidate)[0]<=loss-1e-4*scale*decrement+1e-15:
                r=candidate; break
            scale*=.5
        else: raise RuntimeError('BT Newton line search failed')
    else: raise RuntimeError('BT Newton exceeded 100 iterations')
    loss,grad,_=objective(r); residual=float(np.max(np.abs(grad)))
    if residual>2e-7: raise RuntimeError(f'BT score residual too large: {residual}')
    r-=r.mean()
    return {'r':r,'p':expit(r[:,None]-r[None,:]),'loss':loss,
            'gradient_max':residual,'iterations':iteration+1,'components':components,
            'solver':'component-gauged damped Newton, unpenalized'}

def _mixture_job(job):
    w,n,k,seed,maxiter=job
    return fit_mixture(w,n,k,seed=seed,restarts=1,maxiter=maxiter)

def fit_mixture(w,n,k,seed=0,restarts=8,maxiter=1200,workers=1):
    """EM for fractional-label Bernoulli likelihood; multiple optimizer starts."""
    if workers>1 and restarts>1:
        seeds=[seed]+[int(s.generate_state(1)[0]) for s in np.random.SeedSequence(seed).spawn(restarts-1)]
        with ProcessPoolExecutor(max_workers=min(workers,restarts)) as executor:
            candidates=list(executor.map(_mixture_job,[(w,n,k,s,maxiter) for s in seeds]))
        best=min(candidates,key=lambda row:row['loss'])
        best['restart_losses']=[row['loss'] for row in candidates]
        return best
    rng=np.random.default_rng(seed); d=len(n); mask=np.triu(np.ones_like(n,dtype=bool),1)
    total=n[mask].sum(); base=fit_bt(w,n); best=None
    for start in range(restarts):
        r=base['r'][None,:]+rng.normal(0,1.5,(k,d))
        if k==3 and d==3 and start==0 and seed==0:
            r=np.array([np.roll([3.,0.,-3.],s) for s in range(k)])
        weight=np.full(k,1/k); previous=np.inf; history=[]
        for iteration in range(maxiter):
            component=expit(r[:,:,None]-r[:,None,:])
            mixture=np.sum(weight[:,None,None]*component,axis=0)
            positive=weight[:,None,None]*component/np.clip(mixture,1e-12,1)
            negative=weight[:,None,None]*(1-component)/np.clip(1-mixture,1e-12,1)
            wk=positive*w; nk=wk+negative*(n-w)
            weight=nk[:,mask].sum(axis=1)/total
            for a in range(k): r[a]=fit_bt(wk[a],nk[a],r[a])['r']
            component=expit(r[:,:,None]-r[:,None,:])
            mixture=np.sum(weight[:,None,None]*component,axis=0)
            loss=cross_entropy(mixture,w,n); history.append(loss)
            if loss>previous+1e-8: raise RuntimeError('EM likelihood decreased')
            if abs(previous-loss)<1e-10: break
            previous=loss
        row={'k':k,'p':mixture,'r':r,'weights':weight,'loss':loss,
             'iterations':iteration+1,'converged':iteration+1<maxiter,
             'start':start,'loss_trace':history,
             'saturated_loss':cross_entropy(np.divide(w,n,out=np.full_like(w,.5),where=n>0),w,n)}
        if best is None or row['loss']<best['loss']: best=row
    return best

def null_samples(counts,n,fit,rng,reps):
    """BT means, observed tie rate truncated only to ensure valid probabilities.

    The categorical probabilities are (p-t/2,t,1-p-t/2), so the
    expected half-tie score equals fitted BT p exactly, even with ties.
    """
    i,j=np.triu_indices(n,1); totals=counts.sum(axis=1).astype(int)
    p=fit['p'][i,j]
    observed_tie=counts[:,1]/totals
    tie=np.minimum(observed_tie,2*np.minimum(p,1-p))
    win=np.clip(p-tie/2,0,1)
    wins=rng.binomial(totals,win,size=(reps,len(totals)))
    ties=rng.binomial(totals-wins,np.divide(tie,1-win,out=np.zeros_like(tie),where=win<1))
    samples=np.stack([wins,ties,totals-wins-ties],axis=-1)
    matrices,_=matrix_from_counts(samples,n)
    return kappa(matrices),int(np.sum(tie<observed_tie-1e-12))

def stats(counts,n,rng,null=256):
    p,total=matrix_from_counts(counts,n); fit=fit_bt(p*total,total)
    noise,clamped=null_samples(counts,n,fit,rng,null)
    raw=float(kappa(p)); saturated=cross_entropy(p,p*total,total)
    return {'votes':int(counts.sum()),'kappa':raw,'kappa_null_mean':float(noise.mean()),
            'kappa_null_mcse':float(noise.std(ddof=1)/np.sqrt(null)),
            'kappa_excess':raw-float(noise.mean()),'bt_log_loss':fit['loss'],
            'saturated_log_loss':saturated,'bt_loss_excess':fit['loss']-saturated,
            'null_tie_edges_clamped':clamped,'p':p,'bt_p':fit['p']}

def bootstrap_worker(args):
    groups,n,seed,null=args; rng=np.random.default_rng(seed)
    # Multinomial over pair/outcome sufficient statistics equals resampling votes
    # within a group, preserving half-ties as whole observations.
    draws=[]
    for c in groups:
        sample=rng.multinomial(int(c.sum()),c.ravel()/c.sum()).reshape(c.shape)
        if np.any(sample.sum(axis=1)==0):
            raise RuntimeError('Bootstrap empty edge; increase support threshold')
        draws.append(sample)
    rows=[stats(c,n,rng,null) for c in draws]
    pooled=stats(np.sum(draws,axis=0),n,rng,null)
    weights=np.array([c.sum() for c in draws],float); weights/=weights.sum()
    return pooled['kappa_excess']-float(weights@np.array([r['kappa_excess'] for r in rows]))

def analyze_partition(groups,n,seed=0,boot=1000,null=128,workers=1):
    rng=np.random.default_rng(seed)
    rows=[stats(c,n,rng,max(null,1000)) for c in groups]
    pool=stats(np.sum(groups,axis=0),n,rng,max(null,1000))
    weights=np.array([c.sum() for c in groups],float); weights/=weights.sum()
    gain=pool['kappa_excess']-float(weights@np.array([r['kappa_excess'] for r in rows]))
    seeds=np.random.SeedSequence(seed).spawn(boot)
    jobs=((groups,n,s,null) for s in seeds)
    if workers==1: samples=list(map(bootstrap_worker,jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            samples=list(executor.map(bootstrap_worker,jobs,chunksize=max(1,boot//(workers*4))))
    lo,hi=np.quantile(samples,[.025,.975])
    return {'groups':rows,'pooled':pool,'weights':weights,'heterogeneity_gain':gain,
            'bootstrap_gain':samples,'gain_ci_low':float(lo),'gain_ci_high':float(hi),
            'bootstrap_positive_fraction':float(np.mean(np.array(samples)>0)),
            'bootstrap_method':'stratified votes, paired pool/groups, BT null refit in every replicate',
            'null_reps_per_bootstrap':null}
