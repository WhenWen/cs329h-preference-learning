"""Weighted HodgeRank on observed comparison edges; no imputed edges."""
from dataclasses import dataclass
import itertools
import numpy as np
from scipy.linalg import svd
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsmr
from scipy.special import logit
from .core import fit_bt

@dataclass
class Graph:
    models: list
    edges: np.ndarray
    weights: np.ndarray
    gradient_basis: np.ndarray
    triangles: np.ndarray

    @classmethod
    def build(cls, models, edges, weights):
        edges=np.asarray(edges,dtype=int); weights=np.asarray(weights,float)
        if np.any(weights<=0): raise ValueError('Nonpositive Hodge weights')
        b=np.zeros((len(edges),len(models)))
        b[np.arange(len(edges)),edges[:,0]]=1
        b[np.arange(len(edges)),edges[:,1]]=-1
        u,s,_=svd(np.sqrt(weights)[:,None]*b,full_matrices=False)
        basis=u[:,s>max(b.shape)*np.finfo(float).eps*max(s)]
        edge_index={tuple(pair):i for i,pair in enumerate(edges)}
        neighbors={i:set() for i in range(len(models))}
        for i,j in edges: neighbors[i].add(j); neighbors[j].add(i)
        triangles=[]
        for i,j in edges:
            for k in sorted(neighbors[i]&neighbors[j]):
                if k>j: triangles.append([edge_index[i,j],edge_index[j,k],edge_index[i,k]])
        return cls(list(models),edges,weights,basis,np.asarray(triangles,int).reshape(-1,3))

    def decompose(self,y,full=False):
        y=np.asarray(y,float); z=y*np.sqrt(self.weights)
        grad=(z@self.gradient_basis)@self.gradient_basis.T
        residual=z-grad; energy=np.sum(z*z,axis=-1)
        cyclic=np.sum(residual*residual,axis=-1)
        ratio=np.divide(cyclic,energy,out=np.zeros_like(cyclic),where=energy>1e-24)
        if not full: return ratio
        if y.ndim!=1: raise ValueError('Full decomposition expects one vector')
        curl=np.zeros(len(y))
        if len(self.triangles):
            rows=self.triangles.ravel(); cols=np.repeat(np.arange(len(self.triangles)),3)
            signs=np.tile([1.,1.,-1.],len(self.triangles))
            c=coo_matrix((signs/np.sqrt(self.weights[rows]),(rows,cols)),
                         shape=(len(y),len(self.triangles))).tocsr()
            solution=lsmr(c,residual,atol=1e-11,btol=1e-11,maxiter=max(1000,10*len(y)))
            if solution[1] not in [0,1,2,4,5]: raise RuntimeError(f'Triangle projection failed: {solution[1]}')
            curl=c@solution[0]
        harmonic=residual-curl
        denom=max(float(energy),1e-24)
        return {'kappa':float(ratio),'triangle_share':float(curl@curl/denom),
                'harmonic_share':float(harmonic@harmonic/denom),
                'projection_energy_error':float(abs(curl@curl+harmonic@harmonic-cyclic)/denom),
                'gradient_rank':self.gradient_basis.shape[1]}

    def logits(self,counts):
        total=counts.sum(axis=-1)
        # R1 continuity correction applies to logits, not to the empirical P.
        p=(counts[...,0]+.5*counts[...,1]+.5)/(total+1.)
        return logit(p)

    def matrices(self,counts):
        n=len(self.models); i,j=self.edges.T
        totals=counts.sum(axis=1); wins=counts[:,0]+.5*counts[:,1]
        w=np.zeros((n,n)); v=np.zeros((n,n))
        w[i,j]=wins; w[j,i]=totals-wins; v[i,j]=totals; v[j,i]=totals
        return w,v

    def fit(self,counts):
        w,v=self.matrices(counts)
        fitted=fit_bt(w,v)
        i,j=self.edges.T
        return fitted['p'][i,j],fitted['loss'],fitted['r']


def categorical(totals,p,tie,rng,reps):
    totals=np.asarray(totals,dtype=int)
    tie=np.minimum(tie,2*np.minimum(p,1-p))
    win=np.clip(p-.5*tie,0,1)
    wins=rng.binomial(totals,win,size=(reps,len(totals)))
    ties=rng.binomial(totals-wins,np.divide(tie,1-win,out=np.zeros_like(tie),where=win<1))
    return np.stack([wins,ties,totals-wins-ties],axis=-1)


def matched_counts(pool,target,rng,reps):
    """Exact without-replacement sample on each edge, preserving whole ties."""
    pool=np.asarray(pool,dtype=int); target=np.asarray(target,dtype=int)
    total=pool.sum(axis=1)
    if np.any(target>total): raise ValueError('Matched pool smaller than group')
    wins=rng.hypergeometric(pool[:,0],total-pool[:,0],target,size=(reps,len(target)))
    remaining=target-wins
    # A degenerate remaining urn must produce zero; numpy supports (0,0,0).
    ties=rng.hypergeometric(pool[:,1],pool[:,2],remaining)
    return np.stack([wins,ties,target-wins-ties],axis=-1)


def graph_summary(graph,counts,rng,null=128,full=False):
    total=counts.sum(axis=1)
    if np.any(total<=0): raise ValueError('Empty selected edge')
    p,loss,r=graph.fit(counts)
    tie=counts[:,1]/total
    draws=categorical(total,p,tie,rng,null)
    null_values=graph.decompose(graph.logits(draws))
    y=graph.logits(counts); value=float(graph.decompose(y))
    phat=(counts[:,0]+.5*counts[:,1])/total
    clip=np.clip(phat,1e-12,1-1e-12)
    saturated=float(np.sum(-total*(phat*np.log(clip)+(1-phat)*np.log1p(-clip)))/total.sum())
    result={'kappa':value,'kappa_null_mean':float(null_values.mean()),
            'kappa_null_mcse':float(null_values.std(ddof=1)/np.sqrt(null)),
            'kappa_excess':value-float(null_values.mean()),'bt_log_loss':loss,
            'saturated_log_loss':saturated,'bt_loss_excess':loss-saturated,
            'null_tie_edges_clamped':int(np.sum(tie>2*np.minimum(p,1-p))),
            'votes':int(total.sum())}
    if full:
        result.update(graph.decompose(y,full=True))
        # Raw probability-scale share is explicitly secondary, not BT cyclicity.
        result['raw_probability_scale_kappa']=float(graph.decompose(phat-.5))
        result['empirical_p']=phat; result['bt_p']=p; result['bt_utilities']=r
    return result


def contrast(graph,group,pool,rng,null=128,matched=32,full=False):
    row=graph_summary(graph,group,rng,null,full)
    target=group.sum(axis=1).astype(int)
    pp,ploss,pr=graph.fit(pool)
    ptie=pool[:,1]/pool.sum(axis=1)
    draws=matched_counts(pool,target,rng,matched)
    kappas=graph.decompose(graph.logits(draws))
    nulldraws=categorical(target,pp,ptie,rng,null)
    nullk=graph.decompose(graph.logits(nulldraws))
    pooled={'kappa':float(kappas.mean()),'matched_kappa_mcse':float(kappas.std(ddof=1)/np.sqrt(matched)),
            'kappa_null_mean':float(nullk.mean()),'kappa_null_mcse':float(nullk.std(ddof=1)/np.sqrt(null)),
            'kappa_excess':float(kappas.mean()-nullk.mean()),'bt_log_loss_full_pool':ploss,
            'pool_votes':int(pool.sum()),'matched_votes':int(target.sum()),
            'null_tie_edges_clamped':int(np.sum(ptie>2*np.minimum(pp,1-pp)))}
    if full:
        components=[graph.decompose(graph.logits(c),full=True) for c in draws[:min(16,matched)]]
        for key in ['triangle_share','harmonic_share']:
            pooled[key]=float(np.mean([r[key] for r in components]))
        pooled['decomposition_subsamples']=len(components)
        pooled['counts']=pool; row['counts']=group
    return {'group':row,'pooled_matched':pooled,
            'heterogeneity_gain':pooled['kappa_excess']-row['kappa_excess']}
