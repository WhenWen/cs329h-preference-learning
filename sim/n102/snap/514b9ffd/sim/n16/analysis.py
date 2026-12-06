"""Static preference-matrix measurements, with complete-graph Hodge projection."""
from itertools import combinations
import numpy as np
from scipy.optimize import linprog
from scipy.special import logsumexp, expit


def order_matrices(n, rows):
    first=np.full((n,n),.5); second=first.copy();seen=set()
    for i,j,p_ab,p_ba in rows:
        assert 0<=i<j<n and (i,j) not in seen
        assert 0<=p_ab<=1 and 0<=p_ba<=1
        seen.add((i,j))
        first[i,j]=p_ab;first[j,i]=1-p_ab
        second[i,j]=1-p_ba;second[j,i]=p_ba
    assert len(seen)==n*(n-1)//2
    return first,second,(first+second)/2


def position_views(n,pairs):
    rows=[(r['i'],r['j'],r['first']['p_a'],r['reverse']['p_a']) for r in pairs]
    matrices=dict(zip(('first','reverse','average'),order_matrices(n,rows)))
    forward=np.zeros((n,n));reverse=np.zeros((n,n));offsets=[]
    def odds(score):
        if 'logit_a' in score:return float(score['logit_a']-score['logit_b'])
        p=np.clip(score['p_a'],1e-15,1-1e-15)
        return float(np.log(p)-np.log1p(-p))
    for r in pairs:
        i,j=r['i'],r['j'];d1,d2=odds(r['first']),odds(r['reverse'])
        forward[i,j]=d1;forward[j,i]=-d1
        reverse[i,j]=-d2;reverse[j,i]=d2
        offsets.append((d1+d2)/2)
    averaged=(forward+reverse)/2
    matrices['logit_average']=expit(averaged)
    scores=averaged.mean(axis=1);offset=float(np.mean(offsets));errors=[]
    for r in pairs:
        i,j=r['i'],r['j']
        errors.extend([odds(r['first'])-(scores[i]-scores[j]+offset),
                       odds(r['reverse'])-(scores[j]-scores[i]+offset)])
    fit={'position_offset':offset,'edge_offset_std':float(np.std(offsets)),
         'bt_plus_position_rmse':float(np.sqrt(np.mean(np.square(errors)))),
         'centered_item_scores':scores.tolist(),'edge_offsets':offsets}
    return matrices,{'first':forward,'reverse':reverse,'logit_average':averaged},fit


def checked_linprog(c, *, A_ub, b_ub, A_eq, b_eq, bounds):
    """Retry an equivalent row-scaled LP without presolve; never relax payoffs."""
    A_ub=np.asarray(A_ub,dtype=float);b_ub=np.asarray(b_ub,dtype=float)
    scales=np.maximum(np.max(abs(A_ub),axis=1),abs(b_ub));scales[scales==0]=1.
    def valid(r):
        if not r.success or not np.isfinite(r.x).all():return False
        return (np.max((A_ub@r.x-b_ub)/scales)<=1e-7
                and np.max(abs(np.asarray(A_eq)@r.x-b_eq))<=1e-8
                and np.min(r.x)>=-1e-8)
    r=linprog(c,A_ub=A_ub,b_ub=b_ub,A_eq=A_eq,b_eq=b_eq,bounds=bounds,method='highs')
    if valid(r):return r
    initial=str(r.message)
    for method in ('highs-ds','highs-ipm'):
        r=linprog(c,A_ub=A_ub/scales[:,None],b_ub=b_ub/scales,
                  A_eq=A_eq,b_eq=b_eq,bounds=bounds,method=method,
                  options={'presolve':False,'primal_feasibility_tolerance':1e-9,
                           'dual_feasibility_tolerance':1e-9,'ipm_optimality_tolerance':1e-10})
        if valid(r):
            print('LP_RECOVERY '+str({'initial':initial,'method':method,'max_scaled_violation':float(np.max((A_ub@r.x-b_ub)/scales))}),flush=True)
            return r
    raise RuntimeError(f'LP failed original and equivalent scaled retries: {initial}; {r.message}; A_ub={A_ub.tolist()}')


def maximal_lottery(A):
    from sim.n16.exact_lottery import lottery
    return lottery(A)


def matrix_stats(P, exact_logits=None):
    P=np.asarray(P,dtype=float);n=len(P)
    if P.shape!=(n,n) or not np.isfinite(P).all() or np.any(P<0) or np.any(P>1) or not np.allclose(P+P.T,1,atol=1e-12):
        raise ValueError('Invalid reciprocal matrix')
    A=P-.5;mask=~np.eye(n,dtype=bool)
    Q=np.clip(P,1e-7,1-1e-7);L=np.log(Q)-np.log1p(-Q);np.fill_diagonal(L,0)
    clipped_L=L.copy()
    if exact_logits is not None:
        L=np.asarray(exact_logits,dtype=float)
        if L.shape!=P.shape or not np.isfinite(L).all() or not np.allclose(L+L.T,0):raise ValueError('Invalid exact logit matrix')
    scores=L.mean(axis=1);residual=L-(scores[:,None]-scores[None,:]);total=np.sum(L**2)
    kappa=float(np.sum(residual**2)/total) if total>1e-24 else 0.
    strict=[i for i in range(n) if np.all(A[i,np.arange(n)!=i]>1e-8)]
    weak=[i for i in range(n) if np.all(A[i,np.arange(n)!=i]>=-1e-8)]
    triads=0
    for i,j,k in combinations(range(n),3):
        v=np.array([A[i,j],A[j,k],A[k,i]])
        triads+=int(np.all(v>1e-8) or np.all(v < -1e-8))
    borda=P.mean(axis=1);winners=np.flatnonzero(borda>=borda.max()-1e-8)
    bp=np.zeros(n);bp[winners]=1/len(winners)
    ml,support=maximal_lottery(A)
    from sim.n16.exact_lottery import distance, certificate_kind
    l1_set=distance(A,bp)
    tau=.1; positive=bp>0
    gap=tau*(logsumexp(A@bp/tau)-np.log(n))+tau*np.sum(bp[positive]*np.log(n*bp[positive]))
    clipped_scores=clipped_L.mean(axis=1);clipped_total=float(np.sum(clipped_L**2))
    clipped_kappa=float(np.sum((clipped_L-(clipped_scores[:,None]-clipped_scores[None,:]))**2)/clipped_total) if clipped_total>1e-24 else 0.
    return {'n':n,'cyclic_share_kappa':kappa,'cyclic_share_kappa_clipped':clipped_kappa,'hodge_logit_clip':1e-7 if exact_logits is None else None,'clipped_edge_share':float(np.mean((P[mask]<1e-7)|(P[mask]>1-1e-7))),
            'intransitive_triads':triads,'triad_share':triads/(n*(n-1)*(n-2)/6),
            'condorcet_winners':strict,'weak_condorcet_winners':weak,'no_condorcet':int(not strict),'no_weak_condorcet':int(not weak),
            'borda_scores':borda.tolist(),'borda_winners':winners.tolist(),'borda_policy':bp.tolist(),
            'maximal_lottery':ml.tolist(),'maximal_support_union':support,
            'borda_outside_support':int(all(int(i) not in support for i in winners)),
            'any_borda_winner_outside_support':int(any(int(i) not in support for i in winners)),
            'l1_borda_maximal_lottery':float(np.sum(abs(bp-ml))),'l1_borda_equilibrium_set':l1_set,'l1_borda_equilibrium_set_certified':bool(getattr(distance,'certified',True)),'lottery_solver_revision':'exact-rational-v2','lottery_certificate':certificate_kind(A),'lottery_skew_projection_max':float(np.max(abs(A+A.T))/2),
            'exploitability_E0':float(max(A@bp)),'lottery_exploitability_E0':float(max(A@ml)),
            'regularized_gap_Etau':float(gap),'regularized_gap_tau':tau}
