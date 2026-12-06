"""Exact rational certificates for small skew games (n<=8 in R5)."""
from functools import lru_cache
from itertools import combinations
import numpy as np
from sympy import Matrix, Rational, zeros, ones
from sympy.solvers.simplex import linprog as rational_linprog


def certified_float_basis(c,G,h,E,f):
    """Floating LP identifies a basis only; rational KKT checks prove the answer."""
    from scipy.optimize import linprog
    n=len(c)
    gf=np.array(G,dtype=float);hf=np.array(h,dtype=float).ravel()
    ef=np.array(E,dtype=float);ff=np.array(f,dtype=float).ravel()
    cf=np.array(c,dtype=float).ravel()
    for method,presolve in [('highs',True),('highs-ds',False),('highs-ipm',False)]:
        r=linprog(cf,A_ub=gf,b_ub=hf,A_eq=ef,b_eq=ff,bounds=(0,None),method=method,options={'presolve':presolve})
        if not r.success:continue
        # Include positive-dual active constraints first; fill the degenerate
        # zero-dual face with independent rows. Nothing is rounded into a result.
        for tol in [1e-9,1e-7,1e-5]:
            rows=[(E.row(i),f[i],False,0.) for i in range(E.rows)]
            candidates=[]
            for i in range(G.rows):
                if abs(float(r.ineqlin.residual[i]))<=tol*(1+abs(float(h[i]))):
                    candidates.append((G.row(i),h[i],True,abs(float(r.ineqlin.marginals[i]))))
            for i in range(n):
                if abs(r.x[i])<=tol:
                    row=zeros(1,n);row[i]=-1
                    candidates.append((row,0,True,abs(float(r.lower.marginals[i]))))
            candidates.sort(key=lambda z:-z[3]);rows+=candidates
            selected=[];rank=0
            for row in rows:
                trial=Matrix.vstack(*[z[0] for z in selected],row[0]) if selected else row[0]
                newrank=trial.rank()
                if newrank>rank:selected.append(row);rank=newrank
                if rank==n:break
            if rank<n:continue
            R=Matrix.vstack(*[z[0] for z in selected]);rhs=Matrix([z[1] for z in selected])
            x=R.inv()*rhs;y=R.T.inv()*(-c)
            if not (all(z>=0 for z in x) and all(z<=0 for z in G*x-h) and E*x==f):continue
            if any(y[i]<0 for i,z in enumerate(selected) if z[2]):continue
            assert R.T*y==-c and R*x==rhs
            # y>=0 on inequalities, free on equalities, and complementarity:
            # c*x = -rhs*y certifies optimality exactly for the original LP.
            value=(c.T*x)[0];assert value==-(rhs.T*y)[0]
            return value,x
    return None


def exact_lp(c,G,h,E,f):
    c=Matrix(c);G=Matrix(G);h=Matrix(h);E=Matrix(E);f=Matrix(f)
    certified=certified_float_basis(c,G,h,E,f)
    if certified is not None:return certified
    value,raw=rational_linprog(list(c),G,h,E,f)
    x=Matrix(raw)
    assert all(z>=0 for z in x) and all(z<=0 for z in G*x-h) and E*x==f
    # A matching feasible dual is an independently checkable optimality certificate.
    D=(-G.T).row_join(E.T).row_join(-E.T)
    dc=h.col_join(-f).col_join(f)
    dual_value,dual_raw=rational_linprog(list(dc),D,c)
    d=Matrix(dual_raw)
    assert all(z>=0 for z in d) and all(z<=0 for z in D*d-c)
    assert (c.T*x)[0]==value and (dc.T*d)[0]==dual_value and value+dual_value==0
    return value,x


def canonical(A):
    A=np.asarray(A,dtype=float)
    assert np.isfinite(A).all() and np.max(abs(A+A.T))<1e-12
    B=(A-A.T)/2
    return tuple(map(float,B.ravel())),len(B)


@lru_cache(maxsize=2048)
def certified_game(key,n):
    B=Matrix(n,n,[Rational(v) for v in key]);assert B+B.T==zeros(n)
    if B==zeros(n):return B,ones(n,1)/n,tuple(range(n)),False,'all_tied'
    # For a generic skew game, the equilibrium is unique on an odd support.
    # Positive kernel + strictly losing outsiders proves uniqueness exactly.
    for size in range(1,n+1,2):
        for support in combinations(range(n),size):
            sub=B.extract(support,support)
            basis=sub.nullspace()
            if len(basis)!=1:continue
            v=basis[0]
            if all(z<0 for z in v):v=-v
            if not all(z>0 for z in v):continue
            v=v/sum(v);p=zeros(n,1)
            for i,z in zip(support,v):p[i]=z
            payoff=B*p
            if all(payoff[i]<0 for i in range(n) if i not in support):
                assert all(payoff[i]==0 for i in support)
                return B,p,support,True,'positive_kernel_strict_outsiders'
    # Degenerate games need the whole optimal face, not one arbitrary support.
    points=[];support=[]
    for i in range(n):
        c=zeros(n,1);c[i]=-1
        _,p=exact_lp(c,B,zeros(n,1),ones(1,n),Matrix([1]))
        if p[i]>0:support.append(i)
        points.append(p)
    p=sum(points,zeros(n,1))/n
    assert all(z<=0 for z in B*p) and sum(p)==1
    unique=all(q==points[0] for q in points)
    return B,p,tuple(support),unique,'primal_dual_optimal_face'


def lottery(A):
    _,p,support,_,_=certified_game(*canonical(A))
    return np.array([float(z) for z in p]),list(support)


def distance(A,bp):
    B,p,_,unique,_=certified_game(*canonical(A));n=B.rows
    target=Matrix([Rational(float(v)) for v in bp])
    distance.certified=True
    if unique:return float(sum(abs(x-y) for x,y in zip(p,target)))
    G=B.row_join(zeros(n)).col_join(Matrix.eye(n).row_join(-Matrix.eye(n))).col_join((-Matrix.eye(n)).row_join(-Matrix.eye(n)))
    h=zeros(n,1).col_join(target).col_join(-target)
    c=zeros(n,1).col_join(ones(n,1));E=ones(1,n).row_join(zeros(1,n))
    try:
        value,_=exact_lp(c,G,h,E,Matrix([1]))
        distance.certified=True
        return float(value)
    except AssertionError:
        # Degenerate (tied) games, e.g. an exact P_ij = 0.5 from bf16 logits (r7236, mt-135-2): the float
        # basis is not certifiable and sympy's simplex returned a point failing the exact feasibility check.
        # This l1 distance is a secondary statistic; report the float LP optimum and flag it uncertified.
        from scipy.optimize import linprog
        r=linprog(np.array(c,dtype=float).ravel(),A_ub=np.array(G,dtype=float),b_ub=np.array(h,dtype=float).ravel(),
                  A_eq=np.array(E,dtype=float),b_eq=[1.],bounds=(0,None),method='highs')
        if not r.success:raise RuntimeError(f'distance LP failed exactly and in float: {r.message}')
        distance.certified=False
        return float(r.fun)


def certificate_kind(A):
    return certified_game(*canonical(A))[4]
