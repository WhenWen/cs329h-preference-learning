"""Numerical verification: compute hosts only."""
import numpy as np
from numerics import solve_cell, summarize_curve, frozen_gap


def check_new():
    A=np.array([[0,.3,-.2],[-.3,0,.1],[.2,-.1,0]])
    nu=np.array([.6,.3,.1])
    errors=[]
    for tau in (.1,.001):
        for e in (0.,1e-4,.1,1.):
            row,z=solve_cell(A,tau,e,nu,None)
            assert row['success'], row
            assert not row['upper_violation'], row
            errors += [row['residual'],row['identity_error']]
            if e==0: assert row['regularized_gap_Etau']<1e-35
    # Two responses cannot incur any sampling bias (corrected T2d).
    for e in (1e-4,.5,1.):
        row,z=solve_cell(np.array([[0.,.2],[-.2,0.]]),.03,e,np.array([.8,.2]),None)
        assert row['success'] and abs(row['regularized_gap_Etau'])<1e-35, row
    # Independent analytic MGF: equally weighted +/-1 gives tau*log cosh(e/tau).
    import mpmath as mp
    mp.mp.dps=60
    for e in (1e-4,.01,.1,1.):
        got=frozen_gap([.5,.5],[-1.,1.],.01,e)
        want=float(mp.mpf('.01')*mp.log(mp.cosh(mp.mpf(str(e))/.01)))
        assert abs(got-want)<1e-14
    eps=np.logspace(-4,0,25)
    rows=[dict(epsilon=float(e),success=True,regularized_gap_Etau=frozen_gap([.5,.5],[-1.,1.],.01,e),spread_X=2.) for e in eps]
    summary=summarize_curve(rows,.01,2.)
    assert summary['crossover_epsilon'] is not None and summary['linear_regime'], summary
    assert summary['near_slope']>1.99, summary
    # A quadratic curve has no crossover, rather than being assigned ratio zero.
    rows=[dict(epsilon=float(e),success=True,regularized_gap_Etau=float(e*e),spread_X=2.) for e in eps]
    summary=summarize_curve(rows,.01,2.)
    assert summary['crossover_ratio'] is None and not summary['linear_regime'], summary
    return max(errors)
