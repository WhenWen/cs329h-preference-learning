"""Numerical contract checks; execute only on a compute host."""
import numpy as np
from scipy.special import softmax
from sim.n01.experiment import Model, circular, basis, formula, trajectory


def check():
    errors = []
    for n in (3, 5, 9):
        Q = basis(n)
        np.testing.assert_allclose(Q.T @ Q, np.eye(n-1), atol=1e-14)
        np.testing.assert_allclose(Q.sum(0), 0, atol=1e-14)
        for lam in (0, .5, 1):
            m = Model(n, .2, .1, 20., lam)
            for scale in (0., .2):
                y = scale * np.random.default_rng(123).normal(size=2*(n-1))
                h = 1e-5
                fd = np.column_stack([(m.rhs(0,y+e*h)-m.rhs(0,y-e*h))/(2*h)
                                      for e in np.eye(len(y))])
                err = np.max(np.abs(fd-m.jac(0,y)))
                errors.append(float(err))
                assert err < 2e-8, (n,lam,scale,err)
            actual = np.linalg.eigvals(m.jac(0,np.zeros(2*(n-1)))).real.max()
            predicted = formula(n,.2,.1,20.,lam)['formula_rate']
            assert abs(actual-predicted) < 1e-10
    for n,c,tau in ((3,.3,.1),(5,.2,.1),(9,.1,.1)):
        f = formula(n,c,tau,4*n,1.)
        lo,hi = f['alpha_edge_low'],f['alpha_edge_high']
        for a,expected in zip((lo/3,lo*1.2,4*n,hi/1.2,hi*3),(-1,1,1,1,-1)):
            m=Model(n,c,tau,a,1.)
            rate=np.linalg.eigvals(m.jac(0,np.zeros(2*(n-1)))).real.max()
            assert np.sign(rate)==expected, (n,a,rate)
    # Qualify labels using independently selected, comfortably separated controls.
    import json
    from pathlib import Path
    rows=json.loads(Path('sim/n01/recovered_control.json').read_text())['rows']
    assert [r['label']=='converged' for r in rows]==[True,False,True], rows
    assert all(r['solver_success'] for r in rows)
    return errors,rows


def check_aggregation():
    """Synthetic classification fixtures only: never treated as experiment rows."""
    import pandas as pd
    from sim.n01.experiment import ALPHAS,LAMBDAS,summarize
    rows=[]
    for lam in LAMBDAS:
        for size in (.001,1.):
            for i,a in enumerate(ALPHAS):
                stable = i<5 or i>15
                rows.append(dict(n=3,c=.3,tau=.1,alpha=a,lam=lam,start_size=size,
                    formula_stable=stable,label='converged' if stable else 'limit cycle',
                    label_match=True,jacobian_match=True,jacobian_rate_error=0.,
                    solver_success=True,slow=False,max_real_eigenvalue=-1 if stable else 1))
    frame=pd.DataFrame(rows)
    metrics,_,boundaries=summarize(frame)
    assert metrics['label_agreement']==metrics['boundary_match_share']==metrics['boundary_match_share_mixed']==1.
    frame.loc[(frame.start_size==.001)&(frame.lam==1)&(frame.alpha==ALPHAS[0]),'label']='limit cycle'
    assert summarize(frame)[0]['boundary_match_share']==0.
    frame['slow']=True
    metrics,_,_=summarize(frame)
    assert metrics['label_agreement_slow_lower']==0. and metrics['label_agreement_slow_upper']==1.
