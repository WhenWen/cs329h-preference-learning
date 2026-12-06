"""Independent numerical invariants, executed only on a CPU compute host."""
import numpy as np
from scipy.special import expit, softmax

def run():
    from sim.n16b import driver as d
    # Every pure policy belongs to the Nash set when all comparisons tie.
    info = d.matrix_info(np.full((3, 3), .5))
    assert info['support_union'] == [0, 1, 2]
    assert info['borda_outside'] is False
    assert d.nash_set_distance(np.full((3,3),.5),np.array([.2,.3,.5])) < 1e-10
    P = np.array([[.5,.7,.3],[.3,.5,.7],[.7,.3,.5]])
    info = d.matrix_info(P)
    assert info['set'] == 'a' and info['cycle']
    for algo in ('ipo', 'dpo'):
        for tau in (.001, .05, 1.):
            x, residual = d.fixed_point(P, tau, 1., algo)
            assert residual < 1e-9
            assert np.max(np.abs(x)) < 1e-7
            sys = d.damped.System(P, np.ones(3)/3, tau, 1., algo)
            D = sys.D(x)
            factor = 1 if algo == 'ipo' else 4
            beta = .2*np.sqrt(3)*factor/(3*tau)
            assert abs(np.max(np.abs(np.linalg.eigvals(D).imag))-beta) < 1e-8
    for n in (3,5,9):
        balanced=d.flow.balanced(n,.2)
        for alpha in (.01, 1., 4*n, 100., 1e4):
            m=d.flow.Model(balanced,.05,1.)
            J=d.flow_jacobian(m,np.zeros(n),alpha)
            rate,label,prec=d.spectrum(J)
            expected=d.flow.t4c_maxre(n,.2,.05,1.,alpha)[0]
            assert abs(rate-expected) < 1e-8,(n,rate,expected)
    avg=d.core.Model(P,np.ones(3)/3,.1,'ipo')
    assert np.max(avg.t5a_identity(np.array([[.2,.3,.5]]))) < 1e-7
    # Nonuniform, near-boundary fixed points must solve unweighted T1 moments.
    Q=expit(np.array([1.,0.,-1.])[:,None]-np.array([1.,0.,-1.])[None,:])
    x,err=d.fixed_point(Q,.001,1.,'dpo')
    assert err < 1e-9 and np.max(np.abs(x-np.array([1000.,0.,-1000.])))<1e-5
    # Check exact mixed-sampling Jacobian away from the fixed point.
    m=d.flow.Model(P,.05,.5); z=np.arange(6)*.03; z[:3]-=z[:3].mean(); z[3:]-=z[3:].mean()
    J=m.flow_jac_full(z,3.)
    fd=np.column_stack([(m.flow_rhs(z+np.eye(6)[j]*1e-6,3.)-m.flow_rhs(z-np.eye(6)[j]*1e-6,3.))/2e-6 for j in range(6)])
    assert np.max(abs(J-fd)) < 1e-7
    assert d.strict_score([{'start':'small','agree':True},{'start':'small','agree':False,'label':'unresolved'},{'start':'large','agree':True}])==.5
    print('N16B regression checks PASS',flush=True)
