"""Run only on a compute host: python sim/block3/test_core.py."""
import unittest
import numpy as np
from scipy.special import softmax
from core import family, basis, hodge, fixed_point, flow, jacobian, components

class Numerics(unittest.TestCase):
    def test_hodge_and_norm(self):
        for k in [0, .25, .5, .75, 1]:
            P, Y, _ = family('F4', k, 1, 3)
            self.assertAlmostEqual(hodge(Y), k, places=12)
            self.assertAlmostEqual(np.linalg.norm(Y)**2, 90, places=10)
            np.testing.assert_allclose(P + P.T, 1, atol=1e-15)

    def test_root_and_jacobian(self):
        V = basis(10)
        for kind, k, strength in [('F4', .75, 1), ('BT', 0, 2), ('probit', 0, 2)]:
            P, Y, truth = family(kind, k, strength, 0)
            for lam in [0, .5, 1]:
                r, residual = fixed_point(P, .05, lam, truth)
                self.assertLess(residual, 1e-9)
                z = np.r_[V.T @ r, V.T @ (r/.05)]
                self.assertLess(np.max(abs(flow(z, P, .05, lam, 3, V))), 1e-8)
                # Off-equilibrium test includes the normally vanishing diag(E mu) term.
                z += np.random.default_rng(1).normal(0, .05, len(z))
                J = jacobian(z, P, .05, lam, 3, V)
                eps = 1e-5
                fd = np.column_stack([(flow(z+eps*e,P,.05,lam,3,V)-flow(z-eps*e,P,.05,lam,3,V))/(2*eps) for e in np.eye(len(z))])
                np.testing.assert_allclose(J, fd, atol=2e-8, rtol=2e-6)

    def test_balanced_edges(self):
        for n,c,tau in [(3,.3,.1),(5,.2,.1),(9,.1,.1)]:
            P = np.full((n,n), .5)
            for i in range(n):
                for d in range(1,n):
                    P[i,(i+d)%n] += c if d <= (n-1)//2 else -c
            beta = np.max(abs(np.linalg.eigvals(P-.5).imag))
            omega = 4*beta/(n*tau)
            hi = (omega**2-2+omega*np.sqrt(omega**2-4))/2
            lo = 1/hi
            for a, unstable in [(4*n*lo/3,False),(4*n*lo*1.2,True),(4*n,True),(4*n*hi/1.2,True),(4*n*hi*3,False)]:
                J = jacobian(np.zeros(2*n-2),P,tau,1,a,basis(n))
                self.assertEqual(np.linalg.eigvals(J).real.max()>0, unstable)

if __name__ == '__main__':
    unittest.main()
