"""Exhaustive fixed-point qualification before expensive trajectories (remote only)."""
import unittest
import numpy as np
from core import family, fixed_point

class FixedPointGrid(unittest.TestCase):
    def test_every_matrix_sampling_temperature(self):
        count = 0
        for kind in ['F4','BT','probit']:
            for kappa in ([0,.25,.5,.75,1] if kind=='F4' else [0]):
                for strength in ([.5,1,2] if kind=='F4' else [.5,2]):
                    for draw in (range(20) if kind=='F4' else [0]):
                        P,Y,truth = family(kind,kappa,strength,draw)
                        for tau in [.05,.1,.3]:
                            for lam in [0,.25,.5,.75,1]:
                                r,residual = fixed_point(P,tau,lam,truth)
                                self.assertLess(residual,1e-9,(kind,kappa,strength,draw,tau,lam))
                                self.assertTrue(np.all(np.isfinite(r)))
                                count += 1
                    print('Qualified',kind,kappa,strength,count,flush=True)
        self.assertEqual(count,4560)

if __name__ == '__main__':
    unittest.main()
