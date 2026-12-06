import unittest
import numpy as np
from scipy.special import softmax
from core import family,gaps

class Identity(unittest.TestCase):
    def test_ipo_lyapunov(self):
        P,_,_ = family('F4',.75,1,0)
        rng = np.random.default_rng(0)
        for _ in range(3):
            mu = rng.dirichlet(np.ones(10))
            tau = .2
            br = softmax((P-.5)@mu/tau)
            eps = 1e-6
            numerical = (gaps(mu+eps*(br-mu),P,tau)[1]-gaps(mu-eps*(br-mu),P,tau)[1])/(2*eps)
            exact = -gaps(mu,P,tau)[1]-tau*np.sum(br*np.log(br/mu))
            self.assertAlmostEqual(numerical,exact,places=8)
