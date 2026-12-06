import unittest
import numpy as np
from scipy.special import expit
from sim.r2.core import kappa, fit_bt, fit_mixture, matrix_from_counts, common_clique, analyze_partition

class R2Tests(unittest.TestCase):
    def test_unknown_language_is_not_a_group(self):
        from sim.r2.experiment import eligible_languages
        counts={'en':71169,'pl':13813,'und':11833,'ru':9262,'zh':6501,
                '<err>':9000,'__missing__':9000,'de':4311}
        self.assertEqual(eligible_languages(counts),['en','pl','ru','zh'])
    def test_arena_both_bad_is_tie(self):
        from sim.r2.experiment import WINNER_OUTCOMES
        self.assertEqual(WINNER_OUTCOMES['both_bad'],1)
    def test_bt_is_gradient(self):
        r=np.array([-1., .2, .8, 1.3])
        p=expit(r[:,None]-r[None,:])
        self.assertLess(kappa(p),1e-25)
        n=np.full((4,4),1000.); np.fill_diagonal(n,0)
        fit=fit_bt(p*n,n)
        np.testing.assert_allclose(fit['p'],p,atol=1e-7)
    def test_rotated_mixture(self):
        r=np.array([3.,0.,-3.])
        ps=[expit(np.roll(r,k)[:,None]-np.roll(r,k)[None,:]) for k in range(3)]
        p=np.mean(ps,axis=0)
        self.assertGreater(kappa(p),.999999)
        self.assertLess(max(kappa(x) for x in ps),1e-25)
        n=np.ones((3,3))*10000; np.fill_diagonal(n,0)
        fit=fit_mixture(p*n,n,3,seed=0,restarts=4,maxiter=600)
        self.assertLess(fit['loss']-fit['saturated_loss'],1e-5)
    def test_counts_and_orientation(self):
        c=np.array([[30,20,50],[50,0,50],[10,40,50]])
        p,n=matrix_from_counts(c,3)
        self.assertAlmostEqual(p[0,1],.4)
        self.assertAlmostEqual(p[1,0],.6)
        np.testing.assert_allclose(p+p.T,1)
        perm=[2,0,1]
        self.assertAlmostEqual(kappa(p),kappa(p[np.ix_(perm,perm)]))
    def test_common_clique(self):
        counts=np.array([[0,60,60,60],[60,0,60,0],[60,60,0,0],[60,0,0,0]])
        self.assertEqual(common_clique([counts,counts],50),[0,1,2])
    def test_bootstrap_runs_and_finite(self):
        c=np.array([[35,10,55],[20,10,70],[40,10,50]])
        out=analyze_partition([c,c],3,seed=0,boot=4,null=8,workers=2)
        self.assertTrue(np.isfinite(out['heterogeneity_gain']))
        self.assertEqual(len(out['bootstrap_gain']),4)
    def test_parallel_mixture(self):
        r=np.array([-1.,.2,.8,1.3])
        p=expit(r[:,None]-r[None,:]); n=np.full((4,4),1000.); np.fill_diagonal(n,0)
        fit=fit_mixture(p*n,n,2,seed=0,restarts=2,maxiter=100,workers=2)
        self.assertEqual(len(fit['restart_losses']),2)
        self.assertLess(fit['loss']-fit['saturated_loss'],1e-5)

if __name__=='__main__': unittest.main()
