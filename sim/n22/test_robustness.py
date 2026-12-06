"""Scientific controls. Execute only via the compute runner."""
import unittest
import numpy as np
from scipy.special import expit
from sim.n22.robustness import flags, bootstrap, combine_trace_pairs

class Controls(unittest.TestCase):
    def test_bt_rps_ties_and_long_cycle(self):
        s=np.arange(6.)
        self.assertEqual(flags(expit(s[:,None]-s[None,:]))['any_cycle'],0)
        r=flags(np.array([[.5,.8,.2],[.2,.5,.8],[.8,.2,.5]]))
        self.assertEqual(r['no_condorcet'],1)
        self.assertAlmostEqual(r['cycle_margin'],.3)
        self.assertEqual(r['robust_005'],1)
        t=flags(np.full((4,4),.5))
        self.assertEqual(t['no_condorcet'],1)
        self.assertEqual(t['no_weak_condorcet'],0)
        self.assertEqual(t['any_cycle'],0)
        P=np.full((4,4),.5)
        for i,j in [(0,1),(1,2),(2,3),(3,0)]:P[i,j]=.6;P[j,i]=.4
        self.assertAlmostEqual(flags(P)['cycle_margin'],.1)
    def test_bootstrap_units(self):
        b=bootstrap([0,1,0,1],['q0','q0','q1','q1'])
        self.assertEqual(b,[.5,.5])
        self.assertEqual(bootstrap([0,0],['a','b']),[0.,0.])
    def test_q0070_probability_first(self):
        from sim.n22.estimands import probability_trace_matrix
        from scipy.special import logit
        rec=dict(trace_count=8,models=['a','b','c'],pairs=[])
        for i,j in [(0,1),(0,2),(1,2)]:
            rec['pairs'].append(dict(i=i,j=j,
                first=dict(trace_count=8,trace_probability_mean=.8),
                reverse=dict(trace_count=8,trace_probability_mean=.4)))
        P=probability_trace_matrix(rec)
        self.assertAlmostEqual(P[0,1],float(expit((logit(.8)-logit(.4))/2)))
        self.assertNotAlmostEqual(P[0,1],.7)  # A plain probability mean across orders is also wrong.
        self.assertTrue(np.allclose(P+P.T,1))
        rec['pairs'][0]['first']['trace_probability_mean']=1.
        with self.assertRaises(ValueError):probability_trace_matrix(rec)

    def test_trace_logit_and_order_average(self):
        traces=[]
        for d in range(8):
            traces.append([dict(i=0,j=1,first=dict(logit_a=d,logit_b=0,p_a=float(expit(d)),ab_mass=1),reverse=dict(logit_a=-d,logit_b=0,p_a=float(expit(-d)),ab_mass=1))])
        p=combine_trace_pairs(traces)[0]
        self.assertAlmostEqual(p['first']['logit_a']-p['first']['logit_b'],3.5)
        self.assertAlmostEqual(p['first']['p_a'],float(expit(3.5)))
        self.assertNotAlmostEqual(p['first']['p_a'],p['first']['trace_probability_mean'])
        with self.assertRaises(ValueError):combine_trace_pairs(traces[:7])

if __name__=='__main__':unittest.main()
