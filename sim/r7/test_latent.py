import unittest
import numpy as np
import pandas as pd
from scipy.special import expit
from sim.r7 import latent as L
from sim.r2.latent import Mixture
from sim.r7.data import context_id

class Tests(unittest.TestCase):
    def test_missing_context_identity(self):
        self.assertEqual(context_id({'id':None,'article':'first'}), context_id({'id':None,'article':'first'}))
        self.assertNotEqual(context_id({'id':None,'article':'first'}), context_id({'id':None,'article':'second'}))
        with self.assertRaisesRegex(ValueError,'context'):
            context_id({'id':None})

    def test_context_split(self):
        d = pd.DataFrame([dict(annotator=str(w), context=str(c), a='a', b='b', y=w%2)
                          for w in range(6) for c in range(40)])
        tr, te, audit = L.split_contexts(d, 0, 4)
        self.assertFalse(set(tr.context) & set(te.context))
        self.assertEqual(set(tr.annotator), set(te.annotator))
        self.assertEqual(len(tr)+len(te), len(d))

    def test_comparison_orientation(self):
        d = pd.DataFrame([dict(annotator='x', context='p', a='a', b='b', ta='s1',tb='s2',y=1.),
                          dict(annotator='z', context='p', a='b', b='a', ta='s2',tb='s1',y=0.)])
        cols, y = L.comparison_columns(d, 'exact')
        self.assertEqual(cols[0], cols[1])
        np.testing.assert_allclose(y, [1,1])

    def test_disconnected_is_rejected(self):
        d = pd.DataFrame([dict(annotator=str(i), context=str(i), a='a',b='b',y=i%2,
                              ta='x',tb='y') for i in range(12)])
        with self.assertRaisesRegex(ValueError, 'overlap|connected'):
            L.spectral(d, 2, 'exact', 0)

    def test_planted_groups(self):
        d = L.synthetic(0, False)
        tr, te, _ = L.split_contexts(d, 0, 4)
        labels, audit = L.spectral(tr, 3, 'exact', 0)
        truth = d.groupby('annotator').truth.first()
        good = sum(truth.loc[list(labels)].groupby(pd.Series(labels)).value_counts().groupby(level=0).max())
        self.assertGreater(good/len(labels), .9)
        self.assertEqual(audit['cluster_count'], 3)

    def test_mixture_ties_and_gradient(self):
        d = pd.DataFrame([dict(annotator=str(w),a=a,b=b,y=y,context='c')
                          for w in range(3) for a,b,y in [('a','b',.5),('b','c',1),('a','c',0)]])
        model = L.to_model(d, ['a','b','c'], ['0','1','2'])
        self.assertAlmostEqual(model.N, len(d))
        x = model.pack([.2,-.1], np.array([[.3,-.2,-.1],[-.3,.1,.2]]))
        _, g = model.value_and_grad(x,2)
        fd=[]
        for i in range(len(x)):
            v=np.zeros(len(x)); v[i]=1e-5
            fd.append((model.loss(x+v,2)-model.loss(x-v,2))/2e-5)
        np.testing.assert_allclose(g,fd,atol=1e-7)
        p=L.predict(model,model,x,2)
        self.assertTrue(np.all((p>0)&(p<1)))

if __name__ == '__main__': unittest.main()
