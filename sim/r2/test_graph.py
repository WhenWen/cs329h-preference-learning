import unittest
import numpy as np
from scipy.special import expit,logit
from sim.r2.graph import Graph,matched_counts,contrast

class GraphTests(unittest.TestCase):
    def test_bt_zero_on_disconnected_graph(self):
        edges=np.array([[0,1],[0,2],[1,2],[3,4]])
        g=Graph.build(list('abcde'),edges,[60,90,120,200])
        r=np.array([-1.,.2,.8,2.,-1.]); y=r[edges[:,0]]-r[edges[:,1]]
        self.assertLess(float(g.decompose(y)),1e-25)

    def test_bt_fit_sparse_components_and_unequal_counts(self):
        from .core import fit_bt
        d=80; n=np.zeros((d,d)); r=np.sin(np.arange(d)*.7)
        # Two disconnected chains, with unequal exposure; utilities have one
        # arbitrary additive constant per component, but edge means are unique.
        for start,end in [(0,40),(40,80)]:
            for i in range(start,end-1): n[i,i+1]=n[i+1,i]=60 if i%3 else 6000
        truth=expit(r[:,None]-r[None,:]); w=n*truth
        fit=fit_bt(w,n)
        np.testing.assert_allclose(fit['p'][n>0],truth[n>0],atol=1e-7,rtol=0)
    def test_triangle_and_harmonic(self):
        # Triangle and chordless square share one vertex; also one bridge.
        edges=np.array([[0,1],[0,2],[1,2],[2,3],[2,5],[3,4],[4,5],[5,6]])
        g=Graph.build(list('abcdefg'),edges,np.ones(8))
        triangle=np.array([1,-1,1,0,0,0,0,0.])
        square=np.array([0,0,0,1,-1,1,1,0.])
        a=g.decompose(triangle,True); b=g.decompose(square,True)
        self.assertAlmostEqual(a['triangle_share'],1)
        self.assertLess(a['harmonic_share'],1e-20)
        self.assertAlmostEqual(b['harmonic_share'],1)
        self.assertLess(b['triangle_share'],1e-20)
    def test_matched_votes_and_ties(self):
        c=np.array([[100,30,70],[0,0,100],[100,0,0]])
        d=matched_counts(c,np.array([50,50,50]),np.random.default_rng(0),50)
        np.testing.assert_array_equal(d.sum(axis=-1),np.full((50,3),50))
        self.assertTrue(np.all(d<=c))
    def test_identical_group_and_pool(self):
        c=np.array([[30,10,60],[40,20,40],[45,10,45]])
        g=Graph.build(list('abc'),[[0,1],[0,2],[1,2]],c.sum(axis=1))
        row=contrast(g,c,c,np.random.default_rng(0),null=2000,matched=8,full=True)
        self.assertLess(abs(row['heterogeneity_gain']),.02)
        self.assertAlmostEqual(row['group']['kappa'],row['pooled_matched']['kappa'])
    def test_r1_continuity_recipe(self):
        c=np.array([[0,0,50],[20,10,20],[50,0,0]])
        g=Graph.build(list('abc'),[[0,1],[0,2],[1,2]],c.sum(axis=1))
        np.testing.assert_allclose(g.logits(c),logit((c[:,0]+.5*c[:,1]+.5)/51))

    def test_cross_release_multiset_and_orientation(self):
        from .graph_data import normalize,merge_normalized
        base={'model_a':'a','model_b':'b','winner':'model_a','language':'en',
              'prompt':['q'],'response_a':['yes'],'response_b':['no']}
        a=normalize(dict(base,id='a'),'140k'); b=normalize(dict(base,id='b'),'140k')
        reverse=dict(base,id='c',model_a='b',model_b='a',winner='model_b',response_a=['no'],response_b=['yes'])
        c=normalize(reverse,'100k')
        self.assertEqual(a['dedup_key'],c['dedup_key'])
        merged,audit=merge_normalized([('140k',[a,b]),('100k',[c])])
        self.assertEqual(len(merged),2)
        self.assertEqual(audit[-1]['duplicates_removed'],1)
        other=normalize(dict(base,id='d',winner='model_b'),'55k')
        merged,_=merge_normalized([('140k',[a,b]),('55k',[other])])
        self.assertEqual(len(merged),3)

    def test_joint_bootstrap_keeps_overlapping_groups_identical(self):
        from .graph_experiment import init_worker,bootstrap_one
        counts=np.array([[30,10,60],[40,20,40],[45,10,45]])
        g=Graph.build(list('abc'),[[0,1],[0,2],[1,2]],counts.sum(axis=1))
        codes=np.repeat(np.arange(9),counts.ravel()); rows=np.arange(len(codes))
        ctx={'graph':g,'group_rows':rows,'pool_rows':rows,'group_code':codes,'pool_code':codes}
        init_worker([ctx,ctx],len(codes),128,16)
        result=bootstrap_one(0)
        self.assertEqual(result['weights'][0],len(codes))
        self.assertEqual(result['weights'][1],len(codes))
        self.assertTrue(np.isfinite(result['gain']))
        self.assertLess(abs(result['gain']),.03)

if __name__=='__main__': unittest.main()
