import unittest
import numpy as np
import pandas as pd
from sim.r2.latent import Data, Mixture, optimize, em, planted_votes, split_halves, homogeneous_resample


def toy(level, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for v in range(300):
        for _ in range(4):
            i, j = sorted(rng.choice(6, 2, replace=False))
            rows.append((v, i, j, int(rng.choice(3, p=[.45, .1, .45]))))
    return Data(pd.DataFrame(rows, columns=['unit', 'i', 'j', 'outcome']), [f'm{k}' for k in range(6)], level)


class LatentTests(unittest.TestCase):
    def test_gradient_matches_finite_differences(self):
        for level in ['voter', 'vote']:
            m = toy(level).model()
            for k in [1, 2, 3]:
                x = np.random.default_rng(k).normal(0, .7, m.size(k))
                _, g = m.value_and_grad(x, k)
                fd = np.array([(m.loss(x + 1e-6 * e, k) - m.loss(x - 1e-6 * e, k)) / 2e-6 for e in np.eye(len(x))])
                self.assertLess(np.max(np.abs(g - fd)), 1e-7, (level, k))

    def test_vote_level_matches_fractional_cross_entropy(self):
        from sim.r2.core import cross_entropy
        d = toy('vote'); m = d.model()
        r = np.random.default_rng(3).normal(0, 1, (2, 6)); a = np.log([.3, .7])
        x = m.pack(a, r)
        p = .3 * (1 / (1 + np.exp(-(r[0][:, None] - r[0][None, :])))) + .7 * (1 / (1 + np.exp(-(r[1][:, None] - r[1][None, :]))))
        v = d.votes; W = np.zeros((6, 6)); N = np.zeros((6, 6))
        s = np.where(v.outcome == 0, 1., np.where(v.outcome == 1, .5, 0.))
        np.add.at(W, (v.i, v.j), s); np.add.at(N, (v.i, v.j), 1)
        W = W + (N - W).T; N = N + N.T
        self.assertAlmostEqual(m.loss(x, 2), cross_entropy(p, W, N), places=10)

    def test_k1_fit_converges_and_em_does_not_decrease_likelihood(self):
        m = toy('voter').model()
        fit = optimize(m, 1, np.zeros(m.size(1)))
        self.assertTrue(fit['converged'], fit)
        r = np.random.default_rng(0).normal(0, 1, (2, 6)); a = np.zeros(2)
        before = m.loss(m.pack(a, r), 2)
        a2, r2 = em(m, a, r, 5)
        self.assertLessEqual(m.loss(m.pack(a2, r2), 2), before + 1e-12)

    def test_halves_disjoint_and_single_votes_dropped(self):
        d = toy('voter'); a, b = split_halves(d.votes, np.random.default_rng(0))
        self.assertEqual(len(set(a.index) & set(b.index)), 0)
        self.assertEqual(len(a) + len(b), len(d.votes))
        self.assertTrue((a.groupby('unit').size() == 2).all())

    def test_homogeneous_resample_keeps_edges(self):
        d = toy('voter'); v = homogeneous_resample(d.votes, 6, np.random.default_rng(0))
        self.assertTrue((v[['unit', 'i', 'j']].to_numpy() == d.votes[['unit', 'i', 'j']].to_numpy()).all())


if __name__ == '__main__':
    unittest.main()
