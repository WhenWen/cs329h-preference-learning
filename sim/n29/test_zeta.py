import unittest
from itertools import combinations

import numpy as np

from sim.n29.zeta import (circular_triads, maximal_lottery, random_order_sign, random_tournament_zeta,
                          sign_from_margin, t_max, zeta)


def transitive(n):
    S = np.zeros((n, n), dtype=int)
    for i, j in combinations(range(n), 2):
        S[i, j], S[j, i] = 1, -1
    return S


def regular(n):  # odd n: i beats i+1..i+(n-1)/2 mod n, the maximally circular tournament
    S = np.zeros((n, n), dtype=int)
    for i in range(n):
        for k in range(1, (n - 1) // 2 + 1):
            S[i, (i + k) % n], S[(i + k) % n, i] = 1, -1
    return S


class ZetaTests(unittest.TestCase):
    def test_tmax(self):
        self.assertEqual(t_max(3), 1)
        self.assertEqual(t_max(5), 5)
        self.assertEqual(t_max(6), 8)
        self.assertEqual(t_max(8), 20)
        self.assertEqual(t_max(30), 1120)

    def test_transitive_and_regular(self):
        for n in (3, 4, 6, 8):
            self.assertEqual(zeta(transitive(n))['zeta'], 1.0)
        for n in (3, 5, 7):
            z = zeta(regular(n))
            self.assertEqual(z['triads_strict'], t_max(n))
            self.assertEqual(z['zeta'], 0.0)

    def test_score_formula(self):
        rng = np.random.default_rng(0)
        for n in (5, 6, 8, 9):
            for _ in range(50):
                S = transitive(n)
                for i, j in combinations(range(n), 2):
                    if rng.random() < 0.5:
                        S[i, j], S[j, i] = -S[i, j], -S[j, i]
                s = (S == 1).sum(1)
                kendall = n * (n - 1) * (n - 2) / 6 - sum(x * (x - 1) / 2 for x in s)
                e, st = circular_triads(S)
                self.assertEqual(e, kendall)
                self.assertEqual(st, kendall)

    def test_ties(self):
        S = np.array([[0, 1, 0], [-1, 0, 1], [0, -1, 0]])  # a>b>c, a~c: cycle iff c beats a
        e, st = circular_triads(S)
        self.assertEqual((e, st), (0.5, 0))
        self.assertEqual(circular_triads(np.zeros((3, 3), dtype=int)), (0.25, 0))

    def test_random_baseline(self):
        self.assertAlmostEqual(random_tournament_zeta(6), 0.375)
        self.assertAlmostEqual(random_tournament_zeta(8), 0.3)

    def test_sign_and_order(self):
        M = np.array([[0, .2, -1e-4], [-.2, 0, .3], [1e-4, -.3, 0]])
        self.assertEqual(sign_from_margin(M, 1e-3)[0, 2], 0)
        self.assertEqual(sign_from_margin(M, 1e-8)[0, 2], -1)
        F = np.array([[0, 1., 1.], [-1., 0, 1.], [-1., -1., 0]])
        S = random_order_sign(F, F, np.random.default_rng(1))
        self.assertTrue((S == transitive(3)).all())

    def test_maximal_lottery(self):
        P = np.array([[.5, .9, .2], [.1, .5, .9], [.8, .1, .5]])
        x = maximal_lottery(P)
        A = P - .5
        self.assertGreaterEqual(float(np.min(x @ A)), -1e-9)
        P2 = np.full((4, 4), .5)
        for i, j in combinations(range(4), 2):
            P2[i, j], P2[j, i] = .7, .3
        self.assertTrue(np.allclose(maximal_lottery(P2), [1, 0, 0, 0], atol=1e-8))


if __name__ == '__main__':
    unittest.main()
