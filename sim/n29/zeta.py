"""Kendall-Babington Smith circular-triad consistency coefficient zeta (E6, Pokharel et al. 2026).

zeta = 1 - T / T_max, T = number of circular triads in the tournament,
T_max = (n^3 - n)/24 for odd n and (n^3 - 4n)/24 for even n (Pokharel et al., Eq. 2).

Edges are given as a skew sign matrix S with S[i,j] = +1 if i beats j, -1 if j beats i, 0 for a tie.
Pokharel et al. give no tie rule (their tournaments have exactly one direction per pair), so ties get
two counts: `expected` = expected circular triads when every tie is broken by a fair coin (primary), and
`strict` = ties break cycles (lower bound).
"""
import hashlib
from itertools import combinations, product

import numpy as np
from scipy.optimize import linprog


def t_max(n):
    return (n ** 3 - n) / 24 if n % 2 else (n ** 3 - 4 * n) / 24


def random_tournament_zeta(n):
    """zeta of the expected uniformly random tournament: E[T] = C(n,3)/4."""
    return 1 - (n * (n - 1) * (n - 2) / 6 / 4) / t_max(n)


def circular_triads(S):
    """Return (expected_under_fair_tie_breaks, strict_count) circular triads for sign matrix S."""
    S = np.asarray(S)
    n = len(S)
    exp = 0.0
    strict = 0
    for a, b, c in combinations(range(n), 3):
        e = [S[a, b], S[b, c], S[c, a]]  # cycle orientation a->b->c->a
        ties = [k for k in range(3) if e[k] == 0]
        if not ties:
            if e[0] == e[1] == e[2]:
                exp += 1
                strict += 1
            continue
        hits = 0
        for fill in product((1, -1), repeat=len(ties)):
            f = list(e)
            for k, v in zip(ties, fill):
                f[k] = v
            hits += f[0] == f[1] == f[2]
        exp += hits / 2 ** len(ties)
    return exp, strict


def zeta(S):
    n = len(S)
    exp, strict = circular_triads(S)
    tm = t_max(n)
    return dict(n=n, t_max=tm, triads_expected=exp, triads_strict=strict,
                zeta=1 - exp / tm, zeta_ties_break_cycles=1 - strict / tm, ties=int(np.sum(np.triu(np.asarray(S) == 0, 1))))


def sign_from_margin(M, tol):
    """M skew (e.g. P - 0.5 or a logit difference); |M| <= tol is a tie."""
    M = np.asarray(M, dtype=float)
    S = np.where(M > tol, 1, np.where(M < -tol, -1, 0))
    np.fill_diagonal(S, 0)
    return S


def pair_seed(*parts):
    return int(hashlib.sha256('|'.join(str(p) for p in parts).encode()).hexdigest()[:8], 16)


def random_order_sign(F, R, rng):
    """Pokharel et al. protocol: per pair, one presentation order chosen at random; hard verdict from it.
    F[i,j] = logit preference for i when i is shown first; R[i,j] = same when j is shown first."""
    n = len(F)
    S = np.zeros((n, n), dtype=int)
    for i, j in combinations(range(n), 2):
        d = F[i, j] if rng.random() < 0.5 else R[i, j]
        s = 1 if d > 0 else (-1 if d < 0 else 0)
        S[i, j] = s
        S[j, i] = -s
    return S


def condorcet_winner(S):
    n = len(S)
    w = [i for i in range(n) if all(S[i, k] == 1 for k in range(n) if k != i)]
    return w[0] if w else None


def maximal_lottery(P):
    """Maximin strategy of the symmetric zero-sum game with payoff P - 0.5 (the tau -> 0 regularized Nash)."""
    A = np.asarray(P, dtype=float) - 0.5
    np.fill_diagonal(A, 0)
    n = len(A)
    # variables x (n), v; maximize v s.t. (A^T x)_k >= v, sum x = 1, x >= 0
    c = np.r_[np.zeros(n), -1.0]
    A_ub = np.c_[-A.T, np.ones(n)]
    r = linprog(c, A_ub=A_ub, b_ub=np.zeros(n), A_eq=np.r_[np.ones(n), 0.0][None], b_eq=[1.0],
                bounds=[(0, None)] * n + [(None, None)], method='highs')
    if not r.success:
        raise RuntimeError('maximal lottery LP failed: ' + str(r.message))
    return np.clip(r.x[:n], 0, None)
