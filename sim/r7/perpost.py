"""R7 primary analysis (plan n18, q0032/q0038/q0039/q0030): per-post matrices
in summarize_from_feedback, items = the summaries themselves, workers = voters.

Per post with >= 1 compared triangle:
  * pooled strict-majority triads and the q0039 flags (winner status on complete
    posts; directed cycle and top-set cycle from the SCCs of the strict-majority
    digraph on the observed edges, ties dropped);
  * vote-triple cycle rates (one vote per edge of a triangle): within one worker
    versus mixing workers, paired on triangles that have both;
  * nulls with the real worker-by-pair assignment, 1000 seeded replications:
      RUM(s)  : per (worker, post) one ranking from u = s + Gumbel, s = the post's
                pooled BT fit (ridge lambda, because the per-post MLE is usually
                infinite), applied to every comparison that worker made (q0038);
      RUM(0)  : the same with s = 0;
      IND(s)  : every vote an independent BT(s) draw (BT-null with the same counts).
heterogeneity_gain (per-post analogue of n10) = (mixed rate - its RUM(s) null)
- (within rate - its RUM(s) null); the RUM within null is 0 by construction.
"""
import numpy as np
from scipy.special import expit
from .stats import post_triangles, digraph_flags, winner_status, matrix_stats


def ridge_bt(n, i, j, wins, totals, lam):
    r = np.zeros(n)
    for _ in range(200):
        p = expit(r[i] - r[j])
        resid = totals * p - wins
        g = lam * r + np.bincount(i, resid, minlength=n) - np.bincount(j, resid, minlength=n)
        c = totals * p * (1 - p)
        H = lam * np.eye(n)
        np.add.at(H, (i, i), c); np.add.at(H, (j, j), c); np.add.at(H, (i, j), -c); np.add.at(H, (j, i), -c)
        step = np.linalg.solve(H, g); r -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    return r - r.mean()


class Post:
    def __init__(self, post):
        a, b, y, w = post['a'], post['b'], np.asarray(post['y'], float), post['w']
        self.items = sorted(set(a) | set(b)); n = self.n = len(self.items)
        idx = {m: k for k, m in enumerate(self.items)}
        ia = np.array([idx[x] for x in a]); ib = np.array([idx[x] for x in b])
        swap = ia > ib
        self.lo = np.where(swap, ib, ia); self.hi = np.where(swap, ia, ib)
        self.yy = np.where(swap, 1 - y, y)
        uniq, self.e = np.unique(self.lo * n + self.hi, return_inverse=True)
        self.el = np.stack([uniq // n, uniq % n], 1); E = self.E = len(self.el)
        self.tris = post_triangles(n, self.el)
        pos = {(int(p), int(q)): k for k, (p, q) in enumerate(self.el)}
        self.pos = pos
        self.T = np.array([[pos[t[0], t[1]], pos[t[1], t[2]], pos[t[0], t[2]]] for t in self.tris], dtype=int).reshape(-1, 3)
        self.workers, self.wv = np.unique(np.asarray(w, str), return_inverse=True); W = self.W = len(self.workers)
        V = self.V = len(self.e)
        self.N = np.zeros((W, E)); np.add.at(self.N, (self.wv, self.e), 1.)
        self.MW = np.zeros((V, W * E)); self.MW[np.arange(V), self.wv * E + self.e] = 1.
        self.Nt = self.N.sum(0)
        e1, e2, e3 = self.T.T
        nw = (self.N[:, e1] * self.N[:, e2] * self.N[:, e3]).sum(0)
        nall = self.Nt[e1] * self.Nt[e2] * self.Nt[e3]
        self.n_w, self.n_m = nw, nall - nw
        self.both = (nw > 0) & (self.n_m > 0)
        self.mixed_any = self.n_m > 0

    def triple_stats(self, ys):
        """ys: (R, V) outcomes for the lower-index item. Returns per-rep sums over
        paired triangles of within and mixed cycle rates, the mixed rate sum over
        all mixed triangles, and the count of strict-majority cyclic triangles."""
        R = ys.shape[0]; W, E = self.W, self.E
        A = (ys @ self.MW).reshape(R, W, E); N = self.N[None]
        e1, e2, e3 = self.T.T
        At = A.sum(1); Nt = self.Nt[None]
        cyc_all = At[:, e1] * At[:, e2] * (Nt[:, e3] - At[:, e3]) + (Nt[:, e1] - At[:, e1]) * (Nt[:, e2] - At[:, e2]) * At[:, e3]
        cyc_w = (A[:, :, e1] * A[:, :, e2] * (N[:, :, e3] - A[:, :, e3])
                 + (N[:, :, e1] - A[:, :, e1]) * (N[:, :, e2] - A[:, :, e2]) * A[:, :, e3]).sum(1)
        cyc_m = cyc_all - cyc_w
        b = self.both; m = self.mixed_any
        within = (cyc_w[:, b] / self.n_w[b]).sum(1)
        mixed = (cyc_m[:, b] / self.n_m[b]).sum(1)
        mixed_all = (cyc_m[:, m] / self.n_m[m]).sum(1)
        ph = At / Nt
        p1, p2, p3 = ph[:, e1], ph[:, e2], ph[:, e3]
        maj = (((p1 > .5) & (p2 > .5) & (p3 < .5)) | ((p1 < .5) & (p2 < .5) & (p3 > .5))).sum(1)
        return within, mixed, mixed_all, maj

    def rum(self, s, rng, R):
        U = s[None, None, :] + rng.gumbel(size=(R, self.W, self.n))
        return (U[:, self.wv, self.lo] > U[:, self.wv, self.hi]).astype(float)

    def ind(self, s, rng, R):
        p = expit(s[self.lo] - s[self.hi])
        return (rng.random((R, self.V)) < p[None]).astype(float)


def debiased_gain(P, s_hat, lam, rng, B, R2):
    """Parametric double bootstrap under RUM(s_hat): simulate data, refit s,
    recompute the raw gain against the refit RUM null. Its mean is the bias of
    the raw gain under the null (the per-post fit overfits sparse votes and makes
    the null too decisive). Returns the mean simulated gain (rate-sum units)."""
    g = np.empty(B)
    tot = P.Nt
    for k in range(B):
        ysim = P.rum(s_hat, rng, 1)
        w_b = np.bincount(P.e, weights=ysim[0], minlength=P.E)
        s_b = ridge_bt(P.n, P.el[:, 0], P.el[:, 1], w_b, tot, lam)
        ow, om, _, _ = P.triple_stats(ysim)
        nw, nm, _, _ = P.triple_stats(P.rum(s_b, rng, R2))
        g[k] = (om[0] - nm.mean()) - (ow[0] - nw.mean())
    return float(g.mean()), float(g.std(ddof=1) / np.sqrt(B))


def analyze(post, lams=(0.1, 0.01), R=1000, seed=0, B=200, R2=100):
    P = Post(post)
    rng = np.random.default_rng(seed)
    if len(P.tris) == 0:
        wins = np.bincount(P.e, weights=P.yy, minlength=P.E); ph = wins / P.Nt; k = ph != .5
        src = np.where(ph > .5, P.el[:, 0], P.el[:, 1])[k]; dst = np.where(ph > .5, P.el[:, 1], P.el[:, 0])[k]
        return {'items': P.n, 'edges': P.E, 'votes': P.V, 'workers': P.W, 'triangles': 0,
                'complete': P.E == P.n * (P.n - 1) // 2, 'winner_status': 'incomplete',
                **digraph_flags(P.n, src, dst)}
    obs = [float(x[0]) for x in P.triple_stats(P.yy[None])]
    wins = np.bincount(P.e, weights=P.yy, minlength=P.E); tot = P.Nt
    out = {'items': P.n, 'edges': P.E, 'votes': P.V, 'workers': P.W, 'triangles': len(P.tris),
           'paired_triangles': int(P.both.sum()), 'mixed_triangles': int(P.mixed_any.sum()),
           'votes_per_edge_mean': float(tot.mean()),
           'obs_within': obs[0], 'obs_mixed': obs[1], 'obs_mixed_all': obs[2], 'obs_majority_cyclic': obs[3]}
    nulls = {'rum0': (P.rum, np.zeros(P.n))}
    for lam in lams:
        s = ridge_bt(P.n, P.el[:, 0], P.el[:, 1], wins, tot, lam)
        nulls[f'rum_l{lam}'] = (P.rum, s); nulls[f'ind_l{lam}'] = (P.ind, s)
        out[f'bt_spread_l{lam}'] = float(s.max() - s.min())
        if P.both.any() and B > 0:
            out[f'rum_l{lam}_gain_bias'], out[f'rum_l{lam}_gain_bias_mcse'] = debiased_gain(P, s, lam, rng, B, R2)
        else:
            out[f'rum_l{lam}_gain_bias'] = 0.; out[f'rum_l{lam}_gain_bias_mcse'] = 0.
    for name, (fn, s) in nulls.items():
        st = P.triple_stats(fn(s, rng, R))
        for key, v in zip(['within', 'mixed', 'mixed_all', 'majority_cyclic'], st):
            out[f'{name}_{key}'] = float(v.mean())
        out[f'{name}_majority_cyclic_ge_obs'] = float(np.mean(st[3] >= obs[3]))
    # q0039 flags on the observed strict-majority digraph (ties dropped).
    ph = wins / tot
    src = np.where(ph > .5, P.el[:, 0], P.el[:, 1])[ph != .5]; dst = np.where(ph > .5, P.el[:, 1], P.el[:, 0])[ph != .5]
    out.update(digraph_flags(P.n, src, dst))
    out['complete'] = P.E == P.n * (P.n - 1) // 2
    if out['complete']:
        M = np.full((P.n, P.n), .5)
        for (p, q), k in P.pos.items(): M[p, q] = ph[k]; M[q, p] = 1 - ph[k]
        ms = matrix_stats(M)
        out['winner_status'] = ms['winner_status']
        out.update({'m_' + k: v for k, v in ms.items() if k not in ('winner_status', 'any_cycle', 'top_cycle')})
    else:
        out['winner_status'] = 'incomplete'
    # Split-half selection check (q0030): halves of the votes, seeded.
    half = rng.random(P.V) < .5
    for tag, mask in [('A', half), ('B', ~half)]:
        tA = np.bincount(P.e[mask], minlength=P.E); wA = np.bincount(P.e[mask], weights=P.yy[mask], minlength=P.E)
        ok = tA > 0; phA = np.divide(wA, tA, out=np.full(P.E, .5), where=ok)
        keep = ok & (phA != .5)
        sA = np.where(phA > .5, P.el[:, 0], P.el[:, 1])[keep]; dA = np.where(phA > .5, P.el[:, 1], P.el[:, 0])[keep]
        out[f'half{tag}_any_cycle'] = digraph_flags(P.n, sA, dA)['any_cycle']
    return out


def job(args):
    from .stats import post_paired
    post, seed, R, B = args
    out = analyze(post, R=R, seed=seed, B=B)
    if out is not None and out['triangles'] > 0:
        pp = post_paired(post)
        for k in ['same_batch_triangles', 'same_batch_rate_sum_all', 'cross_batch_triangles', 'cross_batch_rate_sum_all',
                  'xb_paired_triangles', 'xb_same_rate_sum', 'xb_cross_rate_sum', 'xm_paired_triangles',
                  'xm_cross_rate_sum', 'xm_mixed_rate_sum']:
            out[k] = pp[k]
    return out
