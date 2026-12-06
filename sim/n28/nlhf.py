"""n28 (E5): published Nash-learning (NLHF) algorithms in tabular form, batched over (tau, start, step) rows.

Notation: A = P - 1/2 (skew), reference mu = uniform (log mu = 0 up to a constant), logits theta (rows), pi = softmax(theta).
Oracle g(q) = A q, i.e. (P(y > q) - 1/2)_y. Exact oracle: one evaluation = one call. Sampled oracle: each evaluation draws
k opponents y' ~ q for every y and one Bernoulli(P[y, y']) label per draw, n*k pair queries per evaluation.
Every method gets the same oracle budget Q evaluations (so the two-evaluation extragradient gets Q/2 iterations).

  plain    on-policy online IPO / KL-regularized multiplicative weights (magnetic mirror descent):
           theta <- (1 - eta tau) theta + eta g(pi)                                     (our on-policy baseline, no fix)
  nashmd   Nash-MD (Munos et al. 2024): q = softmax((1 - eta tau) theta) (geometric mixture with mu, beta = eta tau);
           theta <- log q + eta g(q). Paper step: eta = log T / (tau T) (the constant step of their Thm 1 bound for horizon T).
  nashema  Nash-EMA (Munos et al. 2024, sec. 7): the opponent is an EMA of the online logits, theta_bar <- (1-b) theta_bar + b theta;
           theta <- (1 - eta tau) theta + eta g(softmax(theta_bar)). The paper gives no tabular step: grid only.
  egpo     extragradient EGPO (Zhou, Fazel, Du 2025, eqs. 2-3 exact form): theta_h = (1 - eta tau) theta + eta g(pi);
           theta <- (1 - eta tau) theta + eta g(softmax(theta_h)). Paper step (Thm 1): eta = 1/(tau + 3). 2 evaluations/iter.
  omwu     optimistic MWU on the UNREGULARIZED game (arXiv 2512.24818, sec. 3.3): pi_t prop. to pihat_t exp(eta g(pi_{t-1}));
           pihat_{t+1} prop. to pihat_t exp(eta g(pi_t)). Paper condition eta L < 1/2 with L = max|A|; paper step eta = 1/(4L).
           Target: the maximal lottery (tau plays no role; each tau row is a repeat and only one is kept).
  omwu_reg regularized optimistic MWU (Cen, Wei, Chi 2021), as in n15/n16h: xb <- (1 - eta tau) x + eta g(pb);
           x <- (1 - eta tau) x + eta g(pb+). Paper step 1/(2 tau + 4 max|A|).
  comal    COMAL (Liu et al. 2024, Alg. 1-2): prox-point outer loop, pi_ref <- current policy every K inner steps; inner
           mirror descent on J_tau(., ., pi_ref): theta <- (1 - eta tau) theta + eta tau theta_ref + eta g(pi). Paper step
           (Thm 2): eta = tau / (tau^2 + 1/2). Target: the maximal lottery (unregularized Nash), tau is the prox strength.
  fpavg    our 1/t past-policy averaging with the exact IPO signal (n15 avg_harm): m <- (1 - 1/(t+2)) m + 1/(t+2) BR(m),
           BR(m) = softmax(g(m)/tau); scored by m (the averaged policy). Target p_tau*.
"""
import math

import numpy as np
from scipy.special import logsumexp, softmax

TARGET_ML = ('omwu', 'comal')
EVALS = dict(plain=1, nashmd=1, nashema=1, egpo=2, omwu=1, omwu_reg=1, comal=1, fpavg=1)
AMP_STAT = 1e-9     # last-20% amplitude below which the last iterate is stationary (converged)
AMP_OSC = 1e-3
STARVE = 1e-6
HIT = 1e-6


def configs(method, tau, Amax, T):
    """List of (params dict, is_paper_step) for one tau. T = iterations for this method."""
    if method == 'plain':
        return [(dict(eta=float(e)), False) for e in np.logspace(-2, 1, 7) if e * tau < 1]
    if method == 'nashmd':
        g = [(dict(eta=float(b / tau)), False) for b in np.logspace(-3, math.log10(.9), 7)]
        return g + [(dict(eta=math.log(T) / (tau * T)), True)]
    if method == 'nashema':
        return [(dict(eta=float(e), b=b), False) for e in np.logspace(-2, 1, 4) if e * tau < 1 for b in (.01, .1)]
    if method == 'egpo':
        return [(dict(eta=float(e)), False) for e in np.logspace(-2, 1, 7) if e * tau < 1] + [(dict(eta=1. / (tau + 3.)), True)]
    if method == 'omwu':
        return [(dict(eta=float(e)), False) for e in np.logspace(-2, 1, 7)] + [(dict(eta=1. / (4 * Amax)), True)]
    if method == 'omwu_reg':
        return [(dict(eta=float(e)), False) for e in np.logspace(-2, 1, 7) if e * tau < 1] + [(dict(eta=1. / (2 * tau + 4 * Amax)), True)]
    if method == 'comal':
        ep = tau / (tau * tau + .5)
        out = [(dict(eta=ep, K=K), K == 100) for K in (10, 100, 1000)]
        return out + [(dict(eta=float(e), K=K), False) for e in (.3, 1., 3.) if e * tau < 1 for K in (10, 100, 1000)]
    if method == 'fpavg':
        return [(dict(), True)]
    raise KeyError(method)


class Oracle:
    def __init__(self, P, sampled=False, k=32, seed=0):
        self.P = np.asarray(P, float); self.A = self.P - .5; self.n = len(P)
        self.sampled = sampled; self.k = k; self.rng = np.random.default_rng(seed); self.calls = 0

    def __call__(self, Q):
        """Q: (B, n) opponent distributions. Returns (B, n) estimates of (A q)_y."""
        B, n = Q.shape
        if not self.sampled:
            self.calls += B
            return Q @ self.A.T
        cdf = np.cumsum(Q, 1); cdf[:, -1] = 1. + 1e-12
        off = np.arange(B, dtype=float)[:, None] * 2.
        u = self.rng.random((B, n, self.k)) + off[:, :, None]
        opp = np.searchsorted((cdf + off).ravel(), u.ravel(), side='right').reshape(B, n, self.k) - np.arange(B)[:, None, None] * n
        opp = np.clip(opp, 0, n - 1)                                     # (B, n, k) opponent indices
        prob = self.P[np.arange(n)[None, :, None], opp]                  # P[y, y']
        wins = (self.rng.random((B, n, self.k)) < prob).mean(-1)
        self.calls += B * n * self.k
        return wins - .5


def _sm(x):
    return softmax(x, axis=1)


def _logsm(x):
    return x - logsumexp(x, axis=1, keepdims=True)


def run(method, P, rows, Q, target, support, sampled=False, k=32, seed=0, n_check=160):
    """Iterate one method on a batch of rows.
    rows: list of dicts with tau, theta0 (n,), params. target: (B, n) target policy per row. support: (B, n) bool.
    Q: oracle evaluations. Returns per-row arrays."""
    P = np.asarray(P, float); n = len(P); B = len(rows)
    orc = Oracle(P, sampled, k, seed)
    T = max(1, int(Q // EVALS[method]))
    tau = np.array([r['tau'] for r in rows])[:, None]
    eta = np.array([r['params'].get('eta', 0.) for r in rows])[:, None]
    th = np.array([r['theta0'] for r in rows], float); th -= th.mean(1, keepdims=True)
    if method == 'nashema':
        b = np.array([r['params']['b'] for r in rows])[:, None]; thb = th.copy()
    if method == 'omwu':
        that = th.copy(); gprev = orc(_sm(th))
    if method == 'omwu_reg':
        xb = th.copy(); gb = orc(_sm(xb))
    if method == 'comal':
        K = np.array([r['params']['K'] for r in rows]); thref = th.copy()
    if method == 'fpavg':
        m = _sm(th)
    checks = sorted(set(np.unique(np.geomspace(1, T, n_check).astype(int)).tolist() + [T]))
    ck = {c: i for i, c in enumerate(checks)}
    trace = np.zeros((len(checks), B, n)); dist = np.zeros((len(checks), B))
    t_tail = int(.8 * T)
    lo = np.full((B, n), np.inf); hi = np.full((B, n), -np.inf)
    first_hit = np.full(B, -1, dtype=np.int64)
    minsupp_tail = np.full(B, np.inf)
    blew = np.zeros(B, bool)
    for t in range(1, T + 1):
        if method == 'plain':
            th = (1 - eta * tau) * th + eta * orc(_sm(th)); pol = None
        elif method == 'nashmd':
            lq = _logsm((1 - eta * tau) * th); q = np.exp(lq)
            th = lq + eta * orc(q); pol = None
        elif method == 'nashema':
            th = (1 - eta * tau) * th + eta * orc(_sm(thb)); thb = (1 - b) * thb + b * th; pol = None
        elif method == 'egpo':
            g = orc(_sm(th)); thh = (1 - eta * tau) * th + eta * g
            th = (1 - eta * tau) * th + eta * orc(_sm(thh)); pol = None
        elif method == 'omwu':
            th = that + eta * gprev; gnew = orc(_sm(th)); that = that + eta * gnew; gprev = gnew
            that -= that.max(1, keepdims=True); pol = None
        elif method == 'omwu_reg':
            xb = (1 - eta * tau) * th + eta * gb; gb = orc(_sm(xb)); th = (1 - eta * tau) * th + eta * gb; pol = None
        elif method == 'comal':
            th = (1 - eta * tau) * th + eta * tau * thref + eta * orc(_sm(th))
            upd = (t % K) == 0
            if upd.any(): thref[upd] = th[upd]
            pol = None
        elif method == 'fpavg':
            br = _sm(orc(m) / tau); s = 1. / (t + 1.); m = (1 - s) * m + s * br; pol = m
        th = th - th.max(1, keepdims=True) if method != 'fpavg' else th
        p = pol if pol is not None else _sm(th)
        bad = ~np.isfinite(p).all(1)
        if bad.any():
            blew |= bad; p = np.where(bad[:, None], np.full_like(p, 1. / n), p)
            if method != 'fpavg': th = np.where(bad[:, None], 0., th)
        d = np.abs(p - target).sum(1)
        newhit = (first_hit < 0) & (d < HIT)
        first_hit[newhit] = t
        if t >= t_tail:
            lo = np.minimum(lo, p); hi = np.maximum(hi, p)
            minsupp_tail = np.minimum(minsupp_tail, np.where(support, p, np.inf).min(1))
        if t in ck:
            trace[ck[t]] = p; dist[ck[t]] = d
    amp = (hi - lo).max(1)
    cks = np.array(checks)
    out = dict(T=T, evals_per_iter=EVALS[method], oracle_calls_total=orc.calls // max(B, 1),
               p_end=p, amp=amp, d_end=dist[-1], first_hit_iter=first_hit, blew_up=blew,
               min_supported_tail=minsupp_tail, checks=cks, dist=dist, trace=trace)
    # Pre-declared power-law certificate (C4 analogue): d fell >= 100x from T/100 to T with no regrowth over the last decade.
    i100 = int(np.searchsorted(cks, max(1, T // 100))); i10 = int(np.searchsorted(cks, max(1, T // 10)))
    fell = dist[-1] <= dist[min(i100, len(cks) - 1)] / 100.
    noregrow = dist[i10:].max(0) <= 1.5 * dist[min(i10, len(cks) - 1)]
    out['powerlaw_cert'] = fell & noregrow & (T >= 1000)
    return out


def fates(res, sampled=False):
    """Fate per row. Exact oracle: converged = stationary last iterate (amp < 1e-9) or d_end < 1e-6 or power-law
    certificate; oscillating = amp > 1e-3; lock_in = a target-supported response starved (< 1e-6) with a quiet tail;
    else slow (unresolved). Sampled oracle: there is no exact stationarity; 'near' = l1 to target < 0.05 at the end."""
    amp = res['amp']; d = res['d_end']; out = []
    for i in range(len(amp)):
        if res['blew_up'][i]: out.append('error'); continue
        if sampled:
            out.append('near' if d[i] < .05 else ('oscillating' if amp[i] > .05 else 'far')); continue
        if amp[i] < AMP_STAT or d[i] < HIT or res['powerlaw_cert'][i]: out.append('converged')
        elif amp[i] > AMP_OSC: out.append('oscillating')
        elif res['min_supported_tail'][i] < STARVE: out.append('lock_in')
        else: out.append('slow')
    return out


def etau_rows(A, Pm, tau):
    """E_tau(p) per row (uniform reference): tau logsumexp(A p / tau - log n) + tau KL(p || uniform)."""
    n = A.shape[0]; tau = np.asarray(tau, float).reshape(-1)[:, None]
    g = Pm @ A.T
    pc = np.clip(Pm, 1e-300, None)
    return tau[:, 0] * (logsumexp(g / tau, axis=1) - math.log(n)) + tau[:, 0] * (pc * (np.log(pc) + math.log(n))).sum(1)
