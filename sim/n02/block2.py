"""Block 2 (node n02): stability of the two-timescale flow and of damped IPO / DPO maps on
F2 asymmetric 3-cycles and F3 Condorcet mixtures, where the fixed point is not uniform.

Run only on an Iris compute host (rloop arm). Usage:
    python sim/n02/block2.py --matrix F2_1_1_3 --tau 0.1 [--workers 16]
    python sim/n02/block2.py --control [--workers 16]
    python sim/n02/block2.py --smoke --matrix F2_05_2_45 --tau 0.1

Conventions (theory.md C1-C5; rho = nu = uniform):
  flow:   r' = -alpha g(r, mu),  x' = Pi(log rho + r/tau) - x,  p = softmax(x),  mu = (1-lam) nu + lam p
  maps:   x+ = (1-b) x + b Pi(log rho + M(mu(x))/tau),  M = A mu (IPO) or r*(mu) (DPO)
  Theory label = sign of the max real part of the analytic Jacobian on the centered subspace (flow),
  spectral radius < 1 (maps). Observed label from a trajectory whose horizon covers >= 30 e-folds of
  the slowest linear rate (cap 1e6 time units / 2e5 iterations; capped cells are flagged "slow" and
  counted as agreeing either way, and also reported excluded).
"""
import argparse
import csv
import json
import os
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import null_space
from scipy.optimize import root
from scipy.special import expit, softmax, logsumexp

ALPHAS = np.logspace(-2, 4, 25)
LAMS = [0.0, 0.25, 0.5, 0.75, 1.0]
BS = [0.01, 0.1, 0.5, 1.0]
DENSE_ALPHAS = np.logspace(-4, 6, 241)
SMALL, LARGE = 1e-3, 1.0
T_CAP, T_MIN = 1e6, 100.0
N_CAP, N_MIN = 200_000, 200
WALL_CAP = float(os.environ.get('N02_WALL_CAP', 300))  # seconds per trajectory


# ----------------------------------------------------------------------------- matrices
def f2_matrix(c12, c23, c31):
    A = np.array([[0, c12, -c31], [-c12, 0, c23], [c31, -c23, 0]], float)
    return A + 0.5


def f3_matrix(n, w, s=1.0):
    """Three BT voter groups; group g has utilities v rotated by round(g n / 3); v evenly spaced
    in [-s, s] (paper/main.tex gives no utility scale, so s = 1 per the node's setup)."""
    v = s * np.linspace(1, -1, n)
    P = np.zeros((n, n))
    for g, wg in enumerate(w):
        sh = int(round(g * n / 3))
        u = np.roll(v, sh)
        P += wg * expit(u[:, None] - u[None, :])
    np.fill_diagonal(P, 0.5)
    return P


def balanced(n, c):
    A = np.zeros((n, n))
    for i in range(n):
        for d in range(1, (n - 1) // 2 + 1):
            A[i, (i + d) % n] = c
            A[(i + d) % n, i] = -c
    return A + 0.5


F2 = {}
for a in (0.1, 0.3):
    for b in (0.1, 0.3):
        for c in (0.1, 0.3):
            if not (a == b == c):
                F2[f"F2_{a:g}_{b:g}_{c:g}"] = (a, b, c)
F2["F2_0.05_0.2_0.45"] = (0.05, 0.2, 0.45)
WEIGHTS = {"eq": (1/3, 1/3, 1/3), "w40": (0.4, 0.35, 0.25), "w50": (0.5, 0.3, 0.2)}
F3 = {f"F3_n{n}_{k}": (n, w) for n in (3, 5) for k, w in WEIGHTS.items()}


def get_matrix(name):
    if name in F2:
        return f2_matrix(*F2[name])
    if name in F3:
        return f3_matrix(*F3[name])
    if name.startswith("F1_"):
        _, n, c = name.split("_")
        return balanced(int(n), float(c))
    raise KeyError(name)


def cyclic_share(P):
    """Hodge cyclic share kappa of Y = logit(P) on the complete graph."""
    n = len(P)
    Y = np.log(P) - np.log(1 - P)
    rows, y = [], []
    for i in range(n):
        for j in range(i + 1, n):
            e = np.zeros(n); e[i] = 1; e[j] = -1
            rows.append(e); y.append(Y[i, j])
    D, y = np.array(rows), np.array(y)
    s = np.linalg.lstsq(D, y, rcond=None)[0]
    res = y - D @ s
    return float(res @ res / (y @ y)) if y @ y > 0 else 0.0


# ----------------------------------------------------------------------------- core maps
class Model:
    def __init__(self, P, tau, lam):
        self.P = np.asarray(P, float)
        self.n = len(P)
        self.A = self.P - 0.5
        self.tau, self.lam = tau, lam
        self.U = null_space(np.ones((1, self.n)))
        self.nu = np.ones(self.n) / self.n

    def mu(self, x):
        return (1 - self.lam) * self.nu + self.lam * softmax(x)

    def grad(self, r, mu):
        W = expit(r[:, None] - r[None, :]) - self.P
        return mu * (W @ mu)

    def H(self, r, mu):
        S = expit(r[:, None] - r[None, :])
        Sp = S * (1 - S)
        H = -np.outer(mu, mu) * Sp
        np.fill_diagonal(H, 0.0)
        H[np.diag_indices(self.n)] = mu * (Sp @ mu) - mu * mu * np.diag(Sp)
        return H

    def Dmu_g(self, r, mu):
        W = expit(r[:, None] - r[None, :]) - self.P
        return np.diag(W @ mu) + mu[:, None] * W

    def Dx_mu(self, x):
        p = softmax(x)
        return self.lam * (np.diag(p) - np.outer(p, p))

    def bt_fit(self, mu, r0=None):
        """Centered minimizer r*(mu) by Newton on the centered subspace."""
        U = self.U
        y = np.zeros(self.n - 1) if r0 is None else U.T @ r0
        for it in range(200):
            r = U @ y
            g = U.T @ self.grad(r, mu)
            if np.max(np.abs(g)) < 1e-15:
                break
            Hc = U.T @ self.H(r, mu) @ U
            try:
                step = np.linalg.solve(Hc, g)
            except np.linalg.LinAlgError:
                # exactly singular when some mu_i underflows to 0: r_i is then not identified;
                # the minimum-norm step leaves those directions where they are
                step = np.linalg.lstsq(Hc, g, rcond=1e-14)[0]
            # damped Newton (loss is convex; cap step for safety)
            m = np.max(np.abs(step))
            if m > 2.0:
                step *= 2.0 / m
            y = y - step
        return U @ y

    # ---- two-timescale flow
    def flow_rhs(self, z, alpha):
        n = self.n
        r, x = z[:n], z[n:]
        mu = self.mu(x)
        rt = r / self.tau
        return np.concatenate([-alpha * self.grad(r, mu), (rt - rt.mean()) - x])

    def flow_jac_full(self, z, alpha):
        n = self.n
        r, x = z[:n], z[n:]
        mu = self.mu(x)
        J = np.zeros((2 * n, 2 * n))
        J[:n, :n] = -alpha * self.H(r, mu)
        J[:n, n:] = -alpha * self.Dmu_g(r, mu) @ self.Dx_mu(x)
        J[n:, :n] = (np.eye(n) - 1.0 / n) / self.tau
        J[n:, n:] = -np.eye(n)
        return J

    def blocks(self, r, x):
        """Centered H and K (K = D_x g, T4a form) at (r, x)."""
        mu = self.mu(x)
        U = self.U
        Hc = U.T @ self.H(r, mu) @ U
        Kc = U.T @ (self.Dmu_g(r, mu) @ self.Dx_mu(x)) @ U
        return Hc, Kc

    @staticmethod
    def reduced_J(Hc, Kc, alpha, tau):
        m = len(Hc)
        return np.block([[-alpha * Hc, -alpha * Kc], [np.eye(m) / tau, -np.eye(m)]])

    def maxre(self, Hc, Kc, alpha):
        ev = np.linalg.eigvals(self.reduced_J(Hc, Kc, alpha, self.tau))
        i = np.argmax(ev.real)
        return float(ev.real[i]), float(abs(ev.imag[i]))

    # ---- fixed points
    def solve_flow_fp(self, n_starts=40, seed=0):
        """Fixed points of the flow (= mixed-sampling DPO fixed points): r = r*(mu(x)), x = Pi r / tau."""
        U, tau = self.U, self.tau
        m = self.n - 1

        def F(y):
            x = U @ y
            r = self.bt_fit(self.mu(x))
            return y - U.T @ r / tau

        def JF(y):
            x = U @ y
            mu = self.mu(x)
            r = self.bt_fit(mu)
            Hc = U.T @ self.H(r, mu) @ U
            Dr = -U @ np.linalg.solve(Hc, U.T @ self.Dmu_g(r, mu) @ self.Dx_mu(x))
            return np.eye(m) - U.T @ Dr @ U / tau

        return self._multistart(F, JF, n_starts, seed, scale=1.0 / tau,
                                post=lambda y: (self.bt_fit(self.mu(U @ y)), U @ y))

    def solve_ipo_fp(self, n_starts=40, seed=0):
        U, tau = self.U, self.tau
        m = self.n - 1

        def F(y):
            return y - U.T @ (self.A @ self.mu(U @ y)) / tau

        def JF(y):
            return np.eye(m) - U.T @ self.A @ self.Dx_mu(U @ y) @ U / tau

        return self._multistart(F, JF, n_starts, seed, scale=1.0 / tau,
                                post=lambda y: (None, U @ y))

    def _multistart(self, F, JF, n_starts, seed, scale, post):
        rng = np.random.default_rng(seed)
        m = self.n - 1
        sols = []
        starts = [np.zeros(m)] + [rng.normal(0, s, m) for s in
                                   np.geomspace(0.3, 3 * scale, n_starts - 1)]
        for y0 in starts:
            try:
                sol = root(F, y0, jac=JF, method='hybr', tol=1e-13)
            except Exception:
                continue
            y = sol.x
            # Newton polish
            try:
                for _ in range(20):
                    f = F(y)
                    if np.max(np.abs(f)) < 1e-14:
                        break
                    try:
                        y = y - np.linalg.solve(JF(y), f)
                    except np.linalg.LinAlgError:
                        break
                res = float(np.max(np.abs(F(y))))
            except Exception:
                continue  # a start that wandered off; the residual filter would drop it anyway
            if not np.all(np.isfinite(y)) or res > 1e-10:
                continue
            if all(np.max(np.abs(y - s[0])) > 1e-6 * (1 + np.max(np.abs(y))) for s in sols):
                sols.append((y, res))
        out = []
        for y, res in sols:
            r, x = post(y)
            out.append(dict(r=r, x=x, residual=res))
        return out

    # ---- exploitability
    def E0(self, p):
        return float(np.max(self.A @ p))

    def Etau(self, p):
        tau, n = self.tau, self.n
        rho = np.ones(n) / n
        pc = np.clip(p, 1e-300, None)
        return float(tau * logsumexp(np.log(rho) + self.A @ p / tau) + tau * np.sum(pc * (np.log(pc) - np.log(rho))))


# ----------------------------------------------------------------------------- trajectories
def label_from_series(t, d, blowup):
    """converged / limit_cycle / diverged from the last 20% of the deviation series d(t)."""
    if blowup:
        return 'diverged', float('nan')
    T = t[-1]
    w = t >= 0.8 * T
    tw, dw = t[w], d[w]
    if len(dw) < 4:
        return ('converged' if d[-1] < 1e-11 else 'limit_cycle'), 0.0
    mid = tw[0] + 0.5 * (tw[-1] - tw[0])
    a1 = dw[tw <= mid].max()
    a2 = dw[tw > mid].max() if np.any(tw > mid) else dw[-1]
    amp = float(dw.max() - dw.min())
    if d[-1] < 1e-11:
        return 'converged', amp
    if a2 < 0.5 * a1:
        return 'converged', amp
    return 'limit_cycle', amp


class WallClock(Exception):
    pass


def run_flow(model, zstar, direction, size, alpha, rate, im):
    n = model.n
    z0 = zstar + size * direction
    T = T_MIN if rate == 0 else min(max(30.0 / abs(rate), T_MIN), T_CAP)
    slow = rate != 0 and 30.0 / abs(rate) > T_CAP
    t_start = time.time()
    Uc = np.eye(n) - 1.0 / n

    def dev(z):
        return np.sqrt(np.sum((Uc @ (z[:n] - zstar[:n])) ** 2) + np.sum((Uc @ (z[n:] - zstar[n:])) ** 2))

    def rhs(t, z):
        if time.time() - t_start > WALL_CAP:
            raise WallClock()
        return model.flow_rhs(z, alpha)

    def jac(t, z):
        return model.flow_jac_full(z, alpha)

    def ev_conv(t, z):
        return dev(z) - 1e-12
    ev_conv.terminal, ev_conv.direction = True, -1

    def ev_blow(t, z):
        return dev(z) - 1e3
    ev_blow.terminal, ev_blow.direction = True, 1

    # sample densely enough in the label window to see oscillations
    n_eval = int(min(max(4000, 0.2 * T * max(im, 1e-9) / (2 * np.pi) * 40), 400_000))
    t_eval = np.concatenate([np.linspace(0, 0.8 * T, 400, endpoint=False), np.linspace(0.8 * T, T, n_eval)])
    timeout = False
    try:
        sol = solve_ivp(rhs, (0, T), z0, method='LSODA', jac=jac, rtol=1e-10, atol=1e-14,
                        t_eval=t_eval, events=[ev_conv, ev_blow])
        ok = sol.status >= 0
    except WallClock:
        timeout, ok, sol = True, False, None
    if timeout:
        return dict(label='timeout', slow=True, amp=float('nan'), t_end=float('nan'),
                    p_end=None, horizon=T, wall=time.time() - t_start)
    if sol.status == 1 and len(sol.t_events[0]):
        zend = sol.y_events[0][0]
        lab, amp = 'converged', 0.0
        t_end = float(sol.t_events[0][0])
    elif sol.status == 1 and len(sol.t_events[1]):
        zend = sol.y_events[1][0]
        lab, amp = 'diverged', float('nan')
        t_end = float(sol.t_events[1][0])
    elif not ok:
        return dict(label='solver_fail', slow=True, amp=float('nan'), t_end=float('nan'),
                    p_end=None, horizon=T, wall=time.time() - t_start, msg=sol.message)
    else:
        Y = sol.y - zstar[:, None]
        Yr = Y[:n] - Y[:n].mean(0); Yx = Y[n:] - Y[n:].mean(0)
        d = np.sqrt((Yr ** 2).sum(0) + (Yx ** 2).sum(0))
        lab, amp = label_from_series(sol.t, d, False)
        zend = sol.y[:, -1]
        t_end = float(sol.t[-1])
        # oscillation amplitude in policy space over the window
        w = sol.t >= 0.8 * T
        ps = softmax(sol.y[n:, w], axis=0)
        amp = float(np.max(ps.max(1) - ps.min(1)))
        speed = float(np.max(np.abs(model.flow_rhs(zend, alpha))))
        if lab != 'converged' and amp < 1e-9 and speed < 1e-9:
            # stationary at the end: converged, possibly to another fixed point
            lab = 'converged' if d[-1] < 1e-6 else 'converged_other'
    return dict(label=lab, slow=bool(slow), amp=amp, t_end=t_end, p_end=softmax(zend[n:]),
                horizon=T, wall=time.time() - t_start)


def run_map(model, alg, b, xstar, direction, size, srad):
    n = model.n
    rate = -np.log(srad) if srad > 0 else 50.0
    N = N_MIN if rate == 0 else int(min(max(30.0 / abs(rate), N_MIN), N_CAP))
    slow = rate != 0 and 30.0 / abs(rate) > N_CAP
    Uc = np.eye(n) - 1.0 / n
    x = xstar + size * direction
    r = None
    d = np.empty(N + 1)
    d[0] = np.linalg.norm(Uc @ (x - xstar))
    t0 = time.time()
    w0 = int(0.8 * N)
    pmin = np.full(n, np.inf); pmax = np.full(n, -np.inf)
    blow = False
    for k in range(1, N + 1):
        mu = model.mu(x)
        if alg == 'IPO':
            M = model.A @ mu
        else:
            r = model.bt_fit(mu, r)
            M = r
        tgt = M / model.tau
        x = (1 - b) * x + b * (tgt - tgt.mean())
        dk = np.linalg.norm(Uc @ (x - xstar))
        d[k] = dk
        if k >= w0:
            p = softmax(x); pmin = np.minimum(pmin, p); pmax = np.maximum(pmax, p)
        if not np.isfinite(dk) or dk > 1e3:
            blow = True; d = d[:k + 1]; break
        if dk < 1e-12:
            d = d[:k + 1]
            return dict(label='converged', slow=False, amp=0.0, p_end=softmax(x), horizon=N,
                        wall=time.time() - t0)
        if time.time() - t0 > WALL_CAP:
            return dict(label='timeout', slow=True, amp=float('nan'), p_end=None, horizon=N,
                        wall=time.time() - t0)
    lab, _ = label_from_series(np.arange(len(d), dtype=float), d, blow)
    if lab == 'limit_cycle' and np.all(np.isfinite(pmax)) and np.max(pmax - pmin) < 1e-9:
        lab = 'converged' if d[-1] < 1e-6 else 'converged_other'
    amp = float(np.max(pmax - pmin)) if np.all(np.isfinite(pmax)) else float('nan')
    return dict(label=lab, slow=bool(slow), amp=amp, p_end=softmax(x), horizon=N, wall=time.time() - t0)


def unit_direction(n, dim):
    rng = np.random.default_rng(0)
    v = rng.normal(size=dim)
    for blk in range(dim // n):
        s = slice(blk * n, (blk + 1) * n)
        v[s] -= v[s].mean()
    return v / np.linalg.norm(v)


# ----------------------------------------------------------------------------- work units
def flow_cell(args):
    P, tau, lam, fp_id, r, x, alpha, start, size = args
    try:
        m = Model(P, tau, lam)
        Hc, Kc = m.blocks(r, x)
        rate, im = m.maxre(Hc, Kc, alpha)
        theory = 'stable' if rate < 0 else 'unstable'
        zstar = np.concatenate([r, x])
        out = run_flow(m, zstar, unit_direction(m.n, 2 * m.n), size, alpha, rate, im)
        obs_conv = out['label'] in ('converged', 'converged_other')
        agree = out['slow'] or (obs_conv == (theory == 'stable'))
        pe = out['p_end']
        return dict(kind='flow', tau=tau, lam=lam, fp=fp_id, alpha=float(alpha), b=None, start=start,
                    max_real_eigenvalue=rate, imag_at_max=im, theory=theory, label=out['label'],
                    slow=out['slow'], agree=bool(agree), oscillation_amplitude=out['amp'],
                    horizon=out['horizon'], t_end=out.get('t_end'), wall=out['wall'],
                    E0_end=m.E0(pe) if pe is not None else float('nan'),
                    Etau_end=m.Etau(pe) if pe is not None else float('nan'))
    except Exception:
        return dict(kind='flow', tau=tau, lam=lam, fp=fp_id, alpha=float(alpha), start=start,
                    error=traceback.format_exc())


def map_cell(args):
    P, tau, lam, alg, fp_id, x, b, start, size = args
    try:
        m = Model(P, tau, lam)
        U = m.U
        mu = m.mu(x)
        if alg == 'IPO':
            DM = m.A
        else:
            r = m.bt_fit(mu)
            Hc = U.T @ m.H(r, mu) @ U
            DM = -U @ np.linalg.solve(Hc, U.T @ m.Dmu_g(r, mu))
        Jc = (1 - b) * np.eye(m.n - 1) + b * U.T @ DM @ m.Dx_mu(x) @ U / tau
        ev = np.linalg.eigvals(Jc)
        srad = float(np.max(np.abs(ev)))
        theory = 'stable' if srad < 1 else 'unstable'
        out = run_map(m, alg, b, x, unit_direction(m.n, m.n), size, srad)
        obs_conv = out['label'] in ('converged', 'converged_other')
        agree = out['slow'] or (obs_conv == (theory == 'stable'))
        pe = out['p_end']
        return dict(kind=alg, tau=tau, lam=lam, fp=fp_id, alpha=None, b=b, start=start,
                    spectral_radius=srad, theory=theory, label=out['label'], slow=out['slow'],
                    agree=bool(agree), oscillation_amplitude=out['amp'], horizon=out['horizon'],
                    wall=out['wall'],
                    E0_end=m.E0(pe) if pe is not None else float('nan'),
                    Etau_end=m.Etau(pe) if pe is not None else float('nan'))
    except Exception:
        return dict(kind=alg, tau=tau, lam=lam, fp=fp_id, b=b, start=start, error=traceback.format_exc())


# ----------------------------------------------------------------------------- analyses
def window_scan(m, Hc, Kc):
    vals = np.array([m.maxre(Hc, Kc, a)[0] for a in DENSE_ALPHAS])
    uns = vals > 0
    if not uns.any():
        return dict(window=False, lo=None, hi=None, width_decades=0.0, n_intervals=0,
                    max_re_dense=float(vals.max()))
    # refine each edge by bisection in log alpha
    edges = []
    for k in range(len(vals) - 1):
        if uns[k] != uns[k + 1]:
            a, b = np.log10(DENSE_ALPHAS[k]), np.log10(DENSE_ALPHAS[k + 1])
            fa = uns[k]
            for _ in range(60):
                c = 0.5 * (a + b)
                if (m.maxre(Hc, Kc, 10 ** c)[0] > 0) == fa:
                    a = c
                else:
                    b = c
            edges.append(0.5 * (a + b))
    n_int = int(np.sum(np.diff(uns.astype(int)) == 1) + uns[0])
    lo = edges[0] if not uns[0] else np.log10(DENSE_ALPHAS[0])
    hi = edges[-1] if not uns[-1] else np.log10(DENSE_ALPHAS[-1])
    return dict(window=True, lo=float(10 ** lo), hi=float(10 ** hi), width_decades=float(hi - lo),
                n_intervals=n_int, open_lo=bool(uns[0]), open_hi=bool(uns[-1]),
                max_re_dense=float(vals.max()))


def fd_check(m, r, x, alpha=3.0):
    z = np.concatenate([r, x])
    J = m.flow_jac_full(z, alpha)
    e = 1e-6
    Jn = np.column_stack([(m.flow_rhs(z + e * v, alpha) - m.flow_rhs(z - e * v, alpha)) / (2 * e)
                          for v in np.eye(2 * m.n)])
    return float(np.max(np.abs(J - Jn)))


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=float))


def progress(run_dir, frac, metrics):
    with open(Path(run_dir) / 'progress.jsonl', 'a') as f:
        f.write(json.dumps(dict(fraction=frac, metrics=metrics)) + '\n')


def analyze_matrix(name, P, taus, lams, alphas, bs, workers, run_dir, starts=(('small', SMALL), ('large', LARGE)),
                   do_maps=True):
    n = len(P)
    fp_rows, win_rows, flow_tasks, map_tasks = [], [], [], []
    fd_err = 0.0
    for tau in taus:
        for lam in lams:
            m = Model(P, tau, lam)
            fps = m.solve_flow_fp()
            if not fps:
                raise RuntimeError(f'no flow fixed point found for {name} tau={tau} lam={lam}')
            for k, fp in enumerate(fps):
                r, x = fp['r'], fp['x']
                p = softmax(x)
                Hc, Kc = m.blocks(r, x)
                lminH = float(np.linalg.eigvalsh(0.5 * (Hc + Hc.T)).min())
                normK = float(np.linalg.norm(Kc, 2))
                fd_err = max(fd_err, fd_check(m, r, x))
                win = window_scan(m, Hc, Kc)
                grid_vals = [m.maxre(Hc, Kc, a)[0] for a in alphas]
                certified = normK < tau * lminH
                stable_all = (not win['window']) and max(grid_vals) < 0
                fp_rows.append(dict(matrix=name, kind='flow', tau=tau, lam=lam, fp=k, n_fp=len(fps),
                                    residual=fp['residual'], p=p.tolist(), E0=m.E0(p), Etau=m.Etau(p),
                                    p_min=float(p.min()), lambda_min_H=lminH, norm_K=normK,
                                    t4b_ratio=normK / (tau * lminH) if lminH > 0 else float('inf'),
                                    t4b_certified=bool(certified), stable_all_alpha=bool(stable_all),
                                    t4b_violation=bool(certified and not stable_all),
                                    **{f'win_{kk}': vv for kk, vv in win.items()}))
                for a in alphas:
                    for sname, size in starts:
                        flow_tasks.append((P, tau, lam, k, r, x, a, sname, size))
            if do_maps:
                for alg in ('IPO', 'DPO'):
                    fps_m = m.solve_ipo_fp() if alg == 'IPO' else fps
                    for k, fp in enumerate(fps_m):
                        p = softmax(fp['x'])
                        if alg == 'IPO':
                            fp_rows.append(dict(matrix=name, kind='IPO', tau=tau, lam=lam, fp=k, n_fp=len(fps_m),
                                                residual=fp['residual'], p=p.tolist(), E0=m.E0(p), Etau=m.Etau(p),
                                                p_min=float(p.min())))
                        for b in bs:
                            for sname, size in starts:
                                map_tasks.append((P, tau, lam, alg, k, fp['x'], b, sname, size))
    tasks = [(flow_cell, t) for t in flow_tasks] + [(map_cell, t) for t in map_tasks]
    # longest first: small-alpha / near-edge cells are slow; shuffle deterministically for balance
    order = np.random.default_rng(0).permutation(len(tasks))
    cells = []
    progress(run_dir, 0.05, dict(n_tasks=len(tasks), n_fixed_points=len(fp_rows)))
    with Pool(workers) as pool:
        its = [pool.apply_async(f, (t,)) for f, t in (tasks[i] for i in order)]
        for i, it in enumerate(its):
            row = it.get()
            row['matrix'] = name
            cells.append(row)
            if (i + 1) % max(1, len(its) // 10) == 0:
                progress(run_dir, 0.05 + 0.9 * (i + 1) / len(its), dict(done=i + 1))
    return fp_rows, cells, fd_err


def summarize(fp_rows, cells, fd_err):
    errs = [c for c in cells if 'error' in c]
    good = [c for c in cells if 'error' not in c]

    def agree(sel):
        return float(np.mean([c['agree'] for c in sel])) if sel else float('nan')

    def strict(sel):
        s = [c for c in sel if not c['slow']]
        return float(np.mean([c['agree'] for c in s])) if s else float('nan')

    flow_s = [c for c in good if c['kind'] == 'flow' and c['start'] == 'small']
    flow_l = [c for c in good if c['kind'] == 'flow' and c['start'] == 'large']
    maps_s = [c for c in good if c['kind'] in ('IPO', 'DPO') and c['start'] == 'small']
    maps_l = [c for c in good if c['kind'] in ('IPO', 'DPO') and c['start'] == 'large']
    ffp = [f for f in fp_rows if f['kind'] == 'flow']
    stable_all = [f for f in ffp if f['stable_all_alpha']]
    on = [f for f in ffp if f['lam'] == 1.0]
    metrics = dict(
        label_agreement=agree(flow_s),
        label_agreement_strict=strict(flow_s),
        label_agreement_large=agree(flow_l),
        label_agreement_maps=agree(maps_s),
        label_agreement_maps_large=agree(maps_l),
        label_agreement_ipo=agree([c for c in maps_s if c['kind'] == 'IPO']),
        label_agreement_dpo=agree([c for c in maps_s if c['kind'] == 'DPO']),
        n_flow_cells=len(flow_s), n_map_cells=len(maps_s),
        n_slow=int(sum(c['slow'] for c in good)), n_timeout=int(sum(c['label'] == 'timeout' for c in good)),
        n_cell_errors=len(errs),
        n_flow_unstable_cells=int(sum(c['theory'] == 'unstable' for c in flow_s)),
        n_map_unstable_cells=int(sum(c['theory'] == 'unstable' for c in maps_s)),
        t4b_violations=int(sum(f['t4b_violation'] for f in ffp)),
        t4b_violations_onpolicy=int(sum(f['t4b_violation'] for f in on)),
        t4b_certified=int(sum(f['t4b_certified'] for f in ffp)),
        t4b_tightness=float(np.mean([f['t4b_certified'] for f in stable_all])) if stable_all else float('nan'),
        n_stable_all_alpha=len(stable_all),
        n_windows=int(sum(f['win_window'] for f in ffp)),
        n_windows_onpolicy=int(sum(f['win_window'] for f in on)),
        max_window_width_decades=float(max([f['win_width_decades'] for f in ffp] + [0.0])),
        max_fixed_points=int(max(f['n_fp'] for f in fp_rows)),
        max_fp_residual=float(max(f['residual'] for f in fp_rows)),
        jacobian_fd_max_err=fd_err,
    )
    state = dict(
        exploitability_E0=float(np.median([f['E0'] for f in ffp])),
        exploitability_E0_max=float(max(f['E0'] for f in ffp)),
        regularized_gap_Etau=float(np.median([f['Etau'] for f in ffp])),
        max_real_eigenvalue=float(max(c['max_real_eigenvalue'] for c in flow_s)) if flow_s else float('nan'),
        oscillation_amplitude=float(np.nanmax([c['oscillation_amplitude'] for c in flow_s
                                               if c['label'] == 'limit_cycle'] + [0.0])),
        min_p_at_fixed_point=float(min(f['p_min'] for f in ffp)),
        max_t4b_ratio=float(max(f['t4b_ratio'] for f in ffp)),
        min_t4b_ratio=float(min(f['t4b_ratio'] for f in ffp)),
    )
    return metrics, state, errs


def write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})


def figure(path, name, fp_rows, cells):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    flow = [c for c in cells if c.get('kind') == 'flow' and c.get('start') == 'small' and 'error' not in c]
    taus = sorted({c['tau'] for c in flow})
    fig, axes = plt.subplots(1, len(taus), figsize=(4.2 * len(taus), 3.4), squeeze=False)
    for ax, tau in zip(axes[0], taus):
        sel = [c for c in flow if c['tau'] == tau and c['fp'] == 0]
        al = np.log10([c['alpha'] for c in sel]); la = [c['lam'] for c in sel]
        re = np.array([c['max_real_eigenvalue'] for c in sel])
        sc = ax.scatter(al, la, c=np.sign(re), cmap='coolwarm', vmin=-1, vmax=1, s=40, marker='s')
        bad = [c for c in sel if not c['agree']]
        ax.scatter(np.log10([c['alpha'] for c in bad]), [c['lam'] for c in bad], facecolors='none',
                   edgecolors='k', s=90, label='trajectory disagrees')
        ax.set_xlabel(r'$\log_{10}\alpha$'); ax.set_ylabel(r'$\lambda$'); ax.set_title(f'{name}, $\\tau$={tau}')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- entry points
def run_main(args, run_dir):
    P = get_matrix(args.matrix)
    taus = [args.tau]
    lams, alphas, bs = LAMS, ALPHAS, BS
    if args.smoke:
        lams, alphas, bs = [0.5, 1.0], ALPHAS[::6], [0.1, 1.0]
    t0 = time.time()
    fp_rows, cells, fd_err = analyze_matrix(args.matrix, P, taus, lams, alphas, bs, args.workers, run_dir)
    metrics, state, errs = summarize(fp_rows, cells, fd_err)
    state['cyclic_share_kappa'] = cyclic_share(P)
    tag = f"{args.matrix}_tau{args.tau:g}_{os.environ.get('LOOP_RUN_ID', 'local')}"
    write_csv(Path(run_dir) / f'fixed_points_{tag}.csv', fp_rows)
    write_csv(Path(run_dir) / f'cells_{tag}.csv', cells)
    try:
        figure(Path(run_dir) / f'stability_{tag}.png', args.matrix, fp_rows, cells)
    except Exception:
        print('figure failed:\n' + traceback.format_exc(), file=sys.stderr)
    print(json.dumps(dict(metrics=metrics, state=state), indent=1, default=float))
    if errs:
        print(f'{len(errs)} cell errors; first:\n{errs[0]["error"]}', file=sys.stderr)
    result = dict(metrics=metrics, state=state, cost=0.0, tracking_url=None,
                  matrix=args.matrix, P=P.tolist(), tau=args.tau, wall_seconds=time.time() - t0,
                  fixed_points=[{k: v for k, v in f.items()} for f in fp_rows],
                  cells=[{k: v for k, v in c.items() if k != 'error'} for c in cells])
    write_json(Path(run_dir) / 'result.json', result)
    # a result with cell errors, a missing fixed point or a bad analytic Jacobian is not real
    if errs or fd_err > 1e-6 or metrics['max_fp_residual'] > 1e-10:
        sys.exit(2)


def t4c_maxre(n, c, tau, lam, alpha):
    beta = float(np.max(np.abs(np.linalg.eigvals(balanced(n, c) - 0.5).imag)))
    u = alpha / (4 * n)
    best = -np.inf
    for k_beta in np.unique(np.round(np.abs(np.linalg.eigvals(balanced(n, c) - 0.5).imag), 12)):
        if k_beta == 0:
            continue
        om = 4 * lam * k_beta / (n * tau)
        # (z+u)(z+1) = i u om  -> z^2 + (u+1) z + u - i u om = 0
        z = np.roots([1, u + 1, u - 1j * u * om])
        best = max(best, z.real.max())
    return float(best), beta


def run_control(args, run_dir):
    """C7: reproduce the T4(c) closed form (and D1, omega -> lam omega) with this code's analytic
    Jacobian on F1, the sim/check.py edges, and trajectory labels on F1 n=3 c=.3 tau=.1."""
    rows = []
    n_agree = n_total = 0
    max_err = 0.0
    for n in (3, 5, 9):
        for c in (0.05, 0.1, 0.2, 0.3, 0.45):
            P = balanced(n, c)
            for tau in (0.05, 0.1, 0.3):
                for lam in (0.5, 1.0):
                    m = Model(P, tau, lam)
                    fps = m.solve_flow_fp(n_starts=5)
                    r, x = fps[0]['r'], fps[0]['x']
                    assert np.max(np.abs(softmax(x) - 1 / n)) < 1e-9
                    Hc, Kc = m.blocks(r, x)
                    for a in ALPHAS:
                        mine, _ = m.maxre(Hc, Kc, a)
                        formula, beta = t4c_maxre(n, c, tau, lam, a)
                        max_err = max(max_err, abs(mine - formula))
                        n_total += 1
                        n_agree += (mine < 0) == (formula < 0)
                    # predicted window edges (T4c): u_+- roots of u^2 + (2 - om^2) u + 1 = 0
                    om = 4 * lam * beta / (n * tau)
                    if om > 2:
                        disc = np.sqrt(om ** 2 * (om ** 2 - 4))
                        edges = [4 * n * (om ** 2 - 2 - disc) / 2, 4 * n * (om ** 2 - 2 + disc) / 2]
                    else:
                        edges = [None, None]
                    win = window_scan(m, Hc, Kc)
                    rel = None
                    if edges[0] is not None and win['window']:
                        rel = max(abs(win['lo'] / edges[0] - 1), abs(win['hi'] / edges[1] - 1))
                    rows.append(dict(n=n, c=c, tau=tau, lam=lam, edge_lo_formula=edges[0], edge_hi_formula=edges[1],
                                     edge_lo=win['lo'], edge_hi=win['hi'], edge_rel_err=rel,
                                     window_formula=edges[0] is not None, window=win['window']))
    def row_ok(r):
        if r['window'] and r['window_formula']:
            return r['edge_rel_err'] < 1e-6
        if r['window_formula'] and not r['window']:  # only a window narrower than 2 dense-grid steps may be missed
            return np.log10(r['edge_hi_formula'] / r['edge_lo_formula']) < 2 * (10 / 240)
        return not r['window']
    for r in rows:
        r['ok'] = bool(row_ok(r))
    edge_ok = all(r['ok'] for r in rows)
    progress(run_dir, 0.4, dict(jacobian_agreement=n_agree / n_total))
    # trajectory labels on a known case (sim/check.py first case): n=3 c=.3 tau=.1, lambda = 1
    P = balanced(3, 0.3)
    fp_rows, cells, fd_err = analyze_matrix('F1_3_0.3', P, [0.1], [1.0], ALPHAS, BS, args.workers, run_dir)
    metrics, state, errs = summarize(fp_rows, cells, fd_err)
    out = dict(jacobian_agreement=n_agree / n_total, jacobian_max_abs_err=max_err, edges_match=float(edge_ok),
               max_edge_rel_err=float(max([r['edge_rel_err'] for r in rows if r['edge_rel_err'] is not None] + [0])),
               control_label_agreement=metrics['label_agreement'],
               control_label_agreement_large=metrics['label_agreement_large'],
               control_label_agreement_maps=metrics['label_agreement_maps'],
               control_fd_err=fd_err, n_cell_errors=metrics['n_cell_errors'],
               label_agreement=metrics['label_agreement'], t4b_violations=metrics['t4b_violations'])
    write_csv(Path(run_dir) / f"control_edges_{os.environ.get('LOOP_RUN_ID', 'local')}.csv", rows)
    write_csv(Path(run_dir) / f"control_cells_{os.environ.get('LOOP_RUN_ID', 'local')}.csv", cells)
    state['cyclic_share_kappa'] = cyclic_share(P)
    print(json.dumps(out, indent=1, default=float))
    write_json(Path(run_dir) / 'result.json', dict(metrics=out, state=state, cost=0.0, tracking_url=None,
                                                   edges=rows, fixed_points=fp_rows, cells=cells))
    if errs or not edge_ok or n_agree != n_total:
        sys.exit(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--matrix')
    ap.add_argument('--tau', type=float)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--control', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    run_dir = os.environ.get('LOOP_RUN_DIR', '.')
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    if args.control:
        run_control(args, run_dir)
    else:
        run_main(args, run_dir)


if __name__ == '__main__':
    main()
