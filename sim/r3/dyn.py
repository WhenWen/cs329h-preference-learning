"""Fixed points, Jacobians and trajectories for a general preference matrix P (problem.md section 2).

All maps use rho uniform unless given. Policies are carried as centered logits x (p = softmax(x)) so that
probabilities near the boundary (tiny p_i) are represented exactly in log space.
"""
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import linprog
from scipy.special import expit as sig
from scipy.special import log_softmax, softmax


def basis(n):
    """Orthonormal basis of the centered subspace (n x (n-1))."""
    Q = np.linalg.qr(np.eye(n) - 1.0 / n)[0]
    return Q[:, : n - 1]


def jsm(p):
    return np.diag(p) - np.outer(p, p)


# ---------------------------------------------------------------- BT reward r*(mu) (T1a form)
def r_star(P, mu, r0=None, tol=1e-12, maxit=200):
    """Centered solution of sum_j mu_j sig(r_i - r_j) = (P mu)_i (T1a); valid for tiny mu_i."""
    n = len(mu)
    mu = np.clip(np.asarray(mu, float), 0, None)
    mu = mu / mu.sum()
    Pmu = P @ mu
    r = np.zeros(n) if r0 is None else np.asarray(r0, float) - np.mean(r0)
    M = np.zeros((n + 1, n + 1))
    M[:n, n] = 1.0
    M[n, :n] = 1.0

    def F(r):
        return sig(r[:, None] - r[None, :]) @ mu - Pmu

    f = F(r)
    err = np.abs(f).max()
    for _ in range(maxit):
        if err < tol:
            break
        S = sig(r[:, None] - r[None, :])
        Wm = S * (1 - S)
        np.fill_diagonal(Wm, 0)
        M[:n, :n] = np.diag(Wm @ mu) - Wm * mu[None, :]
        d = np.linalg.solve(M, np.concatenate([-f, [0.0]]))[:n]
        big = np.abs(d).max()
        if big > 3:
            d *= 3 / big
        t = 1.0
        while True:
            rn = r + t * d
            fn = F(rn)
            en = np.abs(fn).max()
            if en < err or t < 1e-6:
                break
            t *= 0.5
        r, f, err = rn - rn.mean(), fn, en
    return r, err


def dr_star(P, mu, r):
    """D r*(mu) (n x n, acting on sum-zero d mu), centered output; implicit differentiation of T1a."""
    n = len(mu)
    mu = mu / mu.sum()
    S = sig(r[:, None] - r[None, :])
    Wm = S * (1 - S)
    np.fill_diagonal(Wm, 0)
    M = np.zeros((n + 1, n + 1))
    M[:n, :n] = np.diag(Wm @ mu) - Wm * mu[None, :]
    M[:n, n] = 1.0
    M[n, :n] = 1.0
    D = -(S - P)
    np.fill_diagonal(D, 0)
    X = np.linalg.solve(M, np.vstack([D, np.zeros((1, n))]))[:n]
    return X


# ---------------------------------------------------------------- exploitability
def E0(A, p):
    return float(np.max(A @ p))


def kl(q, logq, logrho):
    return float(np.sum(q * (logq - logrho)))


def Etau(A, p, tau, logrho, logp=None):
    """E_tau(p) = tau log sum rho exp(Ap/tau) + tau KL(p||rho)."""
    if logp is None:
        logp = np.log(np.maximum(p, 1e-320))
    z = logrho + A @ p / tau
    m = z.max()
    return float(tau * (m + np.log(np.exp(z - m).sum())) + tau * kl(p, logp, logrho))


# ---------------------------------------------------------------- fixed points
def maximal_lottery(A):
    n = len(A)
    c = np.zeros(n + 1)
    c[-1] = 1.0
    A_ub = np.hstack([A, -np.ones((n, 1))])
    res = linprog(c, A_ub=A_ub, b_ub=np.zeros(n), A_eq=np.concatenate([np.ones(n), [0]])[None],
                  b_eq=[1.0], bounds=[(0, None)] * n + [(None, None)], method="highs")
    p = np.clip(res.x[:n], 0, None)
    return p / p.sum(), float(res.x[-1])


class Model:
    """Preference matrix P with rho; IPO / DPO best responses in logit space."""

    def __init__(self, P, logrho=None):
        self.P = np.asarray(P, float)
        self.A = self.P - 0.5
        self.n = len(P)
        self.logrho = np.full(self.n, -np.log(self.n)) if logrho is None else logrho
        self.V = basis(self.n)
        self._r = None

    def M(self, kind, p):
        if kind == "ipo":
            return self.A @ p
        r, err = r_star(self.P, p, self._r)
        if not np.isfinite(r).all() or err > 1e-8:
            r, err = r_star(self.P, p, None)
        self._r = r
        return r

    def DM(self, kind, p):
        if kind == "ipo":
            return self.A
        r = self.M("dpo", p)
        return dr_star(self.P, p, r)

    def br_logits(self, kind, p, tau):
        y = self.logrho + self.M(kind, p) / tau
        return y - y.mean()

    def fp_newton(self, kind, tau, x0, tol=1e-11, maxit=100):
        """Newton on G(x) = x - Pi(log rho + M(softmax x)/tau), x centered."""
        x = x0 - x0.mean()
        V = self.V
        for _ in range(maxit):
            p = softmax(x)
            G = x - self.br_logits(kind, p, tau)
            err = np.abs(G).max()
            if err < tol:
                return x, err, True
            Jg = np.eye(self.n) - (np.eye(self.n) - 1.0 / self.n) @ self.DM(kind, p) @ jsm(p) / tau
            Jr = V.T @ Jg @ V
            d = V @ np.linalg.solve(Jr, -(V.T @ G))
            big = np.abs(d).max()
            if big > 5:
                d *= 5 / big
            t = 1.0
            while t > 1e-6:
                xn = x + t * d
                Gn = xn - self.br_logits(kind, softmax(xn), tau)
                if np.abs(Gn).max() < err:
                    break
                t *= 0.5
            x = xn - xn.mean()
        p = softmax(x)
        err = np.abs(x - self.br_logits(kind, p, tau)).max()
        return x, err, err < 1e-8

    def fp_averaged(self, kind, tau, x0, T=60.0):
        """Integrate the averaged flow in log space from x0; returns end logits (for warm starts)."""
        def f(t, y):
            p = softmax(y)
            lb = log_softmax(self.logrho + self.M(kind, p) / tau)
            return np.exp(lb - np.log(np.maximum(p, 1e-300))) - 1.0
        sol = solve_ivp(f, (0, T), x0 - x0.mean(), method="LSODA", rtol=1e-8, atol=1e-10)
        y = sol.y[:, -1]
        return y - y.mean()

    def fixed_point(self, kind, tau, x0):
        x, err, ok = self.fp_newton(kind, tau, x0)
        if not ok:
            x = self.fp_averaged(kind, tau, x0)
            x, err, ok = self.fp_newton(kind, tau, x)
        return x, err, ok

    # ------------------------------------------------------------ Jacobians at a fixed point
    def jac_two_timescale(self, alpha, tau, p, r):
        """Reduced Jacobian [[-aH, -aK],[I/tau, -I]] on centered r and x (T4a)."""
        P = self.P
        S = sig(r[:, None] - r[None, :])
        Wm = S * (1 - S)
        np.fill_diagonal(Wm, 0)
        H = np.diag(p * (Wm @ p)) - p[:, None] * Wm * p[None, :]
        K = (p[:, None] * (S - P)) @ jsm(p)
        V = self.V
        k = self.n - 1
        J = np.zeros((2 * k, 2 * k))
        J[:k, :k] = -alpha * V.T @ H @ V
        J[:k, k:] = -alpha * V.T @ K @ V
        J[k:, :k] = np.eye(k) / tau
        J[k:, k:] = -np.eye(k)
        return J, H, K

    def jac_averaged(self, kind, tau, p):
        V = self.V
        return V.T @ (jsm(p) @ self.DM(kind, p) / tau) @ V - np.eye(self.n - 1)

    def jac_damped(self, kind, tau, b, p):
        V = self.V
        return (1 - b) * np.eye(self.n - 1) + b * V.T @ (self.DM(kind, p) @ jsm(p)) @ V / tau

    # ------------------------------------------------------------ vector fields
    def tt_field(self, alpha, tau):
        P, n, logrho = self.P, self.n, self.logrho

        def f(t, z):
            r, x = z[:n], z[n:]
            p = softmax(x)
            S = sig(r[:, None] - r[None, :])
            g = p * ((S - P) @ p)
            y = logrho + r / tau
            return np.concatenate([-alpha * g, (y - y.mean()) - x])

        def jac(t, z):
            r, x = z[:n], z[n:]
            p = softmax(x)
            S = sig(r[:, None] - r[None, :])
            Wm = S * (1 - S)
            np.fill_diagonal(Wm, 0)
            H = np.diag(p * (Wm @ p)) - p[:, None] * Wm * p[None, :]
            m = (S - P) @ p
            Gx = (np.diag(m) + p[:, None] * (S - P)) @ jsm(p)
            J = np.zeros((2 * n, 2 * n))
            J[:n, :n] = -alpha * H
            J[:n, n:] = -alpha * Gx
            J[n:, :n] = (np.eye(n) - 1.0 / n) / tau
            J[n:, n:] = -np.eye(n)
            return J

        return f, jac

    def avg_field(self, kind, tau):
        def f(t, y):
            p = softmax(y)
            lb = log_softmax(self.logrho + self.M(kind, p) / tau)
            return np.exp(lb - log_softmax(y)) - 1.0
        return f


def spectral(J, scale):
    ev = np.linalg.eigvals(J)
    return ev, float(ev.real.max())


# ---------------------------------------------------------------- trajectories
def integrate_chunks(f, jac, z0, T, dist_fn, method="Radau", rtol=1e-10, atol=1e-13, budget_s=300.0,
                     n_chunks=100, bound=1e4, per_chunk=20):
    """Integrate z' = f(z) on [0, T] in chunks. Records the distance dist_fn(z) at per_chunk points of every
    chunk (dense output): env[k] = max distance in chunk k; tail = samples with t >= 0.8 T."""
    t0 = time.time()
    z = np.array(z0, float)
    tw = 0.8 * T
    tail, env, tend = [], [], []
    finite, bounded, hit_budget, t = True, True, False, 0.0
    edges = np.linspace(0, T, n_chunks + 1)
    kw = {"jac": jac} if (jac is not None and method in ("Radau", "BDF", "LSODA")) else {}
    for a, b in zip(edges[:-1], edges[1:]):
        sol = solve_ivp(f, (a, b), z, method=method, rtol=rtol, atol=atol, dense_output=True, **kw)
        if not sol.success or not np.isfinite(sol.y).all():
            finite = False
            break
        z = sol.y[:, -1]
        t = b
        ts = np.linspace(a, b, per_chunk)
        d = np.array([dist_fn(sol.sol(s)) for s in ts])
        env.append(float(d.max()))
        tend.append(float(b))
        if b > tw:
            tail.extend(d[ts >= tw].tolist())
        if np.abs(z).max() > bound:
            bounded = False
            break
        if time.time() - t0 > budget_s:
            hit_budget = True
            break
    return {"tail": tail, "env": env, "t_env": tend, "t_end": t, "finite": finite, "bounded": bounded,
            "budget": hit_budget, "wall": time.time() - t0, "z_end": z}


def iterate_map(step, x0, iters, dist_fn, budget_s=300.0, bound=1e4, n_rec=200):
    """Iterate x <- step(x); same record format as integrate_chunks (t = iteration)."""
    t0 = time.time()
    x = np.array(x0, float)
    tw = int(0.8 * iters)
    tail, env, tend = [], [], []
    finite, bounded, hit_budget = True, True, False
    every = max(1, iters // n_rec)
    cur = 0.0
    k = 0
    for k in range(1, iters + 1):
        x = step(x)
        if not np.isfinite(x).all():
            finite = False
            break
        d = dist_fn(x)
        cur = max(cur, d)
        if k >= tw:
            tail.append(d)
        if k % every == 0:
            env.append(cur)
            tend.append(float(k))
            cur = 0.0
            if np.abs(x).max() > bound:
                bounded = False
                break
            if time.time() - t0 > budget_s:
                hit_budget = True
                break
    return {"tail": tail, "env": env, "t_env": tend, "t_end": float(k), "finite": finite, "bounded": bounded,
            "budget": hit_budget, "wall": time.time() - t0, "z_end": x}


def label(rec, D0, tol_rel=1e-6, tol_abs=1e-10):
    """C4 label from a record: diverged / converged / limit_cycle / other_fixed_point; plus the envelope growth rate."""
    env = np.array(rec["env"])
    te = np.array(rec["t_env"])
    rate = float("nan")
    if len(env) >= 4:
        h = len(env) // 2
        y = np.log(np.maximum(env[h:], 1e-300))
        if np.ptp(te[h:]) > 0:
            rate = float(np.polyfit(te[h:], y, 1)[0])
    if not rec["finite"] or not rec["bounded"]:
        return "diverged", rate, float("nan"), float("nan")
    tail = np.array(rec["tail"]) if rec["tail"] else np.array(env[-1:])
    tmax, tmin = float(tail.max()), float(tail.min())
    if tmax <= max(tol_rel * D0, tol_abs):
        return "converged", rate, tmax, tmin
    if tmax - tmin <= 1e-3 * tmax:
        return "other_fixed_point", rate, tmax, tmin
    return "limit_cycle", rate, tmax, tmin
