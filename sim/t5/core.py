"""Averaged (past-policy) IPO / DPO dynamics for theorem T5 (theory/problem.md section 2).

Averaged flow:      mu' = BR(mu) - mu,   BR(mu) = softmax(log rho + M(mu)/tau)
Discrete version:   mu+ = mu + eta_t (BR(mu) - mu)
IPO: M(mu) = A mu.  DPO: M(mu) = r*(mu), the centered population BT fit under sampling mu (T1a).

Everything is batched over m starts: arrays MU of shape (m, n).
"""
import json
import os
import time

import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp
from scipy.linalg import null_space
from scipy.optimize import root
from scipy.special import expit, logsumexp, ndtr

# ----------------------------------------------------------------------------- basics


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def tangent_basis(n):
    return null_space(np.ones((1, n)))  # (n, n-1), orthonormal, columns sum to 0


def normalize(MU):
    MU = np.clip(MU, 0.0, None)
    return MU / MU.sum(-1, keepdims=True)


def hodge_kappa(P):
    """Cyclic share of Y = logit(P) on the complete graph: ||Y - grad||^2 / ||Y||^2."""
    Y = np.log(P) - np.log1p(-P)
    s = Y.mean(1)
    G = s[:, None] - s[None, :]
    den = (Y ** 2).sum()
    return float(((Y - G) ** 2).sum() / den) if den > 0 else 0.0


# ----------------------------------------------------------------------------- BT fit


def _bt_loss(P, MU, R):
    D = R[:, :, None] - R[:, None, :]
    CE = np.logaddexp(0.0, -D) + (1.0 - P) * D
    return 0.5 * np.einsum("mi,mij,mj->m", MU, CE, MU)


def bt_fit_batch(P, MU, R0=None, tol=1e-12, maxit=100):
    """Centered r*(mu) for every row of MU: sum_j mu_j (sigma(r_i - r_j) - P_ij) = 0 for all i (T1a).

    Newton on the anchored system (the equation of the largest-mu item is redundant, since
    mu^T (S - P) mu = 0, and is replaced by the gauge r_a = 0). This keeps the system well conditioned
    when some mu_i are tiny. Armijo backtracking on the convex BT loss while far from the solution.
    Returns R (m, n) centered and the final max |F| per row.
    """
    m, n = MU.shape
    R = np.zeros((m, n)) if R0 is None else np.array(R0, dtype=float, copy=True)
    a = MU.argmax(1)
    R = R - R[np.arange(m), a][:, None]
    diag = np.arange(n)
    err = np.full(m, np.inf)
    for _ in range(maxit):
        S = expit(R[:, :, None] - R[:, None, :])
        F = np.einsum("mij,mj->mi", S - P, MU)
        err = np.abs(F).max(1)
        act = np.nonzero(err > tol)[0]
        if act.size == 0:
            break
        Sa, Fa, MUa, aa = S[act], F[act], MU[act], a[act]
        W = Sa * (1.0 - Sa)
        L = -W * MUa[:, None, :]
        L[:, diag, diag] += np.einsum("kij,kj->ki", W, MUa)
        rhs = -Fa
        k = np.arange(act.size)
        L[k, aa, :] = 0.0
        L[k, aa, aa] = 1.0
        rhs[k, aa] = 0.0
        try:
            step = np.linalg.solve(L, rhs[..., None])[..., 0]
        except np.linalg.LinAlgError:
            step = np.stack([np.linalg.lstsq(L[i], rhs[i], rcond=None)[0] for i in range(act.size)])
        mx = np.abs(step).max(1, keepdims=True)
        step *= np.minimum(1.0, 20.0 / np.maximum(mx, 1e-300))
        Rk = R[act]
        newR = Rk + step
        far = np.nonzero(err[act] > 1e-7)[0]  # line search only away from the quadratic regime
        if far.size:
            MUf = MUa[far]
            l0 = _bt_loss(P, MUf, Rk[far])
            slope = ((MUf * Fa[far]) * step[far]).sum(1)
            t = np.ones(far.size)
            lf = _bt_loss(P, MUf, newR[far])
            for _ in range(40):
                bad = lf > l0 + 1e-4 * t * slope + 1e-14 * np.abs(l0)
                if not bad.any():
                    break
                t[bad] *= 0.5
                bi = far[bad]
                newR[bi] = Rk[bi] + t[bad, None] * step[bi]
                lf[bad] = _bt_loss(P, MUf[bad], newR[bi])
        R[act] = newR
    return R - R.mean(1, keepdims=True), err


def dr_star(P, MU, R):
    """Jacobian d r*/d mu (m, n, n), centered, by implicit differentiation of T1(a):
    L dr = -(S - P) dmu, L = diag(W mu) - W diag(mu); the largest-mu equation is replaced by dr_a = 0."""
    m, n = MU.shape
    S = expit(R[:, :, None] - R[:, None, :])
    W = S * (1.0 - S)
    L = -W * MU[:, None, :]
    d = np.arange(n)
    L[:, d, d] += np.einsum("mij,mj->mi", W, MU)
    T = (S - P).copy()
    a = MU.argmax(1)
    k = np.arange(m)
    L[k, a, :] = 0.0
    L[k, a, a] = 1.0
    T[k, a, :] = 0.0
    X = -np.linalg.solve(L, T)
    return X - X.mean(1, keepdims=True)


# ----------------------------------------------------------------------------- model


class Model:
    """Averaged dynamics for one (P, rho, tau, algo)."""

    def __init__(self, P, rho, tau, algo):
        self.P = np.asarray(P, float)
        self.A = self.P - 0.5
        self.rho = np.asarray(rho, float)
        self.lr = np.log(self.rho)
        self.tau = float(tau)
        self.algo = algo
        self.n = len(self.rho)
        self.U = tangent_basis(self.n)
        self._R = {}
        self.bt_max_err = 0.0

    def M(self, MU):
        """Payoff M(mu): A mu (IPO) or r*(mu) (DPO); MU must be on the simplex."""
        if self.algo == "ipo":
            return MU @ self.A.T
        R0 = self._R.get(MU.shape[0])
        R, err = bt_fit_batch(self.P, MU, R0)
        self._R[MU.shape[0]] = R
        e = float(err.max()) if err.size else 0.0
        if np.isfinite(e):
            self.bt_max_err = max(self.bt_max_err, e)
        return R

    def br(self, MU):
        return softmax(self.lr + self.M(MU) / self.tau)

    def dM(self, MU):
        if self.algo == "ipo":
            return np.broadcast_to(self.A, (MU.shape[0], self.n, self.n))
        R = self.M(MU)
        return dr_star(self.P, MU, R)

    def flow_jac_ambient(self, MU):
        """d/dmu [BR(mu) - mu] in ambient coordinates, (m, n, n)."""
        Q = self.br(MU)
        C = Q[:, :, None] * np.eye(self.n)[None] - Q[:, :, None] * Q[:, None, :]
        return C @ self.dM(MU) / self.tau - np.eye(self.n)[None]

    def flow_jac_tangent(self, mu):
        """Jacobian of the averaged flow on the tangent space at a fixed point mu (n-1, n-1)."""
        MU = mu[None]
        C = np.diag(mu) - np.outer(mu, mu)
        J = self.U.T @ C @ self.dM(MU)[0] @ self.U / self.tau
        return J - np.eye(self.n - 1)

    # --- exploitability / regularized gap (always w.r.t. the true A, i.e. the IPO game) ---
    def E_tau(self, MU, tau=None):
        tau = self.tau if tau is None else tau
        MU = normalize(np.atleast_2d(MU))
        lse = tau * logsumexp(self.lr + MU @ self.A.T / tau, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            kl = np.where(MU > 0, MU * (np.log(MU) - self.lr), 0.0).sum(1)
        return lse + tau * kl

    def E_0(self, MU):
        MU = normalize(np.atleast_2d(MU))
        return (MU @ self.A.T).max(1)

    def t5a_identity(self, MU):
        """Relative residual of dE/dt = -E - tau KL(BR || mu) for IPO (problem.md T5a)."""
        MU = normalize(np.atleast_2d(MU))
        far = MU.min(1) > 1e-9  # log(mu) terms lose all precision near the boundary; skip those samples
        if not far.any():
            return np.full(MU.shape[0], np.nan)
        MU = MU[far]
        Q = softmax(self.lr + MU @ self.A.T / self.tau)
        grad = Q @ self.A + self.tau * (np.log(MU) - self.lr)  # (A^T q)_i = (q^T A)_i
        dEdt = ((Q - MU) * grad).sum(1)
        kl = (Q * (np.log(Q) - np.log(MU))).sum(1)
        E = self.E_tau(MU)
        rhs = -E - self.tau * kl
        out = np.full(far.shape[0], np.nan)
        # absolute floor: near the fixed point E and KL are at rounding level and a relative error is meaningless
        out[far] = np.abs(dEdt - rhs) / np.maximum(np.abs(E) + self.tau * np.abs(kl), 1e-8)
        return out


# ----------------------------------------------------------------------------- fixed points


def fixed_points(model, z_starts, tol=1e-10):
    """Solve mu = BR(mu) in centered logit coordinates z = U y, mu = softmax(z), from several starts.
    Returns a list of dicts with mu, residual, eigenvalues of the flow Jacobian."""
    U, n, tau = model.U, model.n, model.tau
    found = []

    def G(y):
        mu = softmax(U @ y)
        return U.T @ (U @ y - model.lr - model.M(mu[None])[0] / tau)

    def JG(y):
        mu = softmax(U @ y)
        C = np.diag(mu) - np.outer(mu, mu)
        return np.eye(n - 1) - U.T @ model.dM(mu[None])[0] @ C @ U / tau

    for z0 in z_starts:
        y0 = U.T @ (np.asarray(z0, float) - np.mean(z0))
        try:
            with np.errstate(all="ignore"):
                sol = root(G, y0, jac=JG, method="hybr", options={"xtol": 1e-13})
            y = sol.x
            if not np.all(np.isfinite(y)):
                continue
            mu = softmax(U @ y)
            res = float(np.abs(model.br(mu[None])[0] - mu).sum())
        except Exception:
            continue
        if res > tol:
            continue
        if any(np.abs(mu - f["mu"]).sum() < 1e-6 for f in found):
            continue
        ev = np.linalg.eigvals(model.flow_jac_tangent(mu))
        found.append(dict(mu=mu, residual=res, eig=ev, maxre=float(ev.real.max()),
                          maxim=float(np.abs(ev.imag).max()), minmu=float(mu.min())))
    return found


def discrete_radius(fp_eig, eta):
    """Spectral radius of I + eta J_flow on the tangent space."""
    return float(np.abs(1.0 + eta * np.asarray(fp_eig)).max())


# ----------------------------------------------------------------------------- integration


def integrate_flow(model, MU0, T, rtol=1e-10, atol=1e-13, n_eval=301, method="Radau"):
    """Integrate the averaged flow for every row of MU0 on [0, T]. Returns times, Y (m, n, k), ok flag."""
    m, n = MU0.shape

    def f(t, y):
        MU = y.reshape(m, n)
        return (model.br(normalize(MU)) - MU).ravel()

    def jac(t, y):
        J = model.flow_jac_ambient(normalize(y.reshape(m, n)))
        return sp.block_diag(list(J), format="csc")

    t_eval = np.unique(np.r_[np.linspace(0, 0.6 * T, n_eval // 3), np.linspace(0.6 * T, T, n_eval - n_eval // 3)])
    kw = dict(jac=jac) if method in ("Radau", "BDF") else {}
    with np.errstate(all="ignore"):
        sol = solve_ivp(f, (0.0, T), MU0.ravel(), method=method, rtol=rtol, atol=atol, t_eval=t_eval, **kw)
    Y = sol.y.reshape(m, n, -1)
    return sol.t, Y, bool(sol.success), sol.message


def tail_stats(t, Y):
    """Oscillation amplitude in the last 20% and in the 60-80% window (max over coordinates of the range)."""
    T = t[-1]
    last = t >= 0.8 * T
    prev = (t >= 0.6 * T) & (t <= 0.8 * T)
    amp = (Y[:, :, last].max(2) - Y[:, :, last].min(2)).max(1)
    amp_prev = (Y[:, :, prev].max(2) - Y[:, :, prev].min(2)).max(1)
    return amp, amp_prev


def run_flows(model, MU0, horizons=(60.0, 300.0, 1500.0), rtol=1e-10, atol=1e-13, conv_tol=1e-6,
              deadline=None, record=None):
    """Flow from every start; extend the horizon for rows not yet converged.
    Returns per-row dict arrays: label, residual, amp, amp_prev, T_used, end (m, n)."""
    m, n = MU0.shape
    out = dict(residual=np.full(m, np.nan), amp=np.full(m, np.nan), amp_prev=np.full(m, np.nan),
               T=np.zeros(m), end=MU0.copy(), ok=np.ones(m, bool))
    todo = np.arange(m)
    cur = MU0.copy()
    t_prev = 0.0
    for h in horizons:
        if todo.size == 0:
            break
        if deadline is not None and time.time() > deadline and t_prev > 0:
            break
        dt = h - t_prev
        t, Y, ok, msg = integrate_flow(model, cur[todo], dt, rtol=rtol, atol=atol)
        if record is not None and t_prev == 0.0:
            record(t, Y, todo)
        if not ok or Y.shape[2] < 5:
            out["ok"][todo] = False
            break
        end = normalize(Y[:, :, -1])
        res = np.abs(model.br(end) - end).sum(1)
        amp, amp_prev = tail_stats(t, Y)
        out["residual"][todo] = res
        out["amp"][todo] = amp
        out["amp_prev"][todo] = amp_prev
        out["T"][todo] = h
        out["end"][todo] = end
        cur[todo] = end
        todo = todo[res > conv_tol]
        t_prev = h
    out["converged"] = out["residual"] < conv_tol
    return out


def run_discrete(model, MU0, schedule, conv_tol=1e-6, max_steps=(20000, 100000), deadline=None):
    """Discrete averaged iteration mu <- mu + eta_k (BR(mu) - mu). schedule: float (constant) or 'poly'
    (eta_k = 1/(k+1)^0.7). Runs max_steps[0] steps, then continues rows not converged up to max_steps[-1].
    Tail amplitude is measured over the last 20% of the steps of the final stage."""
    m, n = MU0.shape
    MU = MU0.copy()
    out = dict(residual=np.full(m, np.nan), amp=np.full(m, np.nan), amp_prev=np.full(m, np.nan),
               steps=np.zeros(m, int), end=MU0.copy())
    todo = np.arange(m)
    k0 = 0
    for K in max_steps:
        if todo.size == 0:
            break
        if deadline is not None and time.time() > deadline and k0 > 0:
            break
        X = MU[todo]
        lo = np.full_like(X, np.inf)
        hi = np.full_like(X, -np.inf)
        lo2 = lo.copy()
        hi2 = hi.copy()
        span = K - k0
        for k in range(k0, K):
            eta = schedule if not isinstance(schedule, str) else 1.0 / (k + 1) ** 0.7
            X = normalize(X + eta * (model.br(X) - X))
            j = k - k0
            if j >= 0.8 * span:
                np.minimum(lo, X, out=lo)
                np.maximum(hi, X, out=hi)
            elif j >= 0.6 * span:
                np.minimum(lo2, X, out=lo2)
                np.maximum(hi2, X, out=hi2)
        res = np.abs(model.br(X) - X).sum(1)
        out["residual"][todo] = res
        out["amp"][todo] = (hi - lo).max(1)
        out["amp_prev"][todo] = (hi2 - lo2).max(1)
        out["steps"][todo] = K
        out["end"][todo] = X
        MU[todo] = X
        todo = todo[res > conv_tol]
        k0 = K
    out["converged"] = out["residual"] < conv_tol
    return out


def label_of(converged, amp, amp_prev):
    if converged:
        return "converged"
    if amp > 1e-4 and amp >= 0.5 * amp_prev:
        return "cycle"
    return "not_converged"


# ----------------------------------------------------------------------------- families (prereg.md grid)


def F1(n, c):
    P = np.full((n, n), 0.5)
    for i in range(n):
        for d in range(1, (n - 1) // 2 + 1):
            j = (i + d) % n
            P[i, j] = 0.5 + c
            P[j, i] = 0.5 - c
    return P


def F2(c12, c23, c31):
    P = np.full((3, 3), 0.5)
    for (i, j), c in zip([(0, 1), (1, 2), (2, 0)], [c12, c23, c31]):
        P[i, j] = 0.5 + c
        P[j, i] = 0.5 - c
    return P


def F3(n, w, scale=1.0):
    """Three BT voter groups with rotated utilities v_k = scale (n-1-k), shift round(g n / 3)."""
    P = np.zeros((n, n))
    v = scale * (n - 1 - np.arange(n, dtype=float))
    for g, wg in enumerate(w):
        sh = int(round(g * n / 3))
        u = v[(np.arange(n) - sh) % n]
        P += wg * expit(u[:, None] - u[None, :])
    return P


def F4_set(n=10, kappas=(0, 0.25, 0.5, 0.75, 1.0), per=20, strength=1.0, seed=0):
    """Random tournaments with exact cyclic share kappa; ||Y||_F over pairs = strength * sqrt(#pairs)."""
    rng = np.random.default_rng(seed)
    out = []
    npairs = n * (n - 1) / 2
    for kappa in kappas:
        for k in range(per):
            s = rng.normal(size=n)
            G = s[:, None] - s[None, :]
            Z = rng.normal(size=(n, n))
            Z = np.triu(Z, 1)
            Z = Z - Z.T
            zs = Z.mean(1)
            Cc = Z - (zs[:, None] - zs[None, :])
            G /= np.sqrt((G ** 2).sum() / 2)
            Cc /= np.sqrt((Cc ** 2).sum() / 2)
            Y = strength * np.sqrt(npairs) * (np.sqrt(1 - kappa) * G + np.sqrt(kappa) * Cc)
            out.append((f"F4_k{kappa}_{k}", expit(Y), dict(family="F4", kappa=kappa, idx=k)))
    return out


def F5_set(n=10, scales=(0.5, 2.0), seed=0):
    u = np.random.default_rng(seed).normal(size=n)
    u -= u.mean()
    out = []
    for s in scales:
        D = s * (u[:, None] - u[None, :])
        out.append((f"F5_bt_s{s}", expit(D), dict(family="F5", kind="bt", s=s)))
        out.append((f"F5_probit_s{s}", ndtr(D), dict(family="F5", kind="probit", s=s)))
    return out


def all_families():
    """[(name, P, meta)] for every prereg F1-F5 matrix."""
    fam = []
    for n in (3, 5, 9):
        for c in (0.05, 0.1, 0.2, 0.3, 0.45):
            fam.append((f"F1_n{n}_c{c}", F1(n, c), dict(family="F1", n=n, c=c)))
    triples = [(a, b, c) for a in (0.1, 0.3) for b in (0.1, 0.3) for c in (0.1, 0.3) if not (a == b == c)]
    triples.append((0.05, 0.2, 0.45))
    for t in triples:
        fam.append(("F2_" + "_".join(map(str, t)), F2(*t), dict(family="F2", c=t)))
    for n in (3, 5):
        for w in ((1 / 3, 1 / 3, 1 / 3), (0.4, 0.35, 0.25), (0.5, 0.3, 0.2)):
            fam.append((f"F3_n{n}_w{w[0]:.2f}", F3(n, w), dict(family="F3", n=n, w=w)))
    fam += F4_set()
    fam += F5_set()
    return fam


# ----------------------------------------------------------------------------- io


def run_dir():
    d = os.environ.get("LOOP_RUN_DIR", "./_run")
    os.makedirs(d, exist_ok=True)
    return d


def progress(fraction, metrics):
    with open(os.path.join(run_dir(), "progress.jsonl"), "a") as f:
        f.write(json.dumps(dict(fraction=float(fraction), metrics=metrics), default=float) + "\n")


def write_result(metrics, state, cost, extra=None):
    obj = dict(metrics=metrics, state=state, cost=float(cost), tracking_url=None)
    if extra:
        obj.update(extra)
    with open(os.path.join(run_dir(), "result.json"), "w") as f:
        json.dump(obj, f, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x))
