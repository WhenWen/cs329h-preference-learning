"""Node n15: published fixes for cycling vs past-policy averaging, inside the unstable window.

Run only on an Iris compute host (rloop arm), via  bash sim/n15/run.sh <mode> [options].

Modes
  control   Each method reproduces its own paper's convergence claim on that paper's toy setting:
              Nash-MD (Munos et al. 2024, Thm 1): KL(pi*,pi_{t+1}) <= (1-eta tau) KL(pi*,pi_t) + 2 eta^2.
              PU / OMWU (Cen, Wei, Chi 2021): last iterate converges linearly, KL(z*||z_t) <= C(1-eta tau)^t KL(z*||z_0),
                on random two-player zero-sum matrix games with entropy regularization.
              SPPO (Wu et al. 2024; Hedge bound): average iterate has E_0(pbar_T) <= sqrt(log n / (2T)) with
                eta = sqrt(8 log n / T); the last iterate does not converge on rock-paper-scissors.
              Past-policy averaging (T5a): E_tau(mu(t)) <= exp(-t) E_tau(mu(0)) along the averaged IPO flow.
              Our Jacobians: damped IPO / DPO map at the uniform point vs T3; two-timescale flow vs T4(c).
  discrete  Discrete-time policy iterations driven by a preference signal M(q):
              IPO signal  M(q) = A q            (exact preference oracle: P(y > q) - 1/2)
              DPO signal  M(q) = r*(q)          (BT reward fitted on pairs sampled from q, problem.md sec. 2)
            Methods (x = centered logits, p = softmax(x), lr = log rho; all at matched step sizes):
              plain      x+ = (1-b) x + b (lr + M(p)/tau)          on-policy damped update (= KL-regularized
                                                                    multiplicative weights / magnetic mirror descent)
              avg_const  mu+ = (1-eta) mu + eta BR(mu), BR(mu) = softmax(lr + M(mu)/tau), policy = BR(mu)
              avg_harm   same with eta_t = 1/(t+2)   (sample from the uniform average of all past policies)
              avg_pow    same with eta_t = (t+1)^-0.7
              nashmd     q = softmax((1-eta tau) x + eta tau lr);  x+ = log q + eta M(q)      (Munos et al. 2024)
              omwu       xb+ = (1-eta tau) x + eta(tau lr + M(pb));  x+ = (1-eta tau) x + eta(tau lr + M(pb+))
              eg         xb = (1-eta tau) x + eta(tau lr + M(p));     x+ = (1-eta tau) x + eta(tau lr + M(pb))
                         (policy extragradient "PU", Cen et al. 2021; 2 signal queries per step)
              sppo       x+ = x + eta M(p)  (Wu et al. 2024 as published: no KL to rho); last and average iterate
            Per run: theory label from the spectral radius of the map's Jacobian at its fixed point (numerical, on the
            centered subspace), observed label from a trajectory from a 1e-3 start whose horizon covers 30 e-folds of
            the slowest linear mode; and, from a size-1 start, signal queries until E_tau < 1e-6 (IPO signal) and
            until ||p - p_fix||_1 < 1e-6, plus the limit point (E_0, E_tau, distances to p_tau*, DPO fixed point,
            maximal lottery).
  flow      Two-timescale explicit reward learning (problem.md sec. 2) inside the T4(c) window, with each fix
            written as a modification of the flow:
              plain      r' = -alpha g(r, p),   x' = Pi(lr + r/tau) - x
              nashmix    r' = -alpha g(r, q),   q = softmax((1-beta) x + beta lr)   (Nash-MD geometric mixture sampling)
              optimistic x' = Pi(lr + (r + gamma r')/tau) - x                       (policy reads an extrapolated reward)
              avg        r' = -alpha g(r, mu),  mu' = (p - mu)/(1+t)               (sample from the average of past policies)
"""
import argparse
import csv
import json
import math
import os
import sys
import time
import traceback
from multiprocessing import Pool

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import linprog, root
from scipy.special import expit, logsumexp

OUT = os.environ.get("LOOP_RUN_DIR", "out_n15")
os.makedirs(OUT, exist_ok=True)
ALPHAS = np.logspace(-2, 4, 25)


# ----------------------------------------------------------------------------- matrices
def f1_matrix(n, c):
    A = np.zeros((n, n))
    for i in range(n):
        for d in range(1, (n - 1) // 2 + 1):
            A[i, (i + d) % n] = c
            A[(i + d) % n, i] = -c
    return A + 0.5


def f2_matrix(c12, c23, c31):
    A = np.array([[0, c12, -c31], [-c12, 0, c23], [c31, -c23, 0]], float)
    return A + 0.5


def f3_matrix(n, w, s=1.0):
    """Same convention as sim/n02/block2.py: three BT voter groups; group g has utilities v (evenly spaced in
    [-s, s]) rotated by round(g n / 3)."""
    v = s * np.linspace(1, -1, n)
    P = np.zeros((n, n))
    for g, wg in enumerate(w):
        u = np.roll(v, int(round(g * n / 3)))
        P += wg * expit(u[:, None] - u[None, :])
    np.fill_diagonal(P, 0.5)
    return P


WEIGHTS = {"eq": (1 / 3, 1 / 3, 1 / 3), "w40": (0.4, 0.35, 0.25), "w50": (0.5, 0.3, 0.2)}
F1_C = (0.05, 0.1, 0.2, 0.3, 0.45)


def beta_max(P):
    return float(np.max(np.abs(np.linalg.eigvals(P - 0.5).imag)))


def t4c_window(n, beta, tau):
    """Unstable alpha interval of T4(c) or None."""
    om = 4 * beta / (n * tau)
    if om <= 2:
        return None
    lo = ((om ** 2 - 2) - om * math.sqrt(om ** 2 - 4)) / 2
    hi = ((om ** 2 - 2) + om * math.sqrt(om ** 2 - 4)) / 2
    return 4 * n * lo, 4 * n * hi


def matrices(family, ns=None):
    out = []
    if family == "F1":
        for n in (ns or (3, 5, 9)):
            for c in F1_C:
                out.append((f"F1_n{n}_c{c:g}", f1_matrix(n, c)))
    elif family == "F2":
        seen = []
        for a in (0.1, 0.3):
            for b in (0.1, 0.3):
                for c in (0.1, 0.3):
                    if not (a == b == c):
                        out.append((f"F2_{a:g}_{b:g}_{c:g}", f2_matrix(a, b, c)))
        out.append(("F2_0.05_0.2_0.45", f2_matrix(0.05, 0.2, 0.45)))
    elif family == "F3":
        for n in (ns or (3, 5)):
            for k, w in WEIGHTS.items():
                out.append((f"F3_n{n}_{k}", f3_matrix(n, w)))
    return out


def cyclic_share(P):
    n = len(P)
    Y = np.log(P) - np.log(1 - P)
    rows, y = [], []
    for i in range(n):
        for j in range(i + 1, n):
            e = np.zeros(n); e[i] = 1; e[j] = -1
            rows.append(e); y.append(Y[i, j])
    G = np.array(rows); y = np.array(y)
    s = np.linalg.lstsq(G, y, rcond=None)[0]
    res = y - G @ s
    return float(res @ res / max(y @ y, 1e-300))


# ----------------------------------------------------------------------------- basics
def sm(x):
    z = np.exp(x - x.max())
    return z / z.sum()


def cen(x):
    return x - x.mean()


def E_tau(p, A, tau, rho):
    lr = np.log(rho)
    return float(tau * logsumexp(lr + A @ p / tau) + tau * np.sum(p * (np.log(np.maximum(p, 1e-300)) - lr)))


def E_0(p, A):
    return float(np.max(A @ p))


def kl(a, b):
    a = np.maximum(a, 1e-300); b = np.maximum(b, 1e-300)
    return float(np.sum(a * (np.log(a) - np.log(b))))


class BT:
    """Newton solver for the centered BT minimizer r*(q) (problem.md sec. 2), warm-started."""

    def __init__(self, P):
        self.P = P
        self.n = len(P)
        self.r = np.zeros(self.n)
        self.V = np.linalg.qr(np.eye(self.n) - 1.0 / self.n)[0][:, : self.n - 1]
        self.fail = 0

    def __call__(self, q, r0=None):
        r = self.r.copy() if r0 is None else r0.copy()
        P = self.P
        for it in range(60):
            S = expit(r[:, None] - r[None, :])
            g = q * ((S - P) @ q)
            gn = np.max(np.abs(g))
            if gn < 1e-15 or (it > 0 and gn < 1e-13 * max(q.min(), 1e-12)):
                break
            W = q[:, None] * q[None, :] * S * (1 - S)
            np.fill_diagonal(W, 0.0)
            H = np.diag(W.sum(1)) - W
            # theory.md C8: H is a Laplacian (singular along 1); solve on the centered subspace by least squares
            V = self.V
            d = V @ np.linalg.lstsq(V.T @ H @ V, -(V.T @ g), rcond=1e-14)[0]
            m = np.max(np.abs(d))
            if m > 2.0:
                d *= 2.0 / m
            r = r + d
            r -= r.mean()
        else:
            self.fail += 1
        self.r = r
        return r


def make_signal(kind, P):
    A = P - 0.5
    if kind == "ipo":
        return (lambda q: A @ q), None
    bt = BT(P)
    return (lambda q: bt(q)), bt


def max_lottery(A):
    """Maximal lottery (symmetric zero-sum Nash) by LP: max v s.t. A^T p >= v ... (skew A: p^T A >= 0)."""
    n = len(A)
    # variables p (n), v; maximize v s.t. (A^T p)_j >= v  ->  -A^T p + v <= 0 ; but A skew => use -A p? use payoff q^T A p
    # p is Nash iff max_i (A p)_i <= 0. minimize t s.t. A p <= t, sum p = 1, p >= 0.
    c = np.zeros(n + 1); c[-1] = 1
    A_ub = np.hstack([A, -np.ones((n, 1))]); b_ub = np.zeros(n)
    A_eq = np.hstack([np.ones((1, n)), np.zeros((1, 1))]); b_eq = [1.0]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=[(0, None)] * n + [(None, None)])
    return res.x[:n]


def basis(n):
    V = np.linalg.qr(np.eye(n) - 1.0 / n)[0][:, : n - 1]
    return V


def fixed_direction(n):
    v = np.random.default_rng(0).normal(size=n)
    v = cen(v)
    return v / np.linalg.norm(v)


# ----------------------------------------------------------------------------- fixed points
def signal_fixed_point(M, tau, lr, n):
    """Solve x = Pi(lr + M(softmax x)/tau): averaged iteration (T5, stable) then Newton-type polish."""
    mu = np.ones(n) / n
    for t in range(4000):
        br = sm(lr + M(mu) / tau)
        mu = mu + (br - mu) / (t + 2) ** 0.7
    x0 = cen(lr + M(mu) / tau)
    f = lambda x: cen(x - lr - M(sm(x)) / tau)
    s = root(f, x0, method="hybr", tol=1e-14)
    x = s.x if np.max(np.abs(f(s.x))) < np.max(np.abs(f(x0))) else x0
    return cen(x), float(np.max(np.abs(f(x))))


def nashmd_fixed_point(M, tau, lr, eta, x0):
    b = eta * tau
    f = lambda x: cen(x - lr - M(sm((1 - b) * x + b * lr)) / tau)
    s = root(f, x0, method="hybr", tol=1e-14)
    return cen(s.x), float(np.max(np.abs(f(s.x))))


def sppo_fixed_point(M, x0):
    f = lambda x: cen(M(sm(x)))
    try:
        s = root(f, x0, method="hybr", tol=1e-14)
        return cen(s.x), float(np.max(np.abs(f(s.x))))
    except Exception:
        return x0, float("inf")


# ----------------------------------------------------------------------------- discrete methods
class Method:
    """A discrete iteration with state z (array), map step(z, t) -> z, policy(z) -> p, and queries per step."""

    def __init__(self, name, M, tau, lr, step):
        self.name, self.M, self.tau, self.lr, self.step_size = name, M, tau, lr, step
        self.n = len(lr)
        self.qps = 2 if name == "eg" else 1

    # state layouts: x (n) for plain/nashmd/eg/sppo; mu (n) for avg_*; (x, xb) (2n) for omwu
    def init(self, x0):
        if self.name.startswith("avg"):
            return sm(x0)
        if self.name == "omwu":
            return np.concatenate([x0, x0])
        return x0.copy()

    def policy(self, z):
        n = self.n
        if self.name.startswith("avg"):
            return sm(self.lr + self.M(z) / self.tau)
        return sm(z[:n])

    def state_policy(self, z):
        """Point used for the distance-to-fixed-point label (mu for averaging, else the policy)."""
        if self.name.startswith("avg"):
            return z
        return sm(z[: self.n])

    def step(self, z, t):
        nm, M, tau, lr, s, n = self.name, self.M, self.tau, self.lr, self.step_size, self.n
        if nm == "plain":
            return cen((1 - s) * z + s * (lr + M(sm(z)) / tau))
        if nm.startswith("avg"):
            eta = s if nm == "avg_const" else (1.0 / (t + 2) if nm == "avg_harm" else (t + 1.0) ** -0.7)
            br = sm(lr + M(z) / tau)
            return (1 - eta) * z + eta * br
        if nm == "nashmd":
            b = s * tau
            xm = cen((1 - b) * z + b * lr)
            q = sm(xm)
            return cen(np.log(q) + s * M(q))
        if nm == "omwu":
            x, xb = z[:n], z[n:]
            a = 1 - s * tau
            xb1 = cen(a * x + s * (tau * lr + M(sm(xb))))
            x1 = cen(a * x + s * (tau * lr + M(sm(xb1))))
            return np.concatenate([x1, xb1])
        if nm == "eg":
            a = 1 - s * tau
            xb = cen(a * z + s * (tau * lr + M(sm(z))))
            return cen(a * z + s * (tau * lr + M(sm(xb))))
        if nm == "sppo":
            return cen(z + s * M(sm(z)))
        raise KeyError(nm)


def fixed_state(meth, xfix):
    """State at the method's fixed point given its policy logits."""
    if meth.name.startswith("avg"):
        return sm(xfix)
    if meth.name == "omwu":
        return np.concatenate([xfix, xfix])
    return xfix.copy()


def map_radius(meth, zs):
    """Spectral radius of the Jacobian of the (centered) map at zs, on the tangent / centered subspace."""
    n = meth.n
    V = basis(n)
    if meth.name == "omwu":
        B = np.zeros((2 * n, 2 * (n - 1))); B[:n, : n - 1] = V; B[n:, n - 1:] = V
    else:
        B = V
    k = B.shape[1]
    J = np.zeros((k, k))
    eps = 1e-6
    t_big = 10 ** 9  # decreasing-step methods are not evaluated here
    for j in range(k):
        d = B[:, j] * eps
        fp = meth.step(zs + d, t_big); fm = meth.step(zs - d, t_big)
        J[:, j] = B.T @ (fp - fm) / (2 * eps)
    ev = np.linalg.eigvals(J)
    return float(np.max(np.abs(ev)))


def run_traj(meth, z0, T, pfix, stop_d=None, A=None, rho=None, tau=None, target_eps=1e-6, track_tail=True,
             boundary=None):
    """Iterate; returns final state and diagnostics. Distance uses the state's policy vs pfix (l1)."""
    z = z0
    d0 = float(np.abs(meth.state_policy(z) - pfix).sum())
    tail0 = int(0.8 * T)
    lo = hi = None
    t_E = t_d = None
    pbar = np.zeros(meth.n); nbar = 0
    status = "ok"
    t = 0
    for t in range(T):
        z = meth.step(z, t)
        if not np.all(np.isfinite(z)):
            status = "nonfinite"; break
        ps = meth.state_policy(z)
        if boundary is not None and ps.min() < boundary:
            status = "boundary"; break
        d = float(np.abs(ps - pfix).sum())
        if A is not None:
            if meth.name == "sppo":
                pbar += ps; nbar += 1
            if t_d is None and d < target_eps:
                t_d = t + 1
            if t_d is not None and d >= target_eps:
                t_d = None
            if (t % 5 == 0 or t_d is not None) and t_E is None:
                p = meth.policy(z)
                if E_tau(p, A, tau, rho) < target_eps:
                    t_E = t + 1
            if stop_d is not None and d < stop_d:
                break
        if track_tail and t >= tail0:
            if lo is None:
                lo = ps.copy(); hi = ps.copy()
            else:
                np.minimum(lo, ps, out=lo); np.maximum(hi, ps, out=hi)
    dT = float(np.abs(meth.state_policy(z) - pfix).sum())
    amp = float(np.max(hi - lo)) if lo is not None else float("nan")
    out = dict(z=z, d0=d0, dT=dT, amp=amp, iters=t + 1, status=status, t_E=t_E, t_d=t_d)
    if nbar:
        out["pbar"] = pbar / nbar
    return out


def run_discrete_task(task):
    try:
        return _run_discrete_task(task)
    except Exception as e:  # report, do not hide
        return dict(task=task["key"], error=repr(e), tb=traceback.format_exc()[-1500:])


def _run_discrete_task(task):
    P = np.array(task["P"]); n = len(P); A = P - 0.5
    tau, sig, mname, step = task["tau"], task["signal"], task["method"], task["step"]
    rho = np.ones(n) / n; lr = np.log(rho)
    M, bt = make_signal(sig, P)
    cap = task["cap"]
    xsig = np.array(task["xsig"])  # signal fixed point (p_tau* for IPO, DPO fixed point for DPO)
    meth = Method(mname, M, tau, lr, step)
    # method fixed point
    pred = "unknown"; radius = float("nan"); fres = 0.0
    if mname == "nashmd":
        xfix, fres = nashmd_fixed_point(M, tau, lr, step, xsig)
    elif mname == "sppo":
        x0 = np.array(task["xml"]) if task.get("xml") is not None else xsig
        xfix, fres = sppo_fixed_point(M, x0)
    else:
        xfix = xsig
    pfix = sm(xfix)
    if mname in ("avg_harm", "avg_pow"):
        pred = "converged"
    elif fres < 1e-9 and pfix.min() > 1e-8:
        zs = fixed_state(meth, xfix)
        radius = map_radius(meth, zs)
        pred = "converged" if radius < 1 else "not_converged"
    v = fixed_direction(n)
    # ---- label run, small start
    if mname in ("avg_harm", "avg_pow"):
        T = cap; slow = False
    elif np.isfinite(radius) and radius < 1:
        need = 30.0 / max(-math.log(radius), 1e-300)
        T = int(min(cap, max(200, math.ceil(need)))); slow = need > cap
    elif np.isfinite(radius):
        need = 30.0 / max(math.log(radius), 1e-300) + 2000
        T = int(min(cap, max(2000, math.ceil(need)))); slow = need > cap
    else:
        T = min(cap, 20000); slow = False
    bnd = 1e-12 if sig == "dpo" else None
    z0 = meth.init(xfix + 1e-3 * v)
    if bt is not None:
        bt.r = np.zeros(n)
    rs = run_traj(meth, z0, T, pfix, boundary=bnd)
    if mname in ("avg_harm", "avg_pow"):
        obs = "converged" if (rs["dT"] < 1e-5 and rs["status"] == "ok") else "not_converged"
    else:
        obs = "converged" if (rs["status"] == "ok" and rs["dT"] <= rs["d0"] * math.exp(-10)) else "not_converged"
    # ---- speed / limit run, size-1 start
    if bt is not None:
        bt.r = np.zeros(n)
    z1 = meth.init(xsig + 1.0 * v)
    rl = run_traj(meth, z1, cap, sm(xfix) if pred != "unknown" else sm(xsig), stop_d=1e-11, A=A, rho=rho,
                  tau=tau, track_tail=False, boundary=bnd)
    pT = meth.policy(rl["z"])
    pts = np.array(task["p_tau"]); pD = np.array(task["p_dpo"]); pml = np.array(task["p_ml"])
    row = dict(cell=task["cell"], family=task["family"], n=n, tau=tau, signal=sig, method=mname, step=step,
               paper_step=task.get("paper", False), pred=pred, radius=radius, fix_residual=fres,
               fix_dist_to_signal_fp=float(np.abs(pfix - sm(xsig)).sum()),
               label_T=T, slow=slow, obs=obs, small_d0=rs["d0"], small_dT=rs["dT"], small_status=rs["status"],
               osc_amp=rs["amp"],
               queries_to_Etau=(rl["t_E"] * meth.qps if rl["t_E"] else None),
               queries_to_fix=(rl["t_d"] * meth.qps if rl["t_d"] else None),
               large_iters=rl["iters"], large_status=rl["status"],
               lim_E0=E_0(pT, A), lim_Etau=E_tau(pT, A, tau, rho),
               lim_d_ptau=float(np.abs(pT - pts).sum()), lim_d_pdpo=float(np.abs(pT - pD).sum()),
               lim_d_ml=float(np.abs(pT - pml).sum()), lim_d_fix=float(np.abs(pT - pfix).sum()),
               bt_fail=(bt.fail if bt is not None else 0))
    if "pbar" in rl:
        pb = rl["pbar"]
        row.update(avg_E0=E_0(pb, A), avg_Etau=E_tau(pb, A, tau, rho), avg_d_ml=float(np.abs(pb - pml).sum()),
                   avg_d_ptau=float(np.abs(pb - pts).sum()))
    return row


# ----------------------------------------------------------------------------- discrete mode
def step_grid(method, tau, P, cap, n):
    Amax = float(np.max(np.abs(P - 0.5)))
    if method in ("plain", "avg_const"):
        return [(float(s), False) for s in np.logspace(-3, 0, 13)]
    if method == "nashmd":
        g = [(float(b / tau), False) for b in np.logspace(-3, math.log10(0.9), 13)]
        return g + [(math.log(cap) / (tau * cap), True)]  # Munos et al. 2024: eta = log T / (tau T)
    if method in ("omwu", "eg"):
        g = [(float(e), False) for e in np.logspace(-2, 2, 17) if e * tau < 1]
        paper = 1.0 / (tau + 2 * Amax) if method == "eg" else 1.0 / (2 * tau + 4 * Amax)
        return g + [(paper, True)]
    if method == "sppo":
        g = [(float(e), False) for e in np.logspace(-2, 3, 11)]
        return g + [(math.sqrt(8 * math.log(n) / cap), True)]  # Hedge / SPPO theory step for horizon T
    if method in ("avg_harm", "avg_pow"):
        return [(0.0, True)]
    raise KeyError(method)


METHODS = ("plain", "avg_const", "avg_harm", "avg_pow", "nashmd", "omwu", "eg", "sppo")
PUBLISHED = ("nashmd", "omwu", "eg", "sppo")
AVERAGING = ("avg_const", "avg_harm", "avg_pow")


def window_cells(family, ns, taus):
    cells = []
    for name, P in matrices(family, ns):
        for tau in taus:
            if family == "F1":
                n = len(P)
                if t4c_window(n, beta_max(P), tau) is None:
                    continue
            cells.append((f"{name}_tau{tau:g}", family, P, tau))
    return cells


def progress(frac, metrics=None):
    with open(os.path.join(OUT, "progress.jsonl"), "a") as f:
        f.write(json.dumps({"fraction": round(frac, 4), "metrics": metrics or {}}) + "\n")


def prep_cell(args):
    cell, family, P, tau, signal = args
    n = len(P); A = P - 0.5; rho = np.ones(n) / n; lr = np.log(rho)
    Mi, _ = make_signal("ipo", P)
    Md, _ = make_signal("dpo", P)
    xi, ri = signal_fixed_point(Mi, tau, lr, n)
    xd, rd = signal_fixed_point(Md, tau, lr, n)
    pml = max_lottery(A)
    xml = cen(np.log(np.maximum(pml, 1e-300))) if pml.min() > 1e-9 else None
    xsig = xi if signal == "ipo" else xd
    return dict(cell=cell, family=family, P=P.tolist(), tau=tau, signal=signal, xsig=xsig.tolist(),
                p_tau=sm(xi).tolist(), p_dpo=sm(xd).tolist(), p_ml=pml.tolist(),
                xml=(xml.tolist() if xml is not None else None), res_ipo=ri, res_dpo=rd,
                kappa=cyclic_share(P), ml_interior=bool(pml.min() > 1e-9))


def summarize_discrete(rows, cells_meta, extra):
    good = [r for r in rows if "error" not in r]
    errs = [r for r in rows if "error" in r]
    lab = [r for r in good if r["pred"] != "unknown"]
    nonslow = [r for r in lab if not r["slow"]]
    agree = [r["pred"] == r["obs"] for r in nonslow]
    slow = [r for r in lab if r["slow"]]
    n_lab = len(nonslow)
    la = float(np.mean(agree)) if agree else float("nan")
    la_lo = (sum(agree)) / max(1, n_lab + len(slow))
    la_hi = (sum(agree) + len(slow)) / max(1, n_lab + len(slow))
    # speed: per cell, best queries per method family
    metric_key = "queries_to_Etau"
    cells = sorted(set(r["cell"] for r in good))
    best = {}
    for c in cells:
        for m in METHODS:
            qs = [r[metric_key] if r["signal"] == "ipo" else r["queries_to_fix"]
                  for r in good if r["cell"] == c and r["method"] == m]
            qs = [q for q in qs if q is not None]
            best[(c, m)] = min(qs) if qs else None
    def med(m):
        v = [best[(c, m)] for c in cells if best[(c, m)] is not None]
        return float(np.median(v)) if v else None
    avg_wins = []; speedups = []; winners = {}
    for c in cells:
        a = [best[(c, m)] for m in AVERAGING if best[(c, m)] is not None]
        p = [best[(c, m)] for m in PUBLISHED if best[(c, m)] is not None]
        abest = min(a) if a else math.inf
        pbest = min(p) if p else math.inf
        avg_wins.append(abest <= pbest)
        if math.isfinite(abest) and math.isfinite(pbest):
            speedups.append(abest / pbest)
        wm = min(METHODS, key=lambda m: best[(c, m)] if best[(c, m)] is not None else math.inf)
        winners[wm] = winners.get(wm, 0) + 1
    metrics = dict(label_agreement=la, label_agreement_lo=la_lo, label_agreement_hi=la_hi, n_labeled=n_lab,
                   n_slow=len(slow), n_runs=len(good), n_errors=len(errs),
                   avg_at_least_as_fast_share=float(np.mean(avg_wins)) if avg_wins else float("nan"),
                   published_speedup_median=float(np.median(speedups)) if speedups else float("nan"),
                   n_cells=len(cells))
    for m in METHODS:
        metrics[f"q_med_{m}"] = med(m)
        metrics[f"reach_share_{m}"] = float(np.mean([best[(c, m)] is not None for c in cells])) if cells else 0.0
    for m in METHODS:
        metrics[f"winner_count_{m}"] = winners.get(m, 0)
    # paper-step runs
    for m in PUBLISHED + ("avg_harm", "avg_pow"):
        pr = [r for r in good if r["method"] == m and r["paper_step"]]
        if pr:
            k = "queries_to_Etau" if pr[0]["signal"] == "ipo" else "queries_to_fix"
            metrics[f"paperstep_reach_share_{m}"] = float(np.mean([r[k] is not None for r in pr]))
            metrics[f"paperstep_lim_Etau_med_{m}"] = float(np.median([r["lim_Etau"] for r in pr]))
    # Nash-MD bias of the limit point at constant step
    nm = [r for r in good if r["method"] == "nashmd" and r["pred"] == "converged"]
    if nm:
        metrics["nashmd_fix_bias_med"] = float(np.median([r["fix_dist_to_signal_fp"] for r in nm]))
    plain1 = [r for r in good if r["method"] == "plain" and abs(r["step"] - 1) < 1e-12]
    nonconv = [r["osc_amp"] for r in lab if r["obs"] == "not_converged" and np.isfinite(r["osc_amp"])]
    state = dict(
        exploitability_E0=float(np.median([r["lim_E0"] for r in good])) if good else None,
        regularized_gap_Etau=float(np.median([r["lim_Etau"] for r in good])) if good else None,
        max_real_eigenvalue=float(max([math.log(r["radius"]) for r in plain1 if np.isfinite(r["radius"])] or [float("nan")])),
        oscillation_amplitude=float(np.median(nonconv)) if nonconv else 0.0,
        cyclic_share_kappa=float(np.mean([m["kappa"] for m in cells_meta])) if cells_meta else None,
    )
    disagree = [dict(cell=r["cell"], signal=r["signal"], method=r["method"], step=r["step"], radius=r["radius"],
                     pred=r["pred"], obs=r["obs"], d0=r["small_d0"], dT=r["small_dT"], status=r["small_status"])
                for r in nonslow if r["pred"] != r["obs"]]
    metrics.update(extra)
    return metrics, state, disagree, errs


def write_csv(rows, path):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys and k not in ("tb",):
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def mode_discrete(a):
    t0 = time.time()
    fams = a.family.split(",")
    ns = [int(x) for x in a.ns.split(",")] if a.ns else None
    taus = [float(x) for x in a.taus.split(",")]
    cells = []
    for fam in fams:
        cells += window_cells(fam, ns, taus)
    if a.smoke:
        cells = cells[:1]
    print(f"{len(cells)} cells, signal {a.signal}, workers {a.workers}", flush=True)
    with Pool(a.workers) as pool:
        metas = pool.map(prep_cell, [(c, f, P, tau, a.signal) for (c, f, P, tau) in cells])
    for m in metas:
        print(f"  {m['cell']}: fixed-point residuals ipo {m['res_ipo']:.1e} dpo {m['res_dpo']:.1e} "
              f"kappa {m['kappa']:.3f} ML interior {m['ml_interior']}", flush=True)
        if max(m["res_ipo"], m["res_dpo"]) > 1e-8:
            print(f"  WARNING fixed point residual large in {m['cell']}", flush=True)
    tasks = []
    for m in metas:
        P = np.array(m["P"]); n = len(P)
        for meth in (a.methods.split(",") if a.methods else METHODS):
            for step, paper in step_grid(meth, m["tau"], P, a.cap, n):
                if a.smoke and not paper and meth not in ("plain",):
                    continue
                t = dict(m); t.update(method=meth, step=step, paper=paper, cap=a.cap,
                                     key=f"{m['cell']}|{meth}|{step:.4g}")
                tasks.append(t)
    print(f"{len(tasks)} runs", flush=True)
    rows = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run_discrete_task, tasks, chunksize=1)):
            rows.append(r)
            if "error" in r:
                print("ERROR", r["task"], r["error"], r["tb"], flush=True)
            if (i + 1) % max(1, len(tasks) // 20) == 0:
                progress((i + 1) / len(tasks), {"done": i + 1})
    rows.sort(key=lambda r: (r.get("cell", ""), r.get("method", ""), r.get("step", 0)))
    tag = os.environ.get("LOOP_RUN_ID", "local")
    write_csv([r for r in rows if "error" not in r], os.path.join(OUT, f"n15_discrete_{a.signal}_{tag}.csv"))
    metrics, state, disagree, errs = summarize_discrete(rows, metas, {})
    hrs = (time.time() - t0) / 3600 * a.chips
    res = dict(metrics=metrics, state=state, cost=hrs, tracking_url="",
               disagreements=disagree[:200], errors=[e["task"] + " " + e["error"] for e in errs][:50],
               cells=[dict(cell=m["cell"], kappa=m["kappa"], p_tau=m["p_tau"], p_dpo=m["p_dpo"], p_ml=m["p_ml"])
                      for m in metas])
    json.dump(res, open(os.path.join(OUT, "result.json"), "w"), indent=1, default=float)
    print(json.dumps(metrics, indent=1, default=float))
    print(json.dumps(state, indent=1, default=float))
    if errs or not rows or not np.isfinite(metrics["label_agreement"]):
        sys.exit(2)


# ----------------------------------------------------------------------------- flow mode
def flow_rhs(P, alpha, tau, lr, method, par):
    n = len(P)

    def g(r, mu):
        S = expit(r[:, None] - r[None, :])
        return mu * ((S - P) @ mu)

    def rhs(t, z):
        r, x = z[:n], z[n:2 * n]
        p = sm(x)
        if method == "plain":
            dr = -alpha * g(r, p); y = lr + r / tau
        elif method == "nashmix":
            q = sm((1 - par) * x + par * lr)
            dr = -alpha * g(r, q); y = lr + r / tau
        elif method == "optimistic":
            dr = -alpha * g(r, p); y = lr + (r + par * dr) / tau
        elif method == "avg":
            mu = z[2 * n:]
            dr = -alpha * g(r, mu); y = lr + r / tau
            dmu = (p - mu) / (1.0 + t)
            return np.concatenate([dr, cen(y) - cen(x), dmu])
        return np.concatenate([dr, cen(y) - cen(x)])

    return rhs


def flow_fixed_point(P, tau, lr, method, par):
    n = len(P)
    bt = BT(P)
    if method == "nashmix":
        f = lambda x: cen(x - lr - bt(sm((1 - par) * x + par * lr)) / tau)
    else:
        f = lambda x: cen(x - lr - bt(sm(x)) / tau)
    Md = lambda q: bt(q)
    x0, _ = signal_fixed_point(Md, tau, lr, n)
    s = root(f, x0, method="hybr", tol=1e-14)
    x = cen(s.x)
    res = float(np.max(np.abs(f(x))))
    q = sm((1 - par) * x + par * lr) if method == "nashmix" else sm(x)
    r = BT(P)(q)
    return r, x, res


def flow_jac_maxre(rhs, z, n):
    V = basis(n)
    B = np.zeros((2 * n, 2 * (n - 1))); B[:n, : n - 1] = V; B[n:, n - 1:] = V
    k = B.shape[1]; J = np.zeros((k, k)); eps = 1e-6
    for j in range(k):
        d = B[:, j] * eps
        J[:, j] = B.T @ (rhs(0, z + d) - rhs(0, z - d)) / (2 * eps)
    return float(np.max(np.linalg.eigvals(J).real))


def run_flow_task(task):
    try:
        return _run_flow_task(task)
    except Exception as e:
        return dict(task=task["key"], error=repr(e), tb=traceback.format_exc()[-1500:])


def _run_flow_task(task):
    P = np.array(task["P"]); n = len(P); A = P - 0.5; tau = task["tau"]; alpha = task["alpha"]
    rho = np.ones(n) / n; lr = np.log(rho)
    method, par = task["method"], task["par"]
    rhs = flow_rhs(P, alpha, tau, lr, method, par)
    r_s, x_s, fres = flow_fixed_point(P, tau, lr, "nashmix" if method == "nashmix" else "plain", par)
    pfix = sm(x_s)
    v = fixed_direction(n)
    wall0 = time.time()
    if method == "avg":
        pred = "converged"; maxre = float("nan"); T = task["avg_T"]; slow = False
    else:
        zs = np.concatenate([r_s, x_s])
        maxre = flow_jac_maxre(rhs, zs, n)
        pred = "converged" if maxre < 0 else "not_converged"
        need = 30.0 / max(abs(maxre), 1e-300)
        T = float(min(task["T_cap"], max(100.0, need))); slow = need > task["T_cap"]

    def start(size):
        z = [r_s, x_s + size * v]
        if method == "avg":
            z.append(sm(x_s + size * v))
        return np.concatenate(z)

    def integ(z0, T, rtol, npts=4001):
        te = np.linspace(0, T, npts)
        sol = solve_ivp(rhs, (0, T), z0, method="LSODA", t_eval=te, rtol=rtol, atol=1e-13)
        return sol

    sol = integ(start(1e-3), T, 1e-9)
    ps = np.array([sm(sol.y[n:2 * n, k]) for k in range(sol.y.shape[1])])
    d = np.abs(ps - pfix).sum(1)
    k80 = int(0.8 * len(d))
    amp = float(np.max(ps[k80:].max(0) - ps[k80:].min(0))) if len(d) > 5 else float("nan")
    ok = sol.status == 0 and np.all(np.isfinite(sol.y))
    if method == "avg":
        obs = "converged" if (ok and d[-1] < 0.1 * d[0] and d[-1] <= d[k80:].max()) else "not_converged"
    else:
        obs = "converged" if (ok and d[-1] <= d[0] * math.exp(-10)) else "not_converged"
    # speed + limit from size-1 start
    Ts = task["T_speed"]
    sol2 = integ(start(1.0), Ts, 1e-10, npts=20001)
    p2 = np.array([sm(sol2.y[n:2 * n, k]) for k in range(sol2.y.shape[1])])
    d2 = np.abs(p2 - pfix).sum(1)
    E2 = np.array([E_tau(p, A, tau, rho) for p in p2[::10]])
    tt = sol2.t
    above = np.where(d2 >= 1e-6)[0]
    t_fix = None if len(above) and above[-1] == len(d2) - 1 else (float(tt[above[-1] + 1]) if len(above) else 0.0)
    aboveE = np.where(E2 >= 1e-6)[0]
    t_E = None if len(aboveE) and aboveE[-1] == len(E2) - 1 else (float(tt[::10][aboveE[-1] + 1]) if len(aboveE) else 0.0)
    pT = p2[-1]
    pts = np.array(task["p_tau"]); pD = np.array(task["p_dpo"]); pml = np.array(task["p_ml"])
    return dict(cell=task["cell"], family=task["family"], n=n, tau=tau, alpha=alpha, u=alpha / (4 * n),
                in_t4c_window=task["in_window"], method=method, par=par, pred=pred, max_real_eig=maxre,
                fix_residual=fres, fix_dist_to_dpo=float(np.abs(pfix - pD).sum()), label_T=T, slow=slow, obs=obs,
                small_d0=float(d[0]), small_dT=float(d[-1]), osc_amp=amp, solver_ok=bool(ok),
                time_to_fix=t_fix, time_to_Etau=t_E, lim_E0=E_0(pT, A), lim_Etau=E_tau(pT, A, tau, rho),
                lim_d_ptau=float(np.abs(pT - pts).sum()), lim_d_pdpo=float(np.abs(pT - pD).sum()),
                lim_d_ml=float(np.abs(pT - pml).sum()), wall=time.time() - wall0)


FLOW_METHODS = [("plain", 0.0)] + [("nashmix", b) for b in (0.1, 0.25, 0.5)] + \
               [("optimistic", g) for g in (0.25, 0.5, 1.0, 2.0)] + [("avg", 0.0)]


def mode_flow(a):
    t0 = time.time()
    fams = a.family.split(",")
    ns = [int(x) for x in a.ns.split(",")] if a.ns else None
    taus = [float(x) for x in a.taus.split(",")]
    base = []
    for fam in fams:
        for name, P in matrices(fam, ns):
            for tau in taus:
                n = len(P)
                w = t4c_window(n, beta_max(P), tau) if fam == "F1" else None
                if fam == "F1":
                    if w is None:
                        continue
                    al = [x for x in ALPHAS if w[0] < x < w[1]]
                else:
                    al = list(ALPHAS[::2])
                for x in al:
                    base.append((f"{name}_tau{tau:g}", fam, P, tau, float(x), w is not None and w[0] < x < w[1]))
    if a.smoke:
        base = base[:1]
    with Pool(a.workers) as pool:
        metas = pool.map(prep_cell, [(c, f, P, tau, "dpo") for (c, f, P, tau) in
                                     sorted({(b[0], b[1], id(b[2]), b[3]): (b[0], b[1], b[2], b[3]) for b in base}.values(),
                                            key=lambda z: z[0])])
    meta = {m["cell"]: m for m in metas}
    tasks = []
    for (cell, fam, P, tau, alpha, inw) in base:
        m = meta[cell]
        for meth, par in (FLOW_METHODS if not a.smoke else FLOW_METHODS[:2]):
            tasks.append(dict(cell=cell, family=fam, P=m["P"], tau=tau, alpha=alpha, in_window=inw, method=meth,
                              par=par, p_tau=m["p_tau"], p_dpo=m["p_dpo"], p_ml=m["p_ml"], T_cap=a.flow_cap,
                              T_speed=a.flow_speed_T, avg_T=a.flow_avg_T, key=f"{cell}|{alpha:.3g}|{meth}|{par}"))
    print(f"{len(tasks)} flow runs, workers {a.workers}", flush=True)
    rows = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run_flow_task, tasks, chunksize=1)):
            rows.append(r)
            if "error" in r:
                print("ERROR", r["task"], r["error"], r["tb"], flush=True)
            if (i + 1) % max(1, len(tasks) // 20) == 0:
                progress((i + 1) / len(tasks), {"done": i + 1})
    good = [r for r in rows if "error" not in r]; errs = [r for r in rows if "error" in r]
    good.sort(key=lambda r: (r["cell"], r["alpha"], r["method"], r["par"]))
    tag = os.environ.get("LOOP_RUN_ID", "local")
    write_csv(good, os.path.join(OUT, f"n15_flow_{tag}.csv"))
    lab = [r for r in good if r["pred"] != "unknown" and r["solver_ok"]]
    ns_ = [r for r in lab if not r["slow"]]; sl = [r for r in lab if r["slow"]]
    ag = [r["pred"] == r["obs"] for r in ns_]
    metrics = dict(label_agreement=float(np.mean(ag)) if ag else float("nan"),
                   label_agreement_lo=sum(ag) / max(1, len(ns_) + len(sl)),
                   label_agreement_hi=(sum(ag) + len(sl)) / max(1, len(ns_) + len(sl)),
                   n_labeled=len(ns_), n_slow=len(sl), n_runs=len(good), n_errors=len(errs))
    keys = sorted(set((r["method"], r["par"]) for r in good))
    cellal = sorted(set((r["cell"], r["alpha"]) for r in good))
    for (m, p) in keys:
        rr = [r for r in good if r["method"] == m and r["par"] == p]
        tag2 = f"{m}{p:g}" if m != "plain" and m != "avg" else m
        metrics[f"conv_share_{tag2}"] = float(np.mean([r["obs"] == "converged" for r in rr]))
        tf = [r["time_to_fix"] for r in rr if r["time_to_fix"] is not None]
        metrics[f"reach_share_{tag2}"] = len(tf) / max(1, len(rr))
        metrics[f"t_med_{tag2}"] = float(np.median(tf)) if tf else None
        metrics[f"lim_Etau_med_{tag2}"] = float(np.median([r["lim_Etau"] for r in rr]))
    # who is fastest per (cell, alpha)
    avg_wins = []
    for ca in cellal:
        rr = [r for r in good if (r["cell"], r["alpha"]) == ca]
        tav = [r["time_to_fix"] for r in rr if r["method"] == "avg" and r["time_to_fix"] is not None]
        tpub = [r["time_to_fix"] for r in rr if r["method"] in ("nashmix", "optimistic") and r["time_to_fix"] is not None]
        avg_wins.append((min(tav) if tav else math.inf) <= (min(tpub) if tpub else math.inf))
    metrics["avg_at_least_as_fast_share"] = float(np.mean(avg_wins)) if avg_wins else float("nan")
    inw = [r for r in good if r["in_t4c_window"]]
    metrics["n_window_cells"] = len(set((r["cell"], r["alpha"]) for r in inw))
    for (m, p) in keys:
        rr = [r for r in inw if r["method"] == m and r["par"] == p]
        if rr:
            tag2 = f"{m}{p:g}" if m != "plain" and m != "avg" else m
            metrics[f"window_conv_share_{tag2}"] = float(np.mean([r["obs"] == "converged" for r in rr]))
    plain = [r for r in good if r["method"] == "plain"]
    nonconv = [r["osc_amp"] for r in lab if r["obs"] == "not_converged" and np.isfinite(r["osc_amp"])]
    state = dict(exploitability_E0=float(np.median([r["lim_E0"] for r in good])) if good else None,
                 regularized_gap_Etau=float(np.median([r["lim_Etau"] for r in good])) if good else None,
                 max_real_eigenvalue=float(max([r["max_real_eig"] for r in plain] or [float("nan")])),
                 oscillation_amplitude=float(np.median(nonconv)) if nonconv else 0.0,
                 cyclic_share_kappa=float(np.mean([m["kappa"] for m in metas])) if metas else None)
    disagree = [dict(cell=r["cell"], alpha=r["alpha"], method=r["method"], par=r["par"], maxre=r["max_real_eig"],
                     pred=r["pred"], obs=r["obs"], d0=r["small_d0"], dT=r["small_dT"]) for r in ns_ if r["pred"] != r["obs"]]
    res = dict(metrics=metrics, state=state, cost=(time.time() - t0) / 3600 * a.chips, tracking_url="",
               disagreements=disagree[:200], errors=[e["task"] + " " + e["error"] for e in errs][:50])
    json.dump(res, open(os.path.join(OUT, "result.json"), "w"), indent=1, default=float)
    print(json.dumps(metrics, indent=1, default=float))
    print(json.dumps(state, indent=1, default=float))
    if errs or not good or not np.isfinite(metrics["label_agreement"]):
        sys.exit(2)


# ----------------------------------------------------------------------------- control mode
def rand_P(rng, n, scale=0.45):
    U = rng.uniform(0.5 - scale, 0.5 + scale, (n, n))
    P = np.triu(U, 1); P = P + np.tril(1 - P.T, -1); np.fill_diagonal(P, 0.5)
    return P


def ctrl_nashmd(rng):
    """Munos et al. 2024 Thm 1 per-step inequality, exact preference oracle, rho = mu reference."""
    viol = 0; checks = 0; worst = -np.inf
    for k in range(40):
        n = int(rng.integers(3, 9)); P = rand_P(rng, n); A = P - 0.5
        rho = rng.dirichlet(np.ones(n) * 2); lr = np.log(rho)
        for tau in (0.05, 0.1, 0.3, 1.0):
            M = lambda q: A @ q
            xs, res = signal_fixed_point(M, tau, lr, n)
            ps = sm(xs)
            for eta in (0.01, 0.1, 0.5 / tau, 0.9 / tau, 3.0):
                if eta * tau >= 1:
                    continue
                x = cen(rng.normal(size=n) * 2)
                for t in range(300):
                    b = eta * tau
                    q = sm(cen((1 - b) * x + b * lr))
                    x1 = cen(np.log(q) + eta * (A @ q + 0.5))
                    lhs = kl(ps, sm(x1)); rhs = (1 - eta * tau) * kl(ps, sm(x)) + 2 * eta ** 2
                    checks += 1
                    worst = max(worst, lhs - rhs)
                    if lhs > rhs + 1e-10:
                        viol += 1
                    x = x1
    return dict(nashmd_bound_checks=checks, nashmd_bound_violations=viol, nashmd_worst_slack=float(worst))


def ctrl_cen(rng):
    """Cen, Wei, Chi 2021: PU and OMWU on random entropy-regularized two-player zero-sum games.
    Claim checked: KL(z*||z_t) <= C (1 - eta tau)^t KL(z*||z_0) with C = 1 (PU), C = 2 (OMWU), and the measured
    asymptotic per-step contraction is at most 1 - eta tau."""
    out = {}
    for meth in ("pu", "omwu"):
        viol = 0; checks = 0; rate_ok = 0; runs = 0; rate_excess = -np.inf
        for k in range(30):
            m, n = int(rng.integers(2, 8)), int(rng.integers(2, 8))
            A = rng.uniform(-1, 1, (m, n)); Amax = np.max(np.abs(A))
            for tau in (0.01, 0.05, 0.1, 0.5):
                eta = 1 / (tau + 2 * Amax) if meth == "pu" else 1 / (2 * tau + 4 * Amax)
                # equilibrium: mu ~ exp(A nu / tau), nu ~ exp(-A^T mu / tau); solve with long PU at small step
                xm = np.zeros(m); xn = np.zeros(n)
                e2 = 1 / (tau + 2 * Amax)
                for t in range(200000):
                    a = 1 - e2 * tau
                    bm = a * xm + e2 * A @ sm(xn); bn = a * xn - e2 * A.T @ sm(xm)
                    nm_ = a * xm + e2 * A @ sm(bn); nn_ = a * xn - e2 * A.T @ sm(bm)
                    dd = np.max(np.abs(cen(nm_) - cen(xm))) + np.max(np.abs(cen(nn_) - cen(xn)))
                    xm, xn = cen(nm_), cen(nn_)
                    if dd < 1e-15:
                        break
                ms, ns_ = sm(xm), sm(xn)
                ym = cen(rng.normal(size=m) * 2); yn = cen(rng.normal(size=n) * 2)
                bym, byn = ym.copy(), yn.copy()
                K0 = kl(ms, sm(ym)) + kl(ns_, sm(yn))
                Ks = [K0]
                a = 1 - eta * tau
                for t in range(400):
                    if meth == "pu":
                        bm = a * ym + eta * A @ sm(yn); bn = a * yn - eta * A.T @ sm(ym)
                        ym, yn = cen(a * ym + eta * A @ sm(bn)), cen(a * yn - eta * A.T @ sm(bm))
                    else:
                        bm1 = a * ym + eta * A @ sm(byn); bn1 = a * yn - eta * A.T @ sm(bym)
                        ym, yn = cen(a * ym + eta * A @ sm(bn1)), cen(a * yn - eta * A.T @ sm(bm1))
                        bym, byn = bm1, bn1
                    K = kl(ms, sm(ym)) + kl(ns_, sm(yn))
                    Ks.append(K)
                    C = 1.0 if meth == "pu" else 2.0
                    checks += 1
                    if K > C * a ** (t + 1) * K0 + 1e-13:
                        viol += 1
                Ks = np.array(Ks)
                # measured asymptotic rate, read only on the stretch before KL first drops to 1e-10: kl() sums
                # a (log a - log b) with absolute round-off ~1e-16, so below ~1e-12 the curve is a noise plateau
                # whose ratio is ~1 (r0776 read it down to 1e-24 and failed 25% of runs that way)
                runs += 1
                below = np.where(Ks <= 1e-10)[0]
                i1 = (below[0] - 1) if len(below) else len(Ks) - 1
                if i1 >= 20:
                    i0 = i1 // 2
                    rate = (Ks[i1] / Ks[i0]) ** (1 / max(1, i1 - i0))
                    rate_excess = max(rate_excess, rate - a)
                    rate_ok += rate <= a + 1e-6
                else:
                    rate_ok += 1  # KL reached 1e-10 within 20 steps: faster than the bound
        out[f"cen_{meth}_rate_excess_max"] = float(rate_excess)
        out[f"cen_{meth}_bound_checks"] = checks
        out[f"cen_{meth}_bound_violations"] = viol
        out[f"cen_{meth}_rate_ok_share"] = rate_ok / max(1, runs)
    return out


def ctrl_sppo(rng):
    """Hedge bound behind SPPO's guarantee, and non-convergence of the last iterate on RPS."""
    viol = 0; checks = 0; ratios = []
    for k in range(20):
        n = int(rng.integers(3, 8)); P = rand_P(rng, n) if k else f1_matrix(3, 0.45); n = len(P); A = P - 0.5
        for T in (100, 1000, 10000):
            eta = math.sqrt(8 * math.log(n) / T)
            x = np.zeros(n); pbar = np.zeros(n)
            for t in range(T):
                p = sm(x); pbar += p; x = cen(x + eta * (A @ p + 0.5))
            pbar /= T
            e0 = E_0(pbar, A); bound = math.sqrt(math.log(n) / (2 * T))
            checks += 1; ratios.append(e0 / bound)
            viol += e0 > bound + 1e-12
    # last iterate on RPS diverges: KL(uniform || p_t) increases
    A = f1_matrix(3, 0.45) - 0.5; x = cen(np.array([0.1, 0.0, -0.05])); kls = []
    for t in range(20000):
        x = cen(x + 0.1 * (A @ sm(x))); kls.append(kl(np.ones(3) / 3, sm(x)))
    mono = bool(np.all(np.diff(kls) >= -1e-12))
    return dict(sppo_hedge_checks=checks, sppo_hedge_violations=int(viol), sppo_hedge_ratio_max=float(max(ratios)),
                sppo_last_iterate_kl_increasing=mono, sppo_last_iterate_kl_final=float(kls[-1]))


def ctrl_t5a(rng):
    viol = 0; checks = 0
    for k in range(12):
        n = int(rng.integers(3, 8)); P = rand_P(rng, n); A = P - 0.5
        rho = rng.dirichlet(np.ones(n) * 2); lr = np.log(rho)
        for tau in (0.05, 0.3):
            mu0 = rng.dirichlet(np.ones(n))
            rhs = lambda t, m: sm(lr + A @ m / tau) - m
            te = np.linspace(0, 12, 241)
            sol = solve_ivp(rhs, (0, 12), mu0, t_eval=te, rtol=1e-11, atol=1e-13, method="LSODA")
            E0 = E_tau(mu0, A, tau, rho)
            for t, k2 in zip(sol.t, range(sol.y.shape[1])):
                m = sol.y[:, k2]; m = m / m.sum()
                checks += 1
                if E_tau(m, A, tau, rho) > math.exp(-t) * E0 * (1 + 1e-6) + 1e-12:
                    viol += 1
    return dict(t5a_checks=checks, t5a_violations=viol)


def ctrl_jacobians():
    """Our numerical map / flow Jacobians vs T3 and T4(c) at the uniform point of F1."""
    err_map = 0.0; err_flow = 0.0; err_dpo = 0.0
    for n in (3, 5, 9):
        for c in (0.1, 0.3):
            P = f1_matrix(n, c); A = P - 0.5; beta = np.sort(np.abs(np.linalg.eigvals(A).imag))
            lr = np.log(np.ones(n) / n)
            for tau in (0.05, 0.1, 0.3):
                for b in (0.1, 0.5, 1.0):
                    for sig, fac in (("ipo", 1.0), ("dpo", 4.0)):
                        M, _ = make_signal(sig, P)
                        meth = Method("plain", M, tau, lr, b)
                        rad = map_radius(meth, np.zeros(n))
                        th = max(math.sqrt((1 - b) ** 2 + b ** 2 * (fac * bk) ** 2 / (n * tau) ** 2) for bk in beta)
                        e = abs(rad - th) / th
                        if sig == "ipo":
                            err_map = max(err_map, e)
                        else:
                            err_dpo = max(err_dpo, e)
                for alpha in (0.1, 4 * n, 1000.0):
                    rhs = flow_rhs(P, alpha, tau, lr, "plain", 0.0)
                    mr = flow_jac_maxre(rhs, np.zeros(2 * n), n)
                    # T4(c) per mode: (s+u)(s+1) = i u omega_k
                    u = alpha / (4 * n); th = -np.inf
                    for bk in beta:
                        om = 4 * bk / (n * tau)
                        s = np.roots([1, u + 1, u - 1j * u * om])
                        th = max(th, max(s.real))
                    err_flow = max(err_flow, abs(mr - th))
    return dict(jac_map_ipo_relerr=err_map, jac_map_dpo_relerr=err_dpo, jac_flow_abserr=err_flow)


def mode_control(a):
    t0 = time.time()
    rng = np.random.default_rng(0)
    jobs = [("nashmd", 1), ("cen", 2), ("sppo", 3), ("t5a", 4), ("jac", 5)]
    with Pool(min(a.workers, len(jobs))) as pool:
        outs = pool.map(_ctrl_job, jobs)
    m = {}
    for o in outs:
        m.update(o)
    claims = dict(
        nashmd=m["nashmd_bound_violations"] == 0,
        # the published claim (Cen, Wei, Chi 2021) is the envelope KL_t <= C (1 - eta tau)^t KL_0; the measured
        # asymptotic rate is reported (cen_*_rate_ok_share, cen_*_rate_excess_max) and is also required
        cen_pu=m["cen_pu_bound_violations"] == 0 and m["cen_pu_rate_ok_share"] == 1.0,
        cen_omwu=m["cen_omwu_bound_violations"] == 0 and m["cen_omwu_rate_ok_share"] == 1.0,
        sppo=m["sppo_hedge_violations"] == 0 and m["sppo_last_iterate_kl_increasing"],
        t5a=m["t5a_violations"] == 0,
        jacobians=max(m["jac_map_ipo_relerr"], m["jac_map_dpo_relerr"]) < 1e-4 and m["jac_flow_abserr"] < 1e-5,
    )
    m.update({f"claim_{k}": float(v) for k, v in claims.items()})
    m["controls_pass"] = float(np.mean(list(claims.values())))
    # label_agreement for the control arm: share of the known claims reproduced
    m["label_agreement"] = m["controls_pass"]
    res = dict(metrics=m, state=dict(), cost=(time.time() - t0) / 3600 * a.chips, tracking_url="")
    json.dump(res, open(os.path.join(OUT, "result.json"), "w"), indent=1, default=float)
    print(json.dumps(m, indent=1, default=float))


def _ctrl_job(j):
    name, seed = j
    rng = np.random.default_rng(seed)
    return {"nashmd": ctrl_nashmd, "cen": ctrl_cen, "sppo": ctrl_sppo, "t5a": ctrl_t5a}.get(
        name, lambda r: ctrl_jacobians())(rng)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["control", "discrete", "flow"])
    ap.add_argument("--signal", default="ipo")
    ap.add_argument("--family", default="F1")
    ap.add_argument("--ns", default="")
    ap.add_argument("--taus", default="0.05,0.1")
    ap.add_argument("--methods", default="")
    ap.add_argument("--cap", type=int, default=100000)
    ap.add_argument("--flow-cap", type=float, default=5e4)
    ap.add_argument("--flow-speed-T", type=float, default=3000.0)
    ap.add_argument("--flow-avg-T", type=float, default=3e4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chips", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    progress(0.0)
    {"control": mode_control, "discrete": mode_discrete, "flow": mode_flow}[a.mode](a)


if __name__ == "__main__":
    main()
