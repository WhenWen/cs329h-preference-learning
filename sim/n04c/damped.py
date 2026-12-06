"""n04c: damped IPO / DPO maps for general P (not only balanced tournaments).

Map (theory/problem.md section 2), centered logits x, p = softmax(x), mu = (1-lam) nu + lam p:
    x+ = (1-b) x + b * center(log rho + M(mu)/tau),   M = A mu (IPO) or r*(mu) (DPO, population BT fit).
Jacobian at a fixed point, on the centered subspace (U = orthonormal basis of 1-perp):
    J(b) = (1-b) I + b D,   D = U^T dM(mu) lam C_p U / tau,   C_p = diag p - p p^T.
Law under test (G7, derived from G2'): at lam = 1, D has purely imaginary spectrum +-i beta_k, so
    the fixed point is stable iff b < b_crit = 2 / (1 + beta_max^2).
For every (matrix, tau, algorithm) the script certifies the fixed point, computes D exactly (checked once against
central differences of the actual map), puts 25 log-spaced b on [b_crit/10, min(1, 10 b_crit)] plus edge probes
b_crit*(1 +- 0.05), (1 +- 0.01), and iterates the nonlinear map from x* + 1e-3 d (and x* + 1.0 d on the main grid),
d a fixed unit centered direction (default_rng(0)), for >= 30 e-folds of the slowest mode (C4).

usage: python sim/n04c/damped.py --families F2 --algos ipo --taus 0.05 0.1 0.3 --workers 8 --chips 1 --budget-h 1
"""
import argparse
import csv
import json
import os
import sys
import time
import zlib
from multiprocessing import Pool

import numpy as np
from scipy.optimize import root
from scipy.special import expit

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "t5"))
import core  # noqa: E402
from core import bt_fit_batch, dr_star, hodge_kappa, softmax, tangent_basis  # noqa: E402

CONV_DEV = 1e-9  # converged: final deviation from x* below this (>= 1e6 decay of the small start)
GROWTH = 100.0  # local instability confirmed: deviation reached 100x the small start
EFOLDS = 30.0
NEUTRAL = 1e-9  # |spectral radius - 1| below this: neutral cell, not scored
PROBES = (0.95, 0.99, 1.01, 1.05)


def run_dir():
    d = os.environ.get("LOOP_RUN_DIR", "./_run")
    os.makedirs(d, exist_ok=True)
    return d


def direction(n):
    d = np.random.default_rng(0).normal(size=n)
    d -= d.mean()
    return d / np.linalg.norm(d)


def bt_polish(P, MU, R):
    """One extra anchored Newton step on T1(a) after bt_fit_batch. Its residual tolerance (1e-13) leaves an
    r error of tol/min(sigma'), which the smoke run (r2142) saw as a 1e-9 floor in x when rewards are spread;
    one more Newton step takes the fit to rounding level."""
    m, n = MU.shape
    S = expit(R[:, :, None] - R[:, None, :])
    F = np.einsum("mij,mj->mi", S - P, MU)
    W = S * (1.0 - S)
    L = -W * MU[:, None, :]
    d = np.arange(n)
    L[:, d, d] += np.einsum("mij,mj->mi", W, MU)
    a = MU.argmax(1)
    k = np.arange(m)
    rhs = -F
    L[k, a, :] = 0.0
    L[k, a, a] = 1.0
    rhs[k, a] = 0.0
    try:
        step = np.linalg.solve(L, rhs[..., None])[..., 0]
    except np.linalg.LinAlgError:
        return R
    ok = np.isfinite(step).all(1) & (np.abs(step).max(1) < 1e-6)  # only a polish, never a large move
    R = R.copy()
    R[ok] += step[ok]
    return R - R.mean(1, keepdims=True)


def rho_of(kind, name, n):
    if kind == "uniform":
        return np.ones(n) / n
    return np.random.default_rng(zlib.crc32(name.encode())).dirichlet(2.0 * np.ones(n))


class System:
    def __init__(self, P, rho, tau, lam, algo):
        self.P = np.asarray(P, float)
        self.A = self.P - 0.5
        self.n = len(rho)
        self.rho, self.lr = rho, np.log(rho)
        self.nu = np.ones(self.n) / self.n
        self.tau, self.lam, self.algo = float(tau), float(lam), algo
        self.U = tangent_basis(self.n)
        self.bt_err = 0.0

    def mu(self, Pp):
        return (1 - self.lam) * self.nu + self.lam * Pp

    def M(self, MU, R0=None, tol=1e-13, maxit=60):
        """Returns (M, warm start, per-row BT residual before the polish step)."""
        if self.algo == "ipo":
            return MU @ self.A.T, None, np.zeros(MU.shape[0])
        R, err = bt_fit_batch(self.P, MU, R0, tol=tol, maxit=maxit)
        R = bt_polish(self.P, MU, R)
        if err.size:
            self.bt_err = max(self.bt_err, float(np.nanmax(err)))
        return R, R, err

    def target(self, X, R0=None, tol=1e-13, with_err=False):
        """center(log rho + M(mu(softmax X))/tau) for every row of X; returns (Y, warm start for next call)."""
        Pp = softmax(X)
        Mv, R, err = self.M(self.mu(Pp), R0, tol=tol)
        Y = self.lr + Mv / self.tau
        Y = Y - Y.mean(-1, keepdims=True)
        return (Y, R, err) if with_err else (Y, R)

    def D(self, x):
        """Exact tangent Jacobian of the target at x: U^T dM lam C_p U / tau."""
        p = softmax(x[None])[0]
        mu = self.mu(p)
        C = np.diag(p) - np.outer(p, p)
        if self.algo == "ipo":
            dM = self.A
        else:
            R = self.M(mu[None], tol=1e-14)[0]
            dM = dr_star(self.P, mu[None], R)[0]
        return self.U.T @ dM @ (self.lam * C) @ self.U / self.tau

    def D_fd(self, x, h=1e-6):
        cols = []
        for v in self.U.T:
            yp, _ = self.target((x + h * v)[None], tol=1e-15)
            ym, _ = self.target((x - h * v)[None], tol=1e-15)
            cols.append(self.U.T @ (yp[0] - ym[0]) / (2 * h))
        return np.column_stack(cols)

    def fixed_points(self, nstarts=8):
        U, n = self.U, self.n

        def G(y):
            t, _ = self.target((U @ y)[None], tol=1e-14)
            return y - U.T @ t[0]

        def JG(y):
            return np.eye(n - 1) - self.D(U @ y)

        rng = np.random.default_rng(1)
        starts = [np.zeros(n - 1), U.T @ self.target(np.zeros((1, n)))[0][0]]
        starts += [rng.normal(0, 3, n - 1) for _ in range(nstarts - 2)]
        found = []
        for y0 in starts:
            try:
                with np.errstate(all="ignore"):
                    sol = root(G, y0, jac=JG, method="hybr", options={"xtol": 1e-14})
                y = sol.x
                for _ in range(8):  # Newton polish
                    g = G(y)
                    if np.abs(g).max() < 1e-13:
                        break
                    y = y - np.linalg.solve(JG(y), g)
                g = float(np.abs(G(y)).max())
            except Exception:
                continue
            if not np.all(np.isfinite(y)) or g > 1e-10:
                continue
            x = U @ y
            p = softmax(x[None])[0]
            if any(np.abs(p - f["p"]).sum() < 1e-6 for f in found):
                continue
            found.append(dict(x=x, p=p, residual=g))
        return found

    def E0(self, p):
        return float((self.A @ p).max())

    def Etau(self, p):
        return float(core.Model(self.P, self.rho, self.tau, "ipo").E_tau(p[None])[0])


def b_grid(bc):
    lo, hi = bc / 10.0, min(1.0, 10.0 * bc)
    return np.exp(np.linspace(np.log(lo), np.log(hi), 25))


def spectral(ev, b):
    """Spectral radius of (1-b) I + b D from the eigenvalues ev of D."""
    return float(np.abs((1 - b) + b * ev).max())


def iterate(sys_, xs, rows, cap, deadline):
    """rows: list of dicts with b, scale. Iterates all rows in one batch; returns per-row records."""
    m, n = len(rows), sys_.n
    d = direction(n)
    b = np.array([r["b"] for r in rows])[:, None]
    s0 = np.array([r["scale"] for r in rows])
    budget = np.array([r["budget"] for r in rows])
    pstab = np.array([r["pred_stable"] for r in rows], dtype=bool)
    X = xs[None] + s0[:, None] * d[None]
    R = None
    if sys_.algo == "dpo":
        R = np.tile(sys_.M(sys_.mu(softmax(xs[None])), tol=1e-14)[0], (m, 1))
    floor = max(1e-12, 1e-13 * (1.0 + np.abs(xs).max()))
    bterr = np.zeros(m)
    dev = np.full(m, np.nan)
    maxdev = s0.copy()
    steps = np.zeros(m, int)
    status = np.array(["running"] * m, dtype=object)
    lo = np.full((m, n), np.inf)
    hi = np.full((m, n), -np.inf)
    t_first = {k: np.full(m, -1) for k in ("a", "b")}  # rate measurement crossing steps
    act = np.arange(m)
    k = 0
    while act.size:
        if time.time() > deadline:
            status[act] = "deadline"
            break
        Y, Rn, e = sys_.target(X[act], None if R is None else R[act], with_err=True)
        bterr[act] = np.maximum(bterr[act], np.nan_to_num(e, nan=np.inf))
        X[act] = (1 - b[act]) * X[act] + b[act] * Y
        if R is not None:
            R[act] = Rn
        k += 1
        dv = np.linalg.norm(X[act] - xs[None], axis=1)
        bad = ~np.isfinite(dv)
        dev[act] = dv
        steps[act] = k
        maxdev[act] = np.maximum(maxdev[act], np.where(bad, np.inf, dv))
        # rate crossings: stable rows from 1e-5 to 1e-8 (relative to the start), growth from 3x to 30x
        rel = dv / s0[act]
        ps = pstab[act]
        for key, thr_s, thr_u in (("a", 1e-2, 3.0), ("b", 1e-5, 30.0)):
            tf = t_first[key]
            hit = (tf[act] < 0) & (((rel < thr_s) & ps) | ((rel > thr_u) & ~ps))
            tf[act[hit]] = k
        tail = k >= 0.8 * budget[act]
        if tail.any():
            ta = act[tail]
            Pp = softmax(X[ta])
            lo[ta] = np.minimum(lo[ta], Pp)
            hi[ta] = np.maximum(hi[ta], Pp)
        done = bad | (dv < floor) | (k >= np.minimum(budget[act], cap))
        status[act[bad]] = "nonfinite"
        status[act[(dv < floor) & ~bad]] = "converged_early"
        status[act[(k >= budget[act]) & ~bad & (dv >= floor)]] = "budget"
        capped = (k >= cap) & (budget[act] > cap) & ~bad & (dv >= floor)
        status[act[capped]] = "capped"
        act = act[~done]
    out = []
    for i, r in enumerate(rows):
        rec = dict(steps_run=int(steps[i]), final_dev=float(dev[i]), max_dev=float(maxdev[i]), end=status[i],
                   bt_residual_max=float(bterr[i]), p_end=softmax(X[i:i+1])[0])
        rec["tail_amp"] = float((hi[i] - lo[i]).max()) if np.isfinite(hi[i]).all() else float("nan")
        ta, tb = t_first["a"][i], t_first["b"][i]
        if ta > 0 and tb > ta:
            rec["rate_meas"] = float(np.log(1e-3 if r["pred_stable"] else 10.0) / (tb - ta))
        else:
            rec["rate_meas"] = float("nan")
        out.append(rec)
    return out


def classify(rec, scale, pred_stable, conv_dev):
    """Trajectory label and whether the cell is resolved (C5)."""
    conv = np.isfinite(rec["final_dev"]) and rec["final_dev"] < conv_dev
    grew = rec["max_dev"] >= GROWTH * scale
    full = rec["end"] in ("converged_early", "budget", "nonfinite")
    label = "converged" if conv else "not_converged"
    # resolved: converged, or ran its full >= 30 e-fold horizon (C4) without converging; capped / deadline rows are
    # unresolved and count as failures in the strict number. Growth >= 100x is reported separately.
    resolved = conv or full
    return label, bool(resolved), bool(grew)


def run_task(task):
    name, P, meta, algo, tau, lam, rho_kind, cap, deadline = task
    n = len(P)
    t0 = time.time()
    sys_ = System(P, rho_of(rho_kind, name, n), tau, lam, algo)
    base = dict(system=name, family=meta["family"], kappa_family=meta.get("kappa", ""), n=n, algo=algo,
                tau=tau, lam=lam, rho=rho_kind, kappa=hodge_kappa(P))
    fps = sys_.fixed_points()
    if not fps:
        return dict(sysrow=dict(base, n_roots=0, error="no certified root"), cells=[])
    fp = fps[0]
    xs, p = fp["x"], fp["p"]
    D = sys_.D(xs)
    Dfd = sys_.D_fd(xs)
    jac_abs = float(np.abs(D - Dfd).max())
    jac_err = jac_abs / max(float(np.abs(D).max()), 1e-6)  # D ~ 0 exactly for BT DPO: avoid 0/0 (smoke r2177)
    ev = np.linalg.eigvals(D)
    normD = float(np.linalg.norm(D, 2))
    beta_max = float(np.abs(ev.imag).max()) if ev.size else 0.0
    max_re = float(np.abs(ev.real).max()) if ev.size else 0.0
    bc_law = 2.0 / (1.0 + beta_max ** 2)
    a = ev.real
    with np.errstate(divide="ignore", invalid="ignore"):
        lim = np.where(a < 1, 2 * (1 - a) / ((1 - a) ** 2 + ev.imag ** 2), 0.0)
    bc_exact = float(lim.min()) if lim.size else np.inf
    center = bc_law if lam == 1.0 else bc_exact
    sysrow = dict(base, n_roots=len(fps), root_residual=fp["residual"], min_p=float(p.min()),
                  E0=sys_.E0(p), Etau=sys_.Etau(p), beta_max=beta_max, max_abs_re_D=max_re,
                  rel_re_D=max_re / max(normD, 1e-300), normD=normD, b_crit_law=bc_law, b_crit_exact=bc_exact,
                  jac_fd_relerr=jac_err, jac_fd_abserr=jac_abs)
    if meta["family"] == "F1":
        Ub = sys_.U
        bA = float(np.abs(np.linalg.eigvals(Ub.T @ sys_.A @ Ub).imag).max())
        f = 1.0 if algo == "ipo" else 4.0
        bc_t3 = 2.0 / (1.0 + (f * lam * bA / (n * tau)) ** 2)
        sysrow.update(b_crit_T3=bc_t3, b_crit_T3_relerr=abs(bc_law - bc_t3) / bc_t3)
    rows = []
    for kind, bs in (("grid", b_grid(center)), ("probe", center * np.array(PROBES))):
        for bv in bs:
            rad = spectral(ev, bv)
            lr = abs(np.log(rad)) if rad > 0 else 50.0
            neutral = abs(rad - 1) < NEUTRAL
            need = int(np.ceil(EFOLDS / max(lr, 1e-300))) if not neutral else 2000
            for scale in ((1e-3, 1.0) if kind == "grid" else (1e-3,)):
                # >= 30 e-folds of the slowest mode beyond the start size; stable rows stop early at the
                # rounding floor, so the 1.5x margin costs nothing when they converge
                extra = np.log(scale / 1e-3) / max(lr, 1e-300)
                budget = int(max(1000, need + extra)) if neutral or rad >= 1 else int(max(1000, 1.5 * (need + extra)))
                rows.append(dict(kind=kind, b=float(bv), b_over_bcrit=float(bv / center), scale=scale,
                                 radius=rad, rate_pred=float(np.log(rad)) if rad > 0 else -50.0, neutral=neutral,
                                 pred_stable=bool(rad < 1), pred_law=bool(bv < bc_law),
                                 pred_exact=bool(bv < bc_exact), budget=budget, steps_needed=need))
    recs = iterate(sys_, xs, rows, cap, deadline)
    # converged: below 1e-9 relative to the logit scale (rounding in x grows with |x*|; smoke r2142)
    conv_dev = CONV_DEV * max(1.0, float(np.abs(xs).max()))
    sysrow["conv_dev"] = conv_dev
    cells = []
    for r, rec in zip(rows, recs):
        label, resolved, grew = classify(rec, r["scale"], r["pred_stable"], conv_dev)
        pred = "converged" if r["pred_stable"] else "not_converged"
        c = dict(base, **{k: v for k, v in r.items()}, **rec, label=label, resolved=resolved, grew100=grew,
                 agree=bool(resolved and label == pred), agree_law=bool(resolved and label == (
                     "converged" if r["pred_law"] else "not_converged")))
        cells.append(c)
    sysrow["seconds"] = time.time() - t0
    sysrow["bt_max_err"] = sys_.bt_err
    return dict(sysrow=sysrow, cells=cells)


def select(families, kappas, f4_per):
    out = []
    for name, P, meta in core.all_families():
        if meta["family"] not in families:
            continue
        if meta["family"] == "F4" and (meta["kappa"] not in kappas or meta["idx"] >= f4_per):
            continue
        out.append((name, P, meta))
    return out


def share(xs):
    xs = list(xs)
    return float(np.mean(xs)) if xs else float("nan")


def summarize(sysrows, cells, lam):
    main = [c for c in cells if c["kind"] == "grid" and c["scale"] == 1e-3 and not c["neutral"]]
    large = [c for c in cells if c["kind"] == "grid" and c["scale"] == 1.0 and not c["neutral"]]
    edge = [c for c in cells if c["kind"] == "probe" and not c["neutral"]]
    unst = [c for c in main if not c["pred_stable"]]
    st = [c for c in main if c["pred_stable"]]
    res = [c for c in main if c["resolved"]]
    rel = [abs(c["rate_meas"] - c["rate_pred"]) / abs(c["rate_pred"]) for c in main
           if np.isfinite(c["rate_meas"]) and c["rate_pred"] != 0]
    ok = [s for s in sysrows if s.get("n_roots", 0) > 0]
    m = dict(
        label_agreement=share(c["agree"] for c in main),
        label_agreement_resolved=share(c["agree"] for c in res),
        label_agreement_law=share(c["agree_law"] for c in main),
        local_instability_confirmed=share(c["grew100"] for c in unst),
        stable_converged=share(c["label"] == "converged" for c in st),
        label_agreement_large=share(c["agree"] for c in large),
        label_agreement_edge=share(c["agree"] for c in edge),
        label_agreement_edge_le1=share(c["agree"] for c in edge if c["b"] <= 1.0),
        law_vs_exact_label_mismatch=share(c["pred_law"] != c["pred_exact"] for c in main),
        n_cells=len(main), n_pred_unstable=len(unst), n_unresolved=len(main) - len(res),
        n_neutral=sum(c["neutral"] for c in cells), n_edge=len(edge), n_large=len(large),
        n_systems=len(sysrows), n_systems_no_root=len(sysrows) - len(ok),
        n_multi_root=sum(s["n_roots"] > 1 for s in ok),
        max_abs_re_D=max((s["max_abs_re_D"] for s in ok), default=float("nan")),
        max_rel_re_D=max((s["rel_re_D"] for s in ok), default=float("nan")),
        max_jacobian_entry_error=max((s["jac_fd_relerr"] for s in ok), default=float("nan")),
        max_root_residual=max((s["root_residual"] for s in ok), default=float("nan")),
        rate_median_relerr=float(np.median(rel)) if rel else float("nan"),
        n_bt_inexact_main=sum(c["bt_residual_max"] > 1e-8 for c in main),
        n_bt_inexact_stable_large=sum(c["bt_residual_max"] > 1e-8 for c in large if c["pred_stable"]),
        min_b_crit=min((s["b_crit_law"] for s in ok), default=float("nan")),
        share_systems_bcrit_below_1=share(s["b_crit_law"] < 1 for s in ok),
    )
    t3 = [s["b_crit_T3_relerr"] for s in ok if "b_crit_T3_relerr" in s]
    if t3:
        m["max_bcrit_T3_relerr"] = float(max(t3))
    by = {}
    for c in main:
        by.setdefault(f'{c["family"]}{c["kappa_family"]}|{c["algo"]}', []).append(c["agree"])
    m["agreement_by_family"] = {k: share(v) for k, v in sorted(by.items())}
    amp = [c["tail_amp"] for c in unst if np.isfinite(c["tail_amp"])]
    state = dict(
        exploitability_E0=float(np.median([s["E0"] for s in ok])) if ok else float("nan"),
        regularized_gap_Etau=float(np.median([s["Etau"] for s in ok])) if ok else float("nan"),
        max_real_eigenvalue=m["max_abs_re_D"],
        oscillation_amplitude=float(np.median(amp)) if amp else 0.0,
        cyclic_share_kappa=float(np.median([s["kappa"] for s in sysrows])) if sysrows else float("nan"),
    )
    return m, state


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, tuple, dict)) else v) for k, v in r.items()})


def figure(cells, path, title):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # figure is optional
        print("no figure:", e)
        return
    main = [c for c in cells if c["scale"] == 1e-3 and np.isfinite(c["final_dev"])]
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for pred, col, lab in ((True, "#0072B2", "predicted stable"), (False, "#D55E00", "predicted unstable")):
        xs = [c["b_over_bcrit"] for c in main if c["pred_stable"] == pred]
        ys = [np.log10(max(c["final_dev"], 1e-16) / 1e-3) for c in main if c["pred_stable"] == pred]
        ax.scatter(xs, ys, s=8, c=col, label=lab, alpha=0.6, edgecolors="none")
    ax.axvline(1.0, color="k", lw=0.8, ls="--")
    ax.axhline(np.log10(CONV_DEV / 1e-3), color="grey", lw=0.6, ls=":")
    ax.set_xscale("log")
    ax.set_xlabel(r"$b / b_{crit}$")
    ax.set_ylabel(r"$\log_{10}$ (final deviation / start)")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path + ".png", dpi=200)
    fig.savefig(path + ".pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", required=True)
    ap.add_argument("--kappas", nargs="+", type=float, default=[0.5, 1.0])
    ap.add_argument("--f4-per", type=int, default=20)
    ap.add_argument("--algos", nargs="+", default=["ipo", "dpo"])
    ap.add_argument("--taus", nargs="+", type=float, default=[0.05, 0.1, 0.3])
    ap.add_argument("--lams", nargs="+", type=float, default=[1.0])
    ap.add_argument("--rho", default="uniform", choices=["uniform", "dirichlet"])
    ap.add_argument("--cap", type=int, default=2_000_000)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--chips", type=float, default=1.0)
    ap.add_argument("--budget-h", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    t0 = time.time()
    deadline = t0 + a.budget_h * 3600 * 0.92
    mats = select(a.families, a.kappas, a.f4_per)
    tasks = [(nm, P, meta, al, tau, lam, a.rho, a.cap, deadline)
             for nm, P, meta in mats for al in a.algos for tau in a.taus for lam in a.lams]
    # longest first: DPO, small tau, large n
    tasks.sort(key=lambda t: (t[3] != "dpo", t[4], -len(t[1])))
    if a.limit:
        tasks = tasks[: a.limit]
    rd = run_dir()
    rid = os.environ.get("LOOP_RUN_ID", "local")
    sysrows, cells = [], []
    print(f"{len(tasks)} tasks on {a.workers} workers", flush=True)
    with Pool(a.workers) as pool:
        for i, out in enumerate(pool.imap_unordered(run_task, tasks)):
            sysrows.append(out["sysrow"])
            cells += out["cells"]
            s = out["sysrow"]
            print(f'[{i + 1}/{len(tasks)}] {s["system"]} {s["algo"]} tau={s["tau"]} lam={s["lam"]} '
                  f'roots={s.get("n_roots")} bc={s.get("b_crit_law", float("nan")):.4g} '
                  f'reD={s.get("max_abs_re_D", float("nan")):.2e} jac={s.get("jac_fd_relerr", float("nan")):.1e} '
                  f'agree={share(c["agree"] for c in out["cells"] if c["kind"] == "grid" and c["scale"] == 1e-3):.3f} '
                  f't={s.get("seconds", 0):.0f}s', flush=True)
            if (i + 1) % max(1, len(tasks) // 20) == 0 or i + 1 == len(tasks):
                m, _ = summarize(sysrows, cells, a.lams)
                with open(os.path.join(rd, "progress.jsonl"), "a") as f:
                    f.write(json.dumps(dict(fraction=(i + 1) / len(tasks), metrics=dict(
                        label_agreement=m["label_agreement"], n_cells=m["n_cells"]))) + "\n")
    tag = a.tag or "_".join(a.families + a.algos)
    write_csv(os.path.join(rd, f"n04c_cells_{tag}_{rid}.csv"), cells)
    write_csv(os.path.join(rd, f"n04c_systems_{tag}_{rid}.csv"), sysrows)
    os.makedirs(os.path.join(rd, "figures"), exist_ok=True)
    figure(cells, os.path.join(rd, "figures", f"n04c_{tag}_{rid}"), f"damped maps {tag} ({rid})")
    m, state = summarize(sysrows, cells, a.lams)
    hours = (time.time() - t0) / 3600
    res = dict(metrics=m, state=state, cost=hours * a.chips, tracking_url=None,
               config=vars(a), elapsed_h=hours)
    with open(os.path.join(rd, "result.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps(m, indent=1, default=float))
    print(json.dumps(state, default=float))
    if m["n_cells"] == 0 or m["n_systems_no_root"] == m["n_systems"]:
        sys.exit("no scored cells")


if __name__ == "__main__":
    main()
