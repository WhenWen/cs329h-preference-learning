"""n11 mismatch audit (q0056): averaged / damped IPO and DPO cells of one (matrix, tau) in float64 and in mpmath.

    python -m sim.r3.audit_hp --matrix stratum:english --tau-index 0 --dps 60

r7653 (English stratum, tau = 1e-3) had 8 resolved small-start averaged/damped cells, of which 4 disagreed with the
Jacobian, while the DPO fixed point has probabilities near 1e-499 (below float64's range). This arm recomputes the
same 8 cells (averaged IPO/DPO; damped IPO/DPO with b in .01/.1/.5; the 1e-3 start along the same unit direction):
  * float64: exactly r7653's code path (sim.r3.run_r3v2 classes and residual floors, sim.r3.run_r3.run_task),
    which identifies the mismatching cells;
  * high precision: the policy kept as log p throughout (log-sum-exp; mpf never underflows), r*(mu) and both fixed
    points solved by Newton in mpmath at --dps digits (residual < 1e-45), Jacobian spectra in mpmath, and the
    trajectories integrated in mpmath (averaged: RK4 in log space; damped: the exact map).
Each cell reports both labels, both Jacobian classes, the spectra and the distance series. high_precision_agree
counts cells whose mpmath label equals the mpmath Jacobian class. A cell that still disagrees in mpmath goes into
theory/scratch/NUMERIC-CONFLICT-T5-real.md (the reader writes it from conflict_cells in result.json).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402
from scipy.special import softmax  # noqa: E402

from sim.r3 import dyn  # noqa: E402
from sim.r3 import run_r3 as R  # noqa: E402
from sim.r3 import run_r3v2 as V2  # noqa: E402

G = {}


# --------------------------------------------------------------------------------------------- mpmath kernels
def mpinit(P, dps):
    import mpmath
    mpmath.mp.dps = dps
    n = len(P)
    G["mpm"] = mpmath
    G["n"] = n
    G["P"] = [[mpmath.mpf(float(P[i][j])) for j in range(n)] for i in range(n)]
    G["A"] = [[G["P"][i][j] - mpmath.mpf("0.5") for j in range(n)] for i in range(n)]
    G["logrho"] = [-mpmath.log(n)] * n


def lse(v):
    mpm = G["mpm"]
    m = max(v)
    return m + mpm.log(mpm.fsum(mpm.exp(x - m) for x in v))


def logsoftmax(v):
    s = lse(v)
    return [x - s for x in v]


def center(v):
    mpm = G["mpm"]
    m = mpm.fsum(v) / len(v)
    return [x - m for x in v]


def sigm(z):
    mpm = G["mpm"]
    return 1 / (1 + mpm.exp(-z))


def r_star_mp(logmu, r0=None, tol=None):
    """Centered solution of sum_j mu_j sig(r_i - r_j) = (P mu)_i (T1a), mu = exp(logmu) in mpf (no underflow)."""
    mpm, n, P = G["mpm"], G["n"], G["P"]
    tol = tol or mpm.mpf(10) ** (-(mpm.mp.dps - 12))
    mu = [mpm.exp(l) for l in logmu]
    Pmu = [mpm.fsum(P[i][j] * mu[j] for j in range(n)) for i in range(n)]
    r = list(r0) if r0 is not None else [mpm.mpf(0)] * n
    for _ in range(200):
        S = [[sigm(r[i] - r[j]) for j in range(n)] for i in range(n)]
        F = [mpm.fsum(S[i][j] * mu[j] for j in range(n)) - Pmu[i] for i in range(n)]
        err = max(abs(f) for f in F)
        if err < tol:
            break
        M = mpm.zeros(n + 1, n + 1)
        for i in range(n):
            for j in range(n):
                if i != j:
                    w = S[i][j] * (1 - S[i][j])
                    M[i, j] = -w * mu[j]
                    M[i, i] += w * mu[j]
            M[i, n] = 1
            M[n, i] = 1
        rhs = mpm.matrix([-f for f in F] + [0])
        d = mpm.lu_solve(M, rhs)
        r = [r[i] + d[i] for i in range(n)]
        mr = mpm.fsum(r) / n
        r = [x - mr for x in r]
    return r, err


def dr_star_mp(logmu, r):
    mpm, n, P = G["mpm"], G["n"], G["P"]
    mu = [mpm.exp(l) for l in logmu]
    S = [[sigm(r[i] - r[j]) for j in range(n)] for i in range(n)]
    M = mpm.zeros(n + 1, n + 1)
    D = mpm.zeros(n + 1, n)
    for i in range(n):
        for j in range(n):
            if i != j:
                w = S[i][j] * (1 - S[i][j])
                M[i, j] = -w * mu[j]
                M[i, i] += w * mu[j]
                D[i, j] = -(S[i][j] - P[i][j])
        M[i, n] = 1
        M[n, i] = 1
    X = mpm.inverse(M) * D  # mpmath's lu_solve takes one right-hand side only
    return mpm.matrix([[X[i, j] for j in range(n)] for i in range(n)])


def M_mp(kind, logp, state):
    mpm, n, A = G["mpm"], G["n"], G["A"]
    if kind == "ipo":
        p = [mpm.exp(l) for l in logp]
        return [mpm.fsum(A[i][j] * p[j] for j in range(n)) for i in range(n)]
    r, _ = r_star_mp(logp, state.get("r"))
    state["r"] = r
    return r


def DM_mp(kind, logp, state):
    mpm, n = G["mpm"], G["n"]
    if kind == "ipo":
        return mpm.matrix(G["A"])
    r = M_mp("dpo", logp, state)
    return dr_star_mp(logp, r)


def br_mp(kind, x, tau, state):
    """Centered best-response logits log rho + M(p)/tau, with log p = logsoftmax(x)."""
    logp = logsoftmax(x)
    Mv = M_mp(kind, logp, state)
    return center([G["logrho"][i] + Mv[i] / tau for i in range(G["n"])])


def jsm_mp(logp):
    mpm, n = G["mpm"], G["n"]
    p = [mpm.exp(l) for l in logp]
    J = mpm.zeros(n, n)
    for i in range(n):
        for j in range(n):
            J[i, j] = (p[i] if i == j else 0) - p[i] * p[j]
    return J


def fp_mp(kind, tau, x0):
    """Newton on G(x) = x - br(x), bordered with sum x = 0, all in mpmath."""
    mpm, n = G["mpm"], G["n"]
    tau = mpm.mpf(tau)
    x = center([mpm.mpf(float(v)) for v in x0])
    state = {}
    tol = mpm.mpf(10) ** (-(mpm.mp.dps - 15))
    err = None
    for _ in range(80):
        b = br_mp(kind, x, tau, state)
        Gv = [x[i] - b[i] for i in range(n)]
        err = max(abs(g) for g in Gv)
        if err < tol:
            break
        logp = logsoftmax(x)
        DMm = DM_mp(kind, logp, state)
        Jx = DMm * jsm_mp(logp) / tau
        Jg = mpm.zeros(n + 1, n + 1)
        for i in range(n):
            for j in range(n):
                Jg[i, j] = (1 if i == j else 0) - (Jx[i, j] - mpm.fsum(Jx[k, j] for k in range(n)) / n)
            Jg[i, n] = 1
            Jg[n, i] = 1
        d = mpm.lu_solve(Jg, mpm.matrix([-g for g in Gv] + [0]))
        step = [d[i] for i in range(n)]
        t = mpm.mpf(1)
        while t > mpm.mpf(10) ** -8:
            xn = center([x[i] + t * step[i] for i in range(n)])
            bn = br_mp(kind, xn, tau, dict(state))
            if max(abs(xn[i] - bn[i]) for i in range(n)) < err:
                break
            t /= 2
        x = xn
    return x, err, state


def spectra_mp(kind, tau, x, state, b=None):
    """Averaged: spec(jsm DM / tau) - 1; damped: (1 - b) + b spec(DM jsm / tau); one structural zero removed."""
    mpm, n = G["mpm"], G["n"]
    logp = logsoftmax(x)
    DMm = DM_mp(kind, logp, state)
    J = jsm_mp(logp)
    if b is None:
        X = J * DMm / mpm.mpf(tau)
    else:
        X = DMm * J / mpm.mpf(tau)
    ev = list(mpm.eig(X, left=False, right=False))
    k = min(range(len(ev)), key=lambda i: abs(ev[i]))
    ev.pop(k)
    if b is None:
        vals = [e - 1 for e in ev]
        lead = max(mpm.re(v) for v in vals)
        return float(lead), [complex(v) for v in vals], ("stable" if lead < 0 else "unstable")
    vals = [(1 - mpm.mpf(b)) + mpm.mpf(b) * e for e in ev]
    rad = max(abs(v) for v in vals)
    return float(mpm.log(rad)), [complex(v) for v in vals], ("stable" if rad < 1 else "unstable")


def dist_mp(x, xs):
    mpm = G["mpm"]
    d = center([x[i] - xs[i] for i in range(G["n"])])
    return mpm.sqrt(mpm.fsum(v * v for v in d))


def traj_mp(cell, xs, state, u, size=1e-3):
    mpm, n = G["mpm"], G["n"]
    tau = mpm.mpf(cell["tau"])
    kind = cell["kind"]
    k2 = kind.split("_")[1]
    x = center([xs[i] + mpm.mpf(size) * mpm.mpf(float(u[i])) for i in range(n)])
    D0 = float(dist_mp(x, xs))
    series = []
    st = dict(state)
    if kind.startswith("avg"):
        rate = abs(cell["hp_re_lam"])
        T = min(max(30.0 / max(rate, 1e-6), 30.0), 300.0)
        dt = mpm.mpf("0.05")
        steps = int(T / 0.05)

        def f(y):
            lb = logsoftmax([G["logrho"][i] + v / tau for i, v in enumerate(M_mp(k2, logsoftmax(y), st))])
            ly = logsoftmax(y)
            return [mpm.exp(lb[i] - ly[i]) - 1 for i in range(n)]
        y = x
        for s in range(steps):
            k1 = f(y)
            k2_ = f([y[i] + dt / 2 * k1[i] for i in range(n)])
            k3 = f([y[i] + dt / 2 * k2_[i] for i in range(n)])
            k4 = f([y[i] + dt * k3[i] for i in range(n)])
            y = [y[i] + dt / 6 * (k1[i] + 2 * k2_[i] + 2 * k3[i] + k4[i]) for i in range(n)]
            series.append((float((s + 1) * 0.05), float(dist_mp(y, xs))))
    else:
        b = mpm.mpf(cell["b"])
        rate = abs(cell["hp_re_lam"])
        iters = int(min(max(30.0 / max(rate, 1e-9), 200), 20000))
        for s in range(iters):
            bx = br_mp(k2, x, tau, st)
            x = center([(1 - b) * x[i] + b * bx[i] for i in range(n)])
            series.append((float(s + 1), float(dist_mp(x, xs))))
    tail = [d for t, d in series[int(0.8 * len(series)):]]
    tmax, tmin = max(tail), min(tail)
    if not np.isfinite(tmax) or tmax > 1e4:
        lab = "diverged"
    elif tmax <= max(1e-6 * D0, 1e-30):
        lab = "converged"
    elif tmax - tmin <= 1e-3 * tmax:
        lab = "other_fixed_point"
    else:
        lab = "limit_cycle"
    stride = max(1, len(series) // 60)
    return dict(hp_label=lab, hp_tail_max=tmax, hp_tail_min=tmin, hp_D0=D0, hp_steps=len(series),
                hp_series=series[::stride])


def hp_task(args):
    cell, P, dps, x0, u = args
    t0 = time.time()
    try:
        mpinit(P, dps)
        k2 = cell["kind"].split("_")[1]
        xs, err, state = fp_mp(k2, cell["tau"], x0)
        logp = logsoftmax(xs)
        re, spec, cls = spectra_mp(k2, cell["tau"], xs, state, cell.get("b"))
        out = dict(cell, hp_fp_residual=float(err), hp_log10_min_p=float(min(logp) / G["mpm"].log(10)),
                   hp_re_lam=re, hp_class=cls, hp_spectrum_top=sorted([[s.real, s.imag] for s in spec],
                                                                       key=lambda z: -z[0])[:6])
        out.update(traj_mp(out, xs, state, u))
        out["hp_agree"] = (out["hp_label"] == "converged") == (cls == "stable")
        out["hp_x_star_max_abs_diff_vs_float64"] = float(max(abs(float(xs[i]) - float(x0[i] - np.mean(x0)))
                                                             for i in range(len(x0))))
    except Exception as e:  # noqa: BLE001
        out = dict(cell, hp_label="error", error=repr(e), tb=traceback.format_exc()[-1500:])
    out["hp_wall"] = time.time() - t0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", default="stratum:english")
    ap.add_argument("--dataset", default="140k")
    ap.add_argument("--tau-index", type=int, default=0)
    ap.add_argument("--dps", type=int, default=60)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--expect-hash", default="a13c4dff15c485bf")
    args = ap.parse_args()
    tau = float(R.TAUS[args.tau_index])
    models, P, N, info = R.get_matrix(args.matrix, args.dataset)
    info["P_hash"] = R.phash(models, P)
    R.log("matrix", json.dumps(info))
    if args.expect_hash and info["P_hash"] != args.expect_hash:
        R.log(f"P_hash {info['P_hash']} != expected {args.expect_hash} (r7653)")
        sys.exit(4)
    R.progress(0.05, n=len(models))
    m = dyn.Model(P)
    sol = R.Solver(m)
    sol.path("ipo", [float(t) for t in R.TAUS if t >= tau])
    sol.path("dpo", [float(t) for t in R.TAUS if t >= tau])
    xs = {"ipo": sol.get("ipo", tau)[0], "dpo": sol.get("dpo", tau)[0]}
    # float64 path: identical to r7653 (run_r3v2 classes + run_r3.run_task), small start only
    tasks = []
    for k2 in ("ipo", "dpo"):
        c = V2.classify_other(m, f"avg_{k2}", xs[k2], tau)
        tasks.append(dict(kind=f"avg_{k2}", tau=tau, start="small", x_star=xs[k2].tolist(), **c))
        for b in R.BS:
            c = V2.classify_other(m, f"damped_{k2}", xs[k2], tau, b)
            tasks.append(dict(kind=f"damped_{k2}", tau=tau, b=b, start="small", x_star=xs[k2].tolist(), **c))
    R._init(P, 150.0)
    f64 = []
    for t in tasks:
        c = R.run_task(t)
        c.pop("x_star", None)
        f64.append(c)
    for c in f64:
        c["f64_agree"] = (c["label"] == "converged") == (c["jclass"] == "stable")
    R.log("float64", json.dumps([(c["kind"], c.get("b"), c["jclass"], c["label"], c["f64_agree"]) for c in f64]))
    R.progress(0.2, f64_mismatches=sum(not c["f64_agree"] for c in f64))
    u = R._center(R.unit_dir(m.n))
    u = u / np.linalg.norm(u)
    jobs = [(c, P.tolist(), args.dps, xs[c["kind"].split("_")[1]].tolist(), u.tolist()) for c in f64]
    out = []
    with mp.get_context("fork").Pool(min(args.procs, len(jobs))) as pool:
        for k, c in enumerate(pool.imap_unordered(hp_task, jobs)):
            out.append(c)
            R.progress(0.2 + 0.78 * (k + 1) / len(jobs), done=k + 1)
    out.sort(key=lambda c: (c["kind"], c.get("b") or 0))
    errs = [c for c in out if c.get("hp_label") == "error"]
    for c in errs:
        R.log("hp error", c.get("error"), c.get("tb"))
    mism = [c for c in out if not c["f64_agree"]]
    conflict = [c for c in mism if c.get("hp_label") != "error" and not c.get("hp_agree")]
    relabeled = [c for c in mism if c.get("hp_label") != "error" and c.get("hp_agree")]
    with open(os.path.join(R.RUN, "audit_cells.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    R.write_csv(os.path.join(R.RUN, "audit_cells.csv"),
                [{k: v for k, v in c.items() if k not in ("hp_series", "hp_spectrum_top", "tb")} for c in out])
    ok = [c for c in out if c.get("hp_label") != "error"]
    metrics = dict(cells=len(out), f64_mismatches=len(mism), hp_errors=len(errs),
                   hp_agree_all=float(np.mean([c["hp_agree"] for c in ok])) if ok else float("nan"),
                   mismatches_relabeled_numerical=len(relabeled), mismatches_still_disagree=len(conflict),
                   label_agreement=float(np.mean([c["hp_agree"] for c in ok])) if ok else float("nan"),
                   f64_label_agreement=float(np.mean([c["f64_agree"] for c in out])),
                   tau=tau, dps=args.dps, n_models=len(models))
    state = dict(exploitability_E0=dyn.E0(m.A, softmax(xs["dpo"])),
                 regularized_gap_Etau=dyn.Etau(m.A, softmax(xs["dpo"]), tau, m.logrho),
                 max_real_eigenvalue=float(max(c.get("hp_re_lam", -np.inf) for c in ok)) if ok else float("nan"),
                 oscillation_amplitude=float(max((c["hp_tail_max"] - c["hp_tail_min"]) / 2 for c in ok)) if ok else 0.0,
                 cyclic_share_kappa=float(V2.kappa_w(P, np.full(m.n, 1.0 / m.n))))
    res = dict(metrics=metrics, state=state, info=info, cost=(time.time() - R.T0) / 3600 * args.procs / 8,
               conflict_cells=[{k: v for k, v in c.items() if k != "tb"} for c in conflict], tracking_url="")
    with open(os.path.join(R.RUN, "result.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    R.log("result", json.dumps(metrics, default=float))
    R.progress(1.0, **{k: v for k, v in metrics.items() if isinstance(v, (int, float))})
    if errs or not ok:
        sys.exit(2)


if __name__ == "__main__":
    main()
