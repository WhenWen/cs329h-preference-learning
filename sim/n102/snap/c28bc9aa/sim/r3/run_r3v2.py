"""Block 11 (n11, revised setup q0011/q0014/q0018): strict labels on one (matrix, tau) cell row.

Jacobian classes for the two-timescale flow at the DPO fixed point (per alpha):
  * responses split into the support S = {log p_i > log P_CUT} and the rest. Off the support, the reward mode of i has
    the analytic rate -alpha p_i sum_j p_j sigma'(r_i - r_j) (from log p_i, never underflows) and its policy mode -1;
    their coupling to the support block is O(p_i), which shifts eigenvalues by O(p_i^2).
  * the support block (centered within S, both r and x) is solved in double precision; when its max Re lambda is
    within 1e-11 * ||J_S|| of zero it is recomputed with mpmath at 50 digits, and the sign is 'unresolved' only if
    |Re lambda| is below that computation's error bound (1e-40 * ||J_S|| * cond(eigvecs)).
  * class: unstable (support Re > bound), stable (slowest rate r_min with 30 / r_min <= 1e9), stable-slow
    (30 / r_min > 1e9: no trajectory can test it), or unresolved.
Trajectories run only for stable and unstable cells, horizon 30 e-folds of the slowest rate (stable) or 60 of the
growth rate (unstable), up to 1e9, implicit solver. A converged label needs tail distance <= max(1e-6 D0, 1e-10,
numerical floor) where floor = 100 * |f(z*)| / rate (the fixed point's own residual).
Strict label_agreement (the node's score): over all small-start cells (two-timescale, averaged, damped), a cell
agrees only if it has a definite class, a finished trajectory and matching labels; stable-slow, unresolved and
budget-hit cells count as failures. Resolved-only agreement is reported next to it.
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

import numpy as np  # noqa: E402
from scipy.special import log_softmax, softmax  # noqa: E402

from sim.r3 import dyn  # noqa: E402
from sim.r3 import run_r3 as R  # noqa: E402

P_CUT = 1e-8
HMAX = 1e9
AMBIG = 1e-11


def sig(z):
    return 1 / (1 + np.exp(-z))


def classify_tt(m, x, tau, alpha):
    n = m.n
    logp = log_softmax(x)
    p = np.exp(logp)
    r = m.M("dpo", p)
    S = np.where(logp > np.log(P_CUT))[0]
    off = np.where(logp <= np.log(P_CUT))[0]
    D = r[:, None] - r[None, :]
    sp = sig(D) * (1 - sig(D))
    np.fill_diagonal(sp, 0)
    # off-support analytic log-rates of the reward modes (policy modes: rate 1)
    log_rates_off = []
    for i in off:
        w = float(sp[i] @ p)
        log_rates_off.append(np.log(alpha) + logp[i] + np.log(max(w, 1e-300)))
    out = dict(support=int(len(S)), off_support=int(len(off)), mp_used=False, err=0.0, cond=1.0)
    rates = [1.0]  # policy modes of off-support responses (and of the support block's floor)
    sup_max = -np.inf
    if len(S) >= 2:
        f, jac = m.tt_field(alpha, tau)
        J = jac(0, np.concatenate([r, x]))
        idx = np.concatenate([S, n + S])
        JSS = J[np.ix_(idx, idx)]
        VS = dyn.basis(len(S))
        k = len(S) - 1
        B = np.zeros((2 * len(S), 2 * k))
        B[: len(S), :k] = VS
        B[len(S):, k:] = VS
        JS = B.T @ JSS @ B
        nrm = float(np.abs(JS).sum(1).max())
        ev, vec = np.linalg.eig(JS)
        cond = float(np.linalg.cond(vec)) if np.isfinite(vec).all() else 1e16
        out["cond"] = cond
        sup_max = float(ev.real.max())
        err = 1e-15 * nrm * min(cond, 1e12)
        if abs(sup_max) <= AMBIG * nrm:
            import mpmath
            mpmath.mp.dps = 50
            E = mpmath.eig(mpmath.matrix(JS.tolist()), left=False, right=False)
            evm = np.array([float(mpmath.re(e)) for e in E])
            sup_max = float(evm.max())
            ev = evm + 0j
            err = 1e-40 * nrm * min(cond, 1e12)
            out["mp_used"] = True
        out["err"] = float(err)
        rates += [float(-e.real) for e in ev if e.real < 0]
    out["support_max_re"] = sup_max
    # slowest stable rate (log scale to keep tiny off-support rates)
    log_slowest = min([np.log(max(v, 1e-300)) for v in rates] + log_rates_off)
    out["log10_slowest_rate"] = float(log_slowest / np.log(10))
    if sup_max > out["err"]:
        out["jclass"] = "unstable"
        out["T"] = float(min(max(60.0 / sup_max, 50.0), HMAX))
        out["re_lam"] = sup_max
    elif len(S) >= 2 and abs(sup_max) <= out["err"]:
        out["jclass"] = "unresolved"
        out["re_lam"] = sup_max
    else:
        need = 30.0 * np.exp(-log_slowest)
        out["re_lam"] = -float(np.exp(log_slowest))
        if need > HMAX:
            out["jclass"] = "stable-slow"
        else:
            out["jclass"] = "stable"
            out["T"] = float(max(need, 50.0))
    # numerical floor of the fixed point under this flow
    f, _ = m.tt_field(alpha, tau)
    fz = f(0, np.concatenate([r, x]))
    rate = abs(out["re_lam"]) if out["re_lam"] != 0 else 1e-300
    out["floor"] = float(min(100 * np.linalg.norm(fz) / max(rate, 1e-300), 1.0))
    out["max_re_double"] = sup_max if len(S) >= 2 else -float(np.exp(log_slowest))
    return out


def classify_other(m, kind, x, tau, b=None):
    p = softmax(x)
    if kind.startswith("avg"):
        k2 = kind.split("_")[1]
        ev = np.linalg.eigvals(m.jac_averaged(k2, tau, p))
        re = float(ev.real.max())
        fy = m.avg_field(k2, tau)(0, x)
        floor = 100 * np.linalg.norm(fy - fy.mean()) / max(abs(re), 1e-12)
        T = float(min(max(30 / max(abs(re), 1e-300) * (1 if re < 0 else 2), 50.0), HMAX))
        cls = "stable" if re < 0 else "unstable"
        if re < 0 and 30 / abs(re) > HMAX:
            cls = "stable-slow"
        return dict(jclass=cls, re_lam=re, T=T, floor=float(min(floor, 1.0)))
    k2 = kind.split("_")[1]
    rad = float(np.abs(np.linalg.eigvals(m.jac_damped(k2, tau, b, p))).max())
    re = float(np.log(rad))
    y = (1 - b) * x + b * m.br_logits(k2, p, tau)
    d1 = np.linalg.norm((y - y.mean()) - (x - x.mean()))
    floor = 100 * d1 / max(1 - rad, 1e-12)
    cls = "stable" if re < 0 else "unstable"
    if re < 0 and 30 / abs(re) > 2e5:
        cls = "stable-slow"
    return dict(jclass=cls, re_lam=re, floor=float(min(floor, 1.0)))


def kappa_w(P, p):
    from real.arena import hodge
    Y = np.log(P / (1 - P))
    w = np.outer(p, p)
    np.fill_diagonal(w, 0)
    if (w > 0).sum() < 6 or w.sum() <= 0:
        return float("nan")
    try:
        return float(hodge(Y, w)[0])
    except Exception:  # noqa: BLE001
        return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", default="main")
    ap.add_argument("--dataset", default="140k")
    ap.add_argument("--tau-index", type=int, required=True)
    ap.add_argument("--budget-s", type=float, default=150.0)
    ap.add_argument("--procs", type=int, default=32)
    args = ap.parse_args()
    tau = float(R.TAUS[args.tau_index])
    tag = f"{args.matrix.replace(':', '-')}-{args.dataset}-t{args.tau_index}"
    models, P, N, info = R.get_matrix(args.matrix, args.dataset)
    info["P_hash"] = R.phash(models, P)
    R.log("matrix", json.dumps(info))
    R.progress(0.05, n=len(models))
    m = dyn.Model(P)
    sol = R.Solver(m)
    taus_ipo = sorted(set([float(t) for t in R.TAUS if t >= tau] + [float(t) / 4 for t in R.TAUS if t >= tau]))
    sol.path("ipo", taus_ipo)
    sol.path("dpo", [float(t) for t in R.TAUS if t >= tau])
    xd, ed, okd = sol.get("dpo", tau)
    xi, ei, oki = sol.get("ipo", tau)
    xq, _, _ = sol.get("ipo", tau / 4)
    pd, pi_, pq = softmax(xd), softmax(xi), softmax(xq)
    A = m.A
    ml, _ = dyn.maximal_lottery(A)
    borda = P.mean(1)
    r_unif, _ = dyn.r_star(P, np.full(m.n, 1.0 / m.n))
    pb = softmax(m.logrho + r_unif / tau)
    Y = np.log(P / (1 - P))
    s = Y.mean(1)
    kappa = float(((Y - (s[:, None] - s[None, :])) ** 2).sum() / max((Y ** 2).sum(), 1e-300))
    kw = kappa_w(P, pd)
    fp = dict(tau=tau, dpo_ok=bool(okd), ipo_ok=bool(oki), l1_dpo_ml=float(np.abs(pd - ml).sum()),
              l1_ipo_ml=float(np.abs(pi_ - ml).sum()), l1_borda_ml=float(np.abs(pb - ml).sum()),
              l1_dpo_ipo=float(np.abs(pd - pi_).sum()), l1_dpo_ipo_tau4=float(np.abs(pd - pq).sum()),
              l1_dpo_borda=float(np.abs(pd - pb).sum()),
              kendall_borda_dpo=R.kendall(borda, pd), kendall_borda_ipo=R.kendall(borda, pi_),
              ranks_changed_borda_dpo=R.ranks_changed(borda, pd), top1_borda=models[int(np.argmax(borda))],
              top1_dpo=models[int(np.argmax(pd))], top1_ml=models[int(np.argmax(ml))],
              ml_support=int((ml > 1e-9).sum()),
              E0_dpo=dyn.E0(A, pd), E0_ipo=dyn.E0(A, pi_), E0_borda=dyn.E0(A, pb), E0_ml=dyn.E0(A, ml),
              Etau_dpo=dyn.Etau(A, pd, tau, m.logrho), Etau_ipo=dyn.Etau(A, pi_, tau, m.logrho),
              Etau_borda=dyn.Etau(A, pb, tau, m.logrho), kappa=kappa, kappa_w=kw,
              eff_support_dpo=float(1 / (pd ** 2).sum()), log10_min_p_dpo=float(log_softmax(xd).min() / np.log(10)))
    R.write_csv(os.path.join(R.RUN, f"fixed_points_v2_{tag}.csv"), [fp])
    # classes
    tasks, cells = [], []
    cls_rows = []
    for a in R.ALPHAS:
        c = classify_tt(m, xd, tau, float(a))
        cls_rows.append(dict(alpha=float(a), **{k: v for k, v in c.items()}))
        for st in ("small", "large"):
            base = dict(kind="tt", tau=tau, alpha=float(a), start=st, re_lam=c["re_lam"], x_star=xd.tolist(),
                        jclass=c["jclass"], floor=c["floor"])
            if c["jclass"] in ("stable", "unstable"):
                tasks.append(dict(base, T=c["T"]))
            else:
                cells.append(dict({k: v for k, v in base.items() if k != "x_star"}, label="untested", agree=False,
                                  slow=True))
    for k2, x in (("ipo", xi), ("dpo", xd)):
        c = classify_other(m, f"avg_{k2}", x, tau)
        for st in ("small", "large"):
            tasks.append(dict(kind=f"avg_{k2}", tau=tau, start=st, x_star=x.tolist(), **c))
        for b in R.BS:
            c = classify_other(m, f"damped_{k2}", x, tau, b)
            for st in ("small", "large"):
                tasks.append(dict(kind=f"damped_{k2}", tau=tau, b=b, start=st, x_star=x.tolist(), **c))
    R.write_csv(os.path.join(R.RUN, f"jacobian_classes_{tag}.csv"), cls_rows)
    R.progress(0.2, tasks=len(tasks), unstable=sum(r["jclass"] == "unstable" for r in cls_rows))
    tasks.sort(key=lambda t: -t.get("T", 1e3))
    with mp.get_context("fork").Pool(args.procs, initializer=R._init, initargs=(P, args.budget_s)) as pool:
        for k, c in enumerate(pool.imap_unordered(R.run_task, tasks)):
            c.pop("x_star", None)
            cells.append(c)
            if (k + 1) % max(1, len(tasks) // 10) == 0:
                R.progress(0.2 + 0.78 * (k + 1) / len(tasks), done=k + 1)
    errs = [c for c in cells if c.get("label") == "error"]
    for c in errs[:3]:
        R.log("task error", c.get("error"), c.get("tb"))
    for c in cells:
        definite = c.get("jclass") in ("stable", "unstable")
        ok_traj = c.get("label") not in ("untested", "error") and not c.get("budget_hit", False)
        if definite and ok_traj:
            c["agree"] = (c["label"] == "converged") == (c["jclass"] == "stable")
        c["strict_agree"] = bool(definite and ok_traj and c.get("agree", False))
        c["resolved"] = bool(definite and ok_traj)
    cells.sort(key=lambda c: (c["kind"], c.get("alpha") or 0, c.get("b") or 0, c["start"]))
    R.write_csv(os.path.join(R.RUN, f"cells_v2_{tag}.csv"), cells)

    def score(start, kinds=None):
        base = [c for c in cells if c["start"] == start and (kinds is None or c["kind"] in kinds)]
        res = [c for c in base if c["resolved"]]
        strict = float(np.mean([c["strict_agree"] for c in base])) if base else float("nan")
        resolved = float(np.mean([c["agree"] for c in res])) if res else float("nan")
        return strict, resolved, len(base), len(res)

    st, rs, nb, nr = score("small")
    stl, rsl, _, _ = score("large")
    st_tt, rs_tt, nb_tt, nr_tt = score("small", {"tt"})
    st_o, rs_o, _, _ = score("small", {"avg_ipo", "avg_dpo", "damped_ipo", "damped_dpo"})
    tt_small = [c for c in cells if c["kind"] == "tt" and c["start"] == "small"]
    n_unst = sum(c["jclass"] == "unstable" for c in tt_small)
    cls_count = {k: sum(r["jclass"] == k for r in cls_rows) for k in ("stable", "stable-slow", "unstable", "unresolved")}
    amps = [c.get("oscillation_amplitude") for c in cells if isinstance(c.get("oscillation_amplitude"), float)
            and np.isfinite(c.get("oscillation_amplitude"))]
    metrics = dict(label_agreement=st, label_agreement_resolved=rs, cells_small=nb, cells_small_resolved=nr,
                   label_agreement_large=stl, label_agreement_large_resolved=rsl,
                   label_agreement_tt=st_tt, label_agreement_tt_resolved=rs_tt, label_agreement_avg_damped=st_o,
                   label_agreement_avg_damped_resolved=rs_o,
                   definite_unstable_cells=n_unst, tau_critical=tau if n_unst > 0 else 0.0,
                   tt_stable=cls_count["stable"], tt_stable_slow=cls_count["stable-slow"],
                   tt_unstable=cls_count["unstable"], tt_unresolved=cls_count["unresolved"],
                   mp_used=int(sum(r["mp_used"] for r in cls_rows)), task_errors=len(errs),
                   budget_hit=int(sum(bool(c.get("budget_hit")) for c in cells)),
                   tau=tau, n_models=len(models), min_battles=info.get("min_battles", 50), **{k: v for k, v in fp.items()
                                                                                             if isinstance(v, (int, float)) and k != "tau"})
    state = dict(exploitability_E0=fp["E0_dpo"], regularized_gap_Etau=fp["Etau_dpo"],
                 max_real_eigenvalue=float(max(r["max_re_double"] for r in cls_rows)),
                 oscillation_amplitude=float(max(amps)) if amps else 0.0, cyclic_share_kappa=kappa, kappa_w=kw)
    res = dict(metrics=metrics, state=state, cost=(time.time() - R.T0) / 3600 * args.procs / 8, info=info,
               tracking_url="")
    with open(os.path.join(R.RUN, "result.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    R.progress(1.0, label_agreement=st, definite_unstable_cells=n_unst)
    R.log("result", json.dumps(metrics, default=float))
    if len(errs) > 0.05 * max(len(cells), 1) or not np.isfinite(st):
        sys.exit(2)


if __name__ == "__main__":
    main()
