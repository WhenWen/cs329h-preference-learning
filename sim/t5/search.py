"""Block 6 part (ii): counterexample search for T5(c) (global convergence of the averaged DPO flow).

Two modes, both run until the time budget is spent on all workers:
  random      : random strong non-BT P (n in 3..8, |P - 1/2| up to .49), non-uniform rho, every tau in
                logspace(-2.5, 0, 11), 50 interior starts of the averaged DPO flow; fixed points + exact Jacobian.
                The same cases also run the averaged IPO flow from 10 starts and check T5(a) (E_tau <= e^{-t} E_tau(0)).
  adversarial : Nelder-Mead over (P, rho, tau) maximizing either the smallest max-Re eigenvalue over the fixed points
                found ("spectral": > 0 means every fixed point found is unstable) or the late-trajectory oscillation
                amplitude from 4 starts ("amp"); the optimum is then run from 50 starts.
Any non-converged trajectory is rerun alone at rtol 1e-12 to horizon 3000 ("certification rerun").

usage: python sim/t5/search.py --mode random --seed 1 --workers 64 --budget-h 1.5
"""
import argparse
import csv
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core  # noqa: E402
from grid import t5a_check  # noqa: E402

TAUS = np.logspace(-2.5, 0, 11)
HORIZONS = (60.0, 300.0, 1500.0)
CELL_SECONDS = 300.0  # per (P, rho, tau) cell; a timed-out cell is retried once from 10 starts
CASE_SECONDS = 11 * CELL_SECONDS


class Timeout(Exception):
    pass


class TimedModel(core.Model):
    stop_at = None

    def M(self, MU):
        if self.stop_at is not None and time.time() > self.stop_at:
            raise Timeout()
        return super().M(MU)


# ----------------------------------------------------------------------------- random cases


def cyclic_part(Y):
    s = Y.mean(1)
    return Y - (s[:, None] - s[None, :])


def random_case(seed, k):
    rng = np.random.default_rng([seed, k, 329])
    n = 3 + k % 6
    kinds = ("uniform", "tournament", "cyclic", "mixed")
    kind = kinds[(k // 6) % 4]
    cmax = (0.6, 0.85, 0.98)[(k // 24) % 3]  # max |P - 1/2| = cmax / 2
    if kind in ("uniform", "tournament"):
        B = rng.uniform(-0.5, 0.5, size=(n, n))
        if kind == "tournament":
            B = np.sign(B) * rng.uniform(0.25, 0.5, size=(n, n))
        B = np.triu(B, 1)
        B = B - B.T
        P = 0.5 + cmax * B
    else:
        Z = np.triu(rng.normal(size=(n, n)), 1)
        Z = Z - Z.T
        Y = cyclic_part(Z)
        if kind == "mixed":
            s = rng.normal(size=n)
            Y = Y / np.abs(Y).max() + rng.uniform(0.2, 1.0) * (s[:, None] - s[None, :]) / np.ptp(s)
        Y = Y / max(np.abs(Y).max(), 1e-12) * np.log((1 + cmax) / (1 - cmax))  # max |P - 1/2| = cmax/2
        P = expit(Y)
    np.fill_diagonal(P, 0.5)
    if k % 2 == 0:
        rho = rng.dirichlet(0.7 * np.ones(n))
    else:
        rho = softmax(rng.normal(scale=1.5, size=n))
    rho = np.maximum(rho, 1e-3)
    rho /= rho.sum()
    meta = dict(mode="random", seed=seed, k=k, n=n, kind=kind, cmax=cmax)
    return P, rho, meta


def starts(rng, n, m):
    a = rng.dirichlet(np.ones(n), size=m - m // 2)
    b = rng.dirichlet(0.3 * np.ones(n), size=m // 2)
    X = np.maximum(np.vstack([a, b]), 1e-6)
    return X / X.sum(1, keepdims=True)


# ----------------------------------------------------------------------------- one (P, rho, tau)


def certify(P, rho, tau, mu0):
    """Rerun one start alone at rtol 1e-12 out to T = 3000."""
    mdl = core.Model(P, rho, tau, "dpo")
    o = core.run_flows(mdl, mu0[None], (300.0, 3000.0), rtol=1e-12, atol=1e-14)
    return dict(residual=float(o["residual"][0]), amp=float(o["amp"][0]), amp_prev=float(o["amp_prev"][0]),
                converged=bool(o["converged"][0]), ok=bool(o["ok"][0]),
                label=core.label_of(bool(o["converged"][0]), o["amp"][0], o["amp_prev"][0]))


def run_cell(P, rho, tau, rng, m_dpo=50, m_ipo=10, stop_at=None):
    t0 = time.time()
    lim = t0 + CELL_SECONDS if stop_at is None else min(stop_at, t0 + CELL_SECONDS)
    c = _run_cell(P, rho, tau, rng, m_dpo, m_ipo, lim)
    if c["timeout"] and stop_at is not None and time.time() < stop_at:
        lim = min(stop_at, time.time() + CELL_SECONDS)
        c = _run_cell(P, rho, tau, rng, 10, m_ipo, lim)
        c["retry"] = 1
    c["seconds"] = time.time() - t0
    return c


def _run_cell(P, rho, tau, rng, m_dpo, m_ipo, stop_at):
    n = len(rho)
    out = dict(tau=float(tau), timeout=0, n_dpo=0, n_dpo_nonconv=0, n_ipo=0, t5a_viol=0, agree=0, n_lab=0,
               dpo_amp_max=0.0, dpo_res_max=0.0, ipo_E0_end=np.nan, ipo_Etau_end=np.nan, etau_rate_min=np.nan,
               t5a_ratio=np.nan, ident=np.nan, n_fp=0, fp_minmaxre=np.nan, fp_maxmaxre=np.nan, fp_maxim=np.nan,
               flow_fail=0, retry=0, cands=[])
    MU0 = starts(rng, n, m_dpo)
    mdl = TimedModel(P, rho, tau, "dpo")
    mdl.stop_at = stop_at
    try:
        fl = core.run_flows(mdl, MU0, HORIZONS, rtol=1e-10, atol=1e-13)
    except Timeout:
        out["timeout"] = m_dpo
        return out
    mdl.stop_at = None
    ends = []
    for e in fl["end"]:
        if all(np.abs(e - f).sum() > 1e-4 for f in ends):
            ends.append(e)
    zs = [mdl.lr, np.zeros(n)] + [np.log(np.maximum(e, 1e-300)) for e in ends[:10]]
    fps = core.fixed_points(mdl, zs)
    if fps:
        out.update(n_fp=len(fps), fp_minmaxre=min(f["maxre"] for f in fps), fp_maxmaxre=max(f["maxre"] for f in fps),
                   fp_maxim=max(f["maxim"] for f in fps))
    pred_conv = bool(fps) and any(f["maxre"] < 0 for f in fps)
    out["n_dpo"] = m_dpo
    out["flow_fail", "retry", "seconds"] = int((~fl["ok"]).sum())
    for i in range(m_dpo):
        lab = core.label_of(bool(fl["converged"][i]), fl["amp"][i], fl["amp_prev"][i])
        out["n_lab"] += 1
        out["agree"] += int((lab == "converged") == pred_conv)
        if lab != "converged":
            out["n_dpo_nonconv"] += 1
            if len(out["cands"]) < 3:
                out["cands"].append(dict(start=MU0[i].tolist(), label=lab, residual=float(fl["residual"][i]),
                                         amp=float(fl["amp"][i]), flow_ok=bool(fl["ok"][i])))
    out["dpo_amp_max"] = float(np.nanmax(fl["amp"]))
    out["dpo_res_max"] = float(np.nanmax(fl["residual"]))
    # averaged IPO on the same cell: T5(a)
    im = core.Model(P, rho, tau, "ipo")
    rec = {}

    def record(t, Y, todo):
        rec["t"], rec["Y"] = t, Y

    fi = core.run_flows(im, MU0[:m_ipo], HORIZONS, rtol=1e-10, atol=1e-13, record=record)
    out["n_ipo"] = m_ipo
    if "t" in rec:
        viol, ratio, rate, ident = t5a_check(im, rec["t"], rec["Y"], MU0[:m_ipo])
        out.update(t5a_viol=int(viol.sum()), t5a_ratio=float(np.nanmax(ratio)), etau_rate_min=float(np.nanmin(rate)),
                   ident=float(np.nanmax(ident)))
    out["ipo_E0_end"] = float(im.E_0(fi["end"]).max())
    out["ipo_Etau_end"] = float(im.E_tau(fi["end"]).max())
    return out


def process(P, rho, meta, taus, rng, stop_at):
    cells = []
    for tau in taus:
        c = run_cell(P, rho, tau, rng, stop_at=stop_at)
        for cand in c["cands"]:
            try:
                cand["certify"] = certify(P, rho, tau, np.array(cand["start"]))
            except Exception as e:  # noqa: BLE001
                cand["certify"] = dict(error=repr(e))
        cells.append(c)
    return dict(meta=meta, P=P.tolist(), rho=rho.tolist(), kappa=core.hodge_kappa(P), cells=cells)


# ----------------------------------------------------------------------------- adversarial


def decode(theta, n):
    iu = np.triu_indices(n, 1)
    m = len(iu[0])
    P = np.full((n, n), 0.5)
    P[iu] = 0.5 + 0.49 * np.tanh(theta[:m])
    P[(iu[1], iu[0])] = 1.0 - P[iu]
    rho = softmax(np.clip(theta[m:m + n], -6, 6))
    rho = np.maximum(rho, 1e-4)
    rho /= rho.sum()
    tau = float(10 ** np.clip(theta[m + n], -2.5, 0.0))
    return P, rho, tau


def spectral_obj(P, rho, tau, rng):
    mdl = core.Model(P, rho, tau, "dpo")
    n = len(rho)
    zs = [mdl.lr, np.zeros(n)] + [np.log(rng.dirichlet(np.ones(n))) for _ in range(4)]
    fps = core.fixed_points(mdl, zs)
    if not fps:
        return -2.0, 0  # solver failure is not instability: penalize so the search does not chase it
    return min(f["maxre"] for f in fps), len(fps)


def amp_obj(P, rho, tau, rng, stop_at):
    mdl = TimedModel(P, rho, tau, "dpo")
    mdl.stop_at = stop_at
    MU0 = starts(rng, len(rho), 4)
    t, Y, ok, _ = core.integrate_flow(mdl, MU0, 150.0, rtol=1e-8, atol=1e-11, n_eval=201)
    if Y.shape[2] < 5:
        return -14.0
    amp, _ = core.tail_stats(t, Y)
    return float(np.log10(amp.max() + 1e-14))


def residual_obj(P, rho, tau, rng, stop_at):
    """log10 of the worst terminal residual |BR(mu) - mu|_1 at T = 60 from 6 starts (slow or no convergence)."""
    mdl = TimedModel(P, rho, tau, "dpo")
    mdl.stop_at = stop_at
    MU0 = starts(rng, len(rho), 6)
    t, Y, ok, _ = core.integrate_flow(mdl, MU0, 60.0, rtol=1e-8, atol=1e-11, n_eval=31)
    if Y.shape[2] < 5:
        return -16.0
    end = core.normalize(Y[:, :, -1])
    mdl.stop_at = None
    return float(np.log10(np.abs(mdl.br(end) - end).sum(1).max() + 1e-16))


def adversarial(seed, k, stop_at):
    rng = np.random.default_rng([seed, k, 77])
    n = 3 + k % 6
    objective = ("spectral", "residual", "amp")[k % 3]
    dim = n * (n - 1) // 2 + n + 1
    theta0 = np.r_[rng.normal(scale=2.0, size=n * (n - 1) // 2), rng.normal(scale=1.0, size=n),
                   rng.uniform(-2.5, 0.0)]
    best = dict(val=-np.inf, theta=theta0)
    t_end = min(stop_at, time.time() + (420.0 if objective == "spectral" else 600.0))
    nfev = [0]

    def f(theta):
        if time.time() > t_end:
            raise Timeout()
        nfev[0] += 1
        P, rho, tau = decode(theta, n)
        try:
            with np.errstate(all="ignore"):
                if objective == "spectral":
                    v, _ = spectral_obj(P, rho, tau, np.random.default_rng(nfev[0]))
                elif objective == "residual":
                    v = residual_obj(P, rho, tau, np.random.default_rng(nfev[0]), t_end)
                else:
                    v = amp_obj(P, rho, tau, np.random.default_rng(nfev[0]), t_end)
        except Timeout:
            raise
        except Exception:  # noqa: BLE001
            v = -np.inf
        if not np.isfinite(v):
            return 1e6
        if v > best["val"]:
            best.update(val=v, theta=theta.copy())
        return -v

    try:
        minimize(f, theta0, method="Nelder-Mead",
                 options=dict(maxfev=200 * dim if objective == "spectral" else 150, adaptive=True,
                              xatol=1e-6, fatol=1e-9, initial_simplex=None))
    except Timeout:
        pass
    P, rho, tau = decode(best["theta"], n)
    meta = dict(mode="adversarial", objective=objective, seed=seed, k=k, n=n, nfev=nfev[0], best=best["val"],
                tau_opt=tau)
    # run the optimum from 50 starts at its tau and its two tau-grid neighbours
    taus = [tau] + [t for t in TAUS if abs(np.log10(t) - np.log10(tau)) <= 0.26 and abs(t - tau) > 1e-12][:2]
    res = process(P, rho, meta, taus, rng, stop_at=min(stop_at + 300.0, time.time() + CASE_SECONDS))
    return res


# ----------------------------------------------------------------------------- driver


def work(args):
    mode, seed, k, deadline = args
    if time.time() > deadline:
        return None
    t0 = time.time()
    stop_at = min(deadline + 600.0, t0 + CASE_SECONDS)
    try:
        with np.errstate(all="ignore"):
            if mode == "random":
                P, rho, meta = random_case(seed, k)
                res = process(P, rho, meta, TAUS, np.random.default_rng([seed, k, 5]), stop_at)
            else:
                res = adversarial(seed, k, deadline)
    except Exception as e:  # noqa: BLE001
        import traceback

        return dict(error=f"{mode} {seed} {k}: {e!r} {traceback.format_exc()[-500:]}")
    res["seconds"] = time.time() - t0
    return res


def summarize(results, mode, seed, hours, workers, failed):
    cells = [(r, c) for r in results for c in r["cells"]]
    done = [(r, c) for r, c in cells if not c["timeout"]]
    nanmax = lambda xs: float(np.nanmax(xs)) if len(xs) and np.any(np.isfinite(xs)) else float("nan")  # noqa: E731
    cands = []
    for r, c in cells:
        for cand in c["cands"]:
            cands.append(dict(meta=r["meta"], P=r["P"], rho=r["rho"], tau=c["tau"], fp_minmaxre=c["fp_minmaxre"],
                              n_fp=c["n_fp"], **cand))
    cert = [x for x in cands if x.get("certify", {}).get("label", "converged") != "converged"
            and "error" not in x.get("certify", {})]
    n_lab = sum(c["n_lab"] for _, c in done)
    by_n = {}
    for r, c in done:
        by_n[r["meta"]["n"]] = by_n.get(r["meta"]["n"], 0) + c["n_dpo"]
    all_unstable = [(r, c) for r, c in done if c["n_fp"] > 0 and c["fp_minmaxre"] > 0]
    metrics = dict(
        t5a_violations=int(sum(c["t5a_viol"] for _, c in done)),
        dpo_nonconvergent=int(sum(c["n_dpo_nonconv"] for _, c in done)),
        dpo_nonconvergent_certified=len(cert),
        label_agreement=float(sum(c["agree"] for _, c in done) / n_lab) if n_lab else float("nan"),
        n_cases=len(results), n_cells=len(cells), n_cells_timeout=len(cells) - len(done),
        n_dpo_trajectories=int(sum(c["n_dpo"] for _, c in done)),
        n_ipo_trajectories=int(sum(c["n_ipo"] for _, c in done)),
        dpo_trajectories_by_n={str(k): v for k, v in sorted(by_n.items())},
        cells_all_fp_unstable=len(all_unstable), cells_no_fp=int(sum(c["n_fp"] == 0 for _, c in done)),
        cells_multi_fp=int(sum(c["n_fp"] > 1 for _, c in done)),
        best_min_fp_maxre=nanmax([c["fp_minmaxre"] for _, c in done]),
        flow_solver_failures=int(sum(c["flow_fail", "retry", "seconds"] for _, c in done)),
        t5a_max_ratio=nanmax([c["t5a_ratio"] for _, c in done]),
        etau_rate_min=float(np.nanmin([c["etau_rate_min"] for _, c in done])) if done else float("nan"),
        t5a_identity_max_resid=nanmax([c["ident"] for _, c in done]),
        tasks_failed=len(failed), coverage=float(len(done) / max(len(cells), 1)),
    )
    if mode == "adversarial":
        sp_ = [r["meta"]["best"] for r in results if r["meta"]["objective"] == "spectral"]
        am_ = [r["meta"]["best"] for r in results if r["meta"]["objective"] == "amp"]
        rs_ = [r["meta"]["best"] for r in results if r["meta"]["objective"] == "residual"]
        metrics.update(adv_runs=len(results), adv_best_spectral=nanmax(sp_), adv_best_log10_amp=nanmax(am_),
                       adv_best_log10_residual=nanmax(rs_))
    tau_to = {}
    for _, c in cells:
        key = f"{c['tau']:.4g}"
        a_, b_ = tau_to.get(key, (0, 0))
        tau_to[key] = (a_ + int(c["timeout"] > 0), b_ + 1)
    metrics["timeouts_by_tau"] = {k: f"{a_}/{b_}" for k, (a_, b_) in sorted(tau_to.items(), key=lambda x: float(x[0]))}
    metrics["cells_retried"] = int(sum(c.get("retry", 0) for _, c in cells))
    state = dict(
        exploitability_E0=nanmax([c["ipo_E0_end"] for _, c in done]),
        regularized_gap_Etau=nanmax([c["ipo_Etau_end"] for _, c in done]),
        max_real_eigenvalue=metrics["best_min_fp_maxre"],
        max_real_eigenvalue_any_fp=nanmax([c["fp_maxmaxre"] for _, c in done]),
        oscillation_amplitude=nanmax([c["dpo_amp_max"] for _, c in done]),
        max_terminal_residual=nanmax([c["dpo_res_max"] for _, c in done]),
        cyclic_share_kappa=float(np.mean([r["kappa"] for r in results])) if results else float("nan"),
        cyclic_share_kappa_max=nanmax([r["kappa"] for r in results]),
    )
    return metrics, state, cands, cert


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("random", "adversarial"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--budget-h", type=float, default=1.5)
    ap.add_argument("--max-cases", type=int, default=100000)
    a = ap.parse_args()
    t0 = time.time()
    deadline = t0 + 3600 * a.budget_h
    tasks = ((a.mode, a.seed, k, deadline) for k in range(a.max_cases))
    results, failed = [], []
    last = time.time()
    out = core.run_dir()
    rid = os.environ.get("LOOP_RUN_ID", "local")
    pool = Pool(a.workers)
    try:
        for res in pool.imap_unordered(work, tasks):
            if res is None:
                if time.time() > deadline + 900:
                    break
                continue
            if "error" in res:
                failed.append(res["error"])
            else:
                results.append(res)
            if time.time() - last > 120:
                last = time.time()
                core.progress(min(1.0, (time.time() - t0) / (3600 * a.budget_h)),
                              dict(cases=len(results), failed=len(failed)))
            if time.time() > deadline + 900:
                break
    finally:
        pool.terminate()
    hours = (time.time() - t0) / 3600
    metrics, state, cands, cert = summarize(results, a.mode, a.seed, hours, a.workers, failed)
    tag = f"{a.mode}_s{a.seed}_{rid}"
    with open(os.path.join(out, f"t5c_cells_{tag}.csv"), "w", newline="") as f:
        keys = ["mode", "seed", "k", "n", "kind", "cmax", "objective", "kappa", "tau", "timeout", "n_dpo",
                "n_dpo_nonconv", "n_ipo", "t5a_viol", "agree", "n_lab", "n_fp", "fp_minmaxre", "fp_maxmaxre",
                "fp_maxim", "dpo_amp_max", "dpo_res_max", "ipo_E0_end", "ipo_Etau_end", "etau_rate_min", "t5a_ratio",
                "flow_fail", "retry", "seconds"]
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in results:
            for c in r["cells"]:
                w.writerow({**r["meta"], "kappa": r["kappa"], **{k: v for k, v in c.items() if k != "cands"}})
    with open(os.path.join(out, f"t5c_candidates_{tag}.json"), "w") as f:
        json.dump(dict(candidates=cands, certified=cert), f, default=float)
    # keep the matrices of the most unstable cells for later certification
    top = sorted(((c["fp_minmaxre"], r["P"], r["rho"], c["tau"], r["meta"]) for r in results for c in r["cells"]
                  if np.isfinite(c["fp_minmaxre"])), key=lambda x: -x[0])[:20]
    with open(os.path.join(out, f"t5c_top_unstable_{tag}.json"), "w") as f:
        json.dump([dict(min_fp_maxre=v, P=P, rho=rho, tau=tau, meta=m) for v, P, rho, tau, m in top], f, default=float)
    core.write_result(metrics, state, cost=hours * a.workers / 8.0,
                      extra=dict(failed=failed[:10], mode=a.mode, seed=a.seed,
                                 certified_candidates=cert[:5]))
    print(json.dumps(metrics, default=float))
    print(json.dumps(state, default=float))
    if not results or metrics["n_dpo_trajectories"] == 0:
        sys.exit(2)


if __name__ == "__main__":
    main()
