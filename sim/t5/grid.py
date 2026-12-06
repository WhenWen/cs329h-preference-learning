"""Block 6 part (i): averaged IPO and DPO (flow, eta_t = 1/(t+1)^0.7, constant eta in {.01, .1}) on the prereg F1-F5
matrices at one tau, uniform and tilted rho, 20 random interior starts each.

usage: python sim/t5/grid.py --families F1 --tau 0.1 --workers 32 --budget-h 1.5
"""
import argparse
import csv
import os
import sys
import time
import zlib
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core  # noqa: E402

FLOW_H = (60.0, 300.0, 1500.0)
VARIANTS = [("flow", None), ("poly", "poly"), ("eta0.1", 0.1), ("eta0.01", 0.01)]
STEPS = {"poly": (20000, 100000), "eta0.1": (600, 3000, 15000), "eta0.01": (6000, 30000)}


def rho_of(kind, n):
    if kind == "uniform":
        return np.ones(n) / n
    return np.random.default_rng(100 + n).dirichlet(2.0 * np.ones(n))


def starts_of(name, n, m=20):
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    return rng.dirichlet(np.ones(n), size=m)


def t5a_check(model, t, Y, mu0):
    """Along IPO flow samples: violation of E(t) <= e^{-t} E(0); min empirical rate; identity residual."""
    m = Y.shape[0]
    E0 = model.E_tau(mu0)
    viol = np.zeros(m, bool)
    ratio = np.zeros(m)
    rate = np.full(m, np.inf)
    ident = np.zeros(m)
    for i in range(m):
        E = model.E_tau(Y[i].T)
        bound = np.exp(-t) * E0[i]
        viol[i] = np.any(E > bound * (1 + 1e-6) + 1e-12)
        ok = (t > 0.25) & (E > 1e-11) & (E0[i] > 1e-11)
        if ok.any():
            rate[i] = float(np.min(np.log(E0[i] / E[ok]) / t[ok]))
        ratio[i] = float(np.max(E / np.maximum(bound, 1e-300) * (E > 1e-12)))
        sel = np.linspace(0, len(t) - 1, 40).astype(int)
        idv = model.t5a_identity(Y[i][:, sel].T)
        ident[i] = float(np.nanmax(idv)) if np.isfinite(idv).any() else np.nan
    return viol, ratio, rate, ident


def nearest_fp(fps, mu):
    if not fps:
        return None
    return min(fps, key=lambda f: np.abs(f["mu"] - mu).sum())


def task(args):
    name, P, meta, rho_kind, tau, algo, deadline = args
    t0 = time.time()
    n = len(P)
    rho = rho_of(rho_kind, n)
    model = core.Model(P, rho, tau, algo)
    MU0 = starts_of(name, n)
    m = len(MU0)
    rows, curves = [], []
    rec = {}

    def record(t, Y, todo):
        rec["t"], rec["Y"] = t, Y

    fl = core.run_flows(model, MU0, FLOW_H, rtol=1e-10, atol=1e-13, deadline=deadline, record=record)
    zs = [model.lr, np.zeros(n)] + [np.log(np.maximum(e, 1e-300)) for e in fl["end"]]
    fps = core.fixed_points(model, zs)
    stable = [f for f in fps if f["maxre"] < 0]
    pred_flow = "converged" if (stable or not fps) else "not_converged"
    if algo == "ipo" and "t" in rec:
        viol, ratio, rate, ident = t5a_check(model, rec["t"], rec["Y"], MU0)
    else:
        viol = np.zeros(m, bool)
        ratio = rate = ident = np.full(m, np.nan)
    if "t" in rec:
        for i in range(min(2, m)):
            if algo == "ipo":
                E = model.E_tau(rec["Y"][i].T)
                curves.append(("ipo", rec["t"].tolist(), (E / max(E[0], 1e-300)).tolist()))
            else:
                d = np.abs(rec["Y"][i] - fl["end"][i][:, None]).sum(0)
                curves.append(("dpo", rec["t"].tolist(), d.tolist()))
    kappa = core.hodge_kappa(P)
    base = dict(matrix=name, family=meta["family"], n=n, kappa=round(kappa, 6), rho=rho_kind, tau=tau, algo=algo,
                n_fp=len(fps), fp_maxre=max([f["maxre"] for f in fps], default=np.nan),
                fp_maxim=max([f["maxim"] for f in fps], default=np.nan),
                fp_minmu=min([f["minmu"] for f in fps], default=np.nan))
    ends = {}
    for vname, sched in VARIANTS:
        if vname == "flow":
            o = fl
            horizon = fl["T"]
        else:
            o = core.run_discrete(model, MU0, sched, max_steps=STEPS[vname], deadline=deadline)
            horizon = o["steps"]
        ends[vname] = o["end"]
        for i in range(m):
            fp = nearest_fp(fps, fl["end"][i])
            if vname in ("flow", "poly"):
                pred = pred_flow
                radius = np.nan
            else:
                radius = core.discrete_radius(fp["eig"], sched) if fp is not None else np.nan
                pred = "converged" if (fp is None or radius < 1) else "not_converged"
            lab = core.label_of(bool(o["converged"][i]), o["amp"][i], o["amp_prev"][i])
            end = o["end"][i]
            rows.append(dict(base, variant=vname, start=i, label=lab, pred=pred,
                             agree=int((lab == "converged") == (pred == "converged")),
                             residual=float(o["residual"][i]), amp=float(o["amp"][i]),
                             amp_prev=float(o["amp_prev"][i]), horizon=float(horizon[i]), radius=radius,
                             E_tau_end=float(model.E_tau(end)[0]), E0_end=float(model.E_0(end)[0]),
                             E_tau4_end=float(model.E_tau(end, tau / 4)[0]),
                             t5a_violation=int(viol[i]) if vname == "flow" else 0,
                             t5a_max_ratio=float(ratio[i]) if vname == "flow" else np.nan,
                             etau_rate_min=float(rate[i]) if vname == "flow" else np.nan,
                             identity_resid=float(ident[i]) if vname == "flow" else np.nan,
                             flow_ok=int(fl["ok"][i])))
    return dict(rows=rows, curves=curves, seconds=time.time() - t0, bt_err=model.bt_max_err, key=(name, rho_kind, algo))


def select(fams, spec):
    keep = []
    for name, P, meta in fams:
        for s in spec.split(","):
            if s.startswith("F4k"):
                if meta["family"] == "F4" and abs(meta["kappa"] - float(s[3:])) < 1e-9:
                    keep.append((name, P, meta))
            elif meta["family"] == s:
                keep.append((name, P, meta))
    return keep


def figure(curves, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9})
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.8))
    for kind, t, y in curves:
        a = ax[0] if kind == "ipo" else ax[1]
        a.semilogy(t, np.maximum(y, 1e-18), lw=0.6, color="#0072B2" if kind == "ipo" else "#D55E00", alpha=0.5)
    tt = np.linspace(0, 60, 200)
    ax[0].semilogy(tt, np.exp(-tt), "k--", lw=1.2, label=r"$e^{-t}$ (T5a bound)")
    ax[0].set_xlim(0, 60)
    ax[0].set_ylim(1e-18, 2)
    ax[0].set_xlabel("time t")
    ax[0].set_ylabel(r"$E_\tau(\mu(t))/E_\tau(\mu(0))$")
    ax[0].set_title("averaged IPO")
    ax[0].legend(frameon=False)
    ax[1].set_xlim(0, 60)
    ax[1].set_ylim(1e-18, 2)
    ax[1].set_xlabel("time t")
    ax[1].set_ylabel(r"$\|\mu(t)-\mu(T)\|_1$")
    ax[1].set_title("averaged DPO")
    fig.tight_layout()
    fig.savefig(path + ".png", dpi=200)
    fig.savefig(path + ".pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", required=True)
    ap.add_argument("--tau", type=float, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--budget-h", type=float, default=1.5)
    ap.add_argument("--limit", type=int, default=0, help="smoke: only the first k matrices")
    a = ap.parse_args()
    t0 = time.time()
    deadline = t0 + 3600 * a.budget_h
    fams = select(core.all_families(), a.families)
    if a.limit:
        fams = fams[: a.limit]
    tasks = [(nm, P, meta, rk, a.tau, algo, deadline) for nm, P, meta in fams for rk in ("uniform", "tilted")
             for algo in ("dpo", "ipo")]
    rows, curves, done, failed = [], [], 0, []
    bt_err = 0.0
    with Pool(a.workers) as pool:
        for res in pool.imap_unordered(task_safe, tasks):
            done += 1
            if "error" in res:
                failed.append(res)
            else:
                rows += res["rows"]
                curves += res["curves"]
                bt_err = max(bt_err, res["bt_err"])
            if done % max(1, len(tasks) // 20) == 0:
                core.progress(done / len(tasks), dict(tasks_done=done, rows=len(rows), failed=len(failed)))
    rid = os.environ.get("LOOP_RUN_ID", "local")
    tag = f"{a.families.replace(',', '+')}_tau{a.tau}"
    out = core.run_dir()
    if not rows:
        print("no rows", failed[:3])
        sys.exit(2)
    with open(os.path.join(out, f"t5_grid_{tag}_{rid}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    try:
        figure(curves, os.path.join(out, "figures", f"t5_grid_{tag}_{rid}"))
    except Exception as e:  # a figure failure must not hide the numbers
        print("figure failed:", e)
    R = rows
    ipo_flow = [r for r in R if r["algo"] == "ipo" and r["variant"] == "flow"]
    dpo_cont = [r for r in R if r["algo"] == "dpo" and r["variant"] in ("flow", "poly")]
    dpo_const = [r for r in R if r["algo"] == "dpo" and r["variant"] in ("eta0.1", "eta0.01")]
    ipo_const = [r for r in R if r["algo"] == "ipo" and r["variant"] in ("eta0.1", "eta0.01")]
    fl = [r for r in R if r["variant"] in ("flow", "poly")]
    nanmax = lambda xs: float(np.nanmax(xs)) if len(xs) else float("nan")  # noqa: E731
    metrics = dict(
        t5a_violations=int(sum(r["t5a_violation"] for r in ipo_flow)),
        dpo_nonconvergent=int(sum(r["label"] != "converged" for r in dpo_cont)),
        label_agreement=float(np.mean([r["agree"] for r in R])),
        label_agreement_flow_poly=float(np.mean([r["agree"] for r in fl])),
        label_agreement_const_eta=float(np.mean([r["agree"] for r in R if r["variant"].startswith("eta")])),
        dpo_flow_nonconvergent=int(sum(r["label"] != "converged" for r in dpo_cont if r["variant"] == "flow")),
        dpo_poly_nonconvergent=int(sum(r["label"] != "converged" for r in dpo_cont if r["variant"] == "poly")),
        dpo_const_eta_nonconvergent=int(sum(r["label"] != "converged" for r in dpo_const)),
        dpo_const_eta_pred_unstable=int(sum(r["pred"] != "converged" for r in dpo_const)),
        ipo_const_eta_nonconvergent=int(sum(r["label"] != "converged" for r in ipo_const)),
        ipo_const_eta_pred_unstable=int(sum(r["pred"] != "converged" for r in ipo_const)),
        ipo_flow_nonconvergent=int(sum(r["label"] != "converged" for r in ipo_flow)),
        t5a_max_ratio=nanmax([r["t5a_max_ratio"] for r in ipo_flow]),
        etau_rate_min=float(np.nanmin([r["etau_rate_min"] for r in ipo_flow])) if ipo_flow else float("nan"),
        t5a_identity_max_resid=nanmax([r["identity_resid"] for r in ipo_flow]),
        dpo_multi_fp_cells=int(len({(r["matrix"], r["rho"]) for r in R if r["algo"] == "dpo" and r["n_fp"] > 1})),
        n_trajectories=len(R), n_tasks=len(tasks), tasks_failed=len(failed),
        coverage=float((len(tasks) - len(failed)) / len(tasks)),
        flow_solver_failures=int(sum(1 - r["flow_ok"] for r in R if r["variant"] == "flow")),
        bt_max_residual=bt_err,
    )
    dflow = [r for r in R if r["algo"] == "dpo" and r["variant"] == "flow"]
    state = dict(
        exploitability_E0=nanmax([r["E0_end"] for r in ipo_flow]),
        regularized_gap_Etau=nanmax([r["E_tau_end"] for r in ipo_flow]),
        max_real_eigenvalue=nanmax([r["fp_maxre"] for r in R if r["algo"] == "dpo"]),
        max_real_eigenvalue_ipo=nanmax([r["fp_maxre"] for r in R if r["algo"] == "ipo"]),
        oscillation_amplitude=nanmax([r["amp"] for r in dflow]),
        cyclic_share_kappa=float(np.mean(sorted({r["kappa"] for r in R}))),
        dpo_E_tau_end_median=float(np.nanmedian([r["E_tau_end"] for r in dflow])) if dflow else float("nan"),
        dpo_E_tau4_end_median=float(np.nanmedian([r["E_tau4_end"] for r in dflow])) if dflow else float("nan"),
    )
    hours = (time.time() - t0) / 3600
    core.write_result(metrics, state, cost=hours * a.workers / 8.0,
                      extra=dict(failed=[f["error"] for f in failed][:10], families=a.families, tau=a.tau))
    print(json_dump(metrics), json_dump(state))
    if metrics["coverage"] < 0.9:
        sys.exit(3)


def json_dump(x):
    import json

    return json.dumps(x, default=float)


def task_safe(args):
    try:
        return task(args)
    except Exception as e:
        import traceback

        return dict(error=f"{args[0]} {args[3]} {args[5]}: {e!r} {traceback.format_exc()[-600:]}")


if __name__ == "__main__":
    main()
