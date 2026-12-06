"""R1 (node n09): cyclic share of the Chatbot Arena preference matrix vs a BT null, and intransitive triads.

    python real/r1_arena.py --dataset 140k [--min-battles 50] [--boot 1000]
    python real/r1_arena.py --control          # planted-kappa synthetic votes, no download

Statistics (all on the Hodge decomposition of Y = logit(P_hat) on the complete graph, theory C1):
  kappa            = ||curl part||^2 / ||Y||^2 on the main matrix (cyclic_share_kappa)
  kappa_null       = the same statistic on votes resampled from the fitted BT model (same pair counts, same tie rates)
  kappa_excess     = kappa - mean(kappa_null)          (point estimate of the cycles beyond sampling noise)
  kappa_excess_ci  = kappa_excess -/+ the bootstrap spread of kappa (centred: the bootstrap's own extra noise removed)
  kappa_excess_ci_naive = percentiles of (kappa_boot - mean kappa_null), as written in the node; biased upward by about
                     one noise share because each bootstrap adds a second round of noise
  p_null_tail      = share of BT-null draws with kappa_null >= kappa
  kappa_debiased   = (||curl||^2 - (1 - 2/n) sum v_e) / (||Y||^2 - sum v_e), v_e the delta-method variance of Y_e
Bootstrap = resampling all votes of the main set with replacement (multinomial over (pair, outcome) cells).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from real.arena import bt_fit, build, counts, hodge, load_votes, logit_hat, sig  # noqa: E402

RUN = os.environ.get("LOOP_RUN_DIR", "runs_local/r1")
os.makedirs(RUN, exist_ok=True)
T0 = time.time()


def progress(frac, **m):
    with open(os.path.join(RUN, "progress.jsonl"), "a") as f:
        f.write(json.dumps({"fraction": round(frac, 3), "metrics": m}) + "\n")
    print(f"[{time.time() - T0:7.1f}s] {frac:.2f} {m}", flush=True)


# ----------------------------------------------------------------------------------------------- cells

def cells_from_votes(votes, models):
    """c[e, o] for pairs e = (i<j) and outcome o in (i wins, tie, j wins)."""
    idx = {m: k for k, m in enumerate(models)}
    keep = votes["model_a"].isin(idx) & votes["model_b"].isin(idx)
    a = votes.loc[keep, "model_a"].map(idx).to_numpy()
    b = votes.loc[keep, "model_b"].map(idx).to_numpy()
    y = votes.loc[keep, "y"].to_numpy(float)
    i, j = np.minimum(a, b), np.maximum(a, b)
    yi = np.where(a == i, y, 1 - y)                      # outcome from i's side
    n = len(models)
    iu = np.triu_indices(n, 1)
    eid = np.full((n, n), -1); eid[iu] = np.arange(len(iu[0]))
    e = eid[i, j]
    o = np.where(yi == 1, 0, np.where(yi == 0.5, 1, 2))
    c = np.zeros((len(iu[0]), 3))
    np.add.at(c, (e, o), 1)
    return c


def mats_from_cells(c, n):
    iu = np.triu_indices(n, 1)
    W = np.zeros((n, n)); N = np.zeros((n, n))
    W[iu] = c[:, 0] + 0.5 * c[:, 1]; N[iu] = c.sum(1)
    W.T[iu] = c[:, 2] + 0.5 * c[:, 1]; N.T[iu] = N[iu]
    return W, N


def stats_from_cells(c, n, obs_mask=None, want_g2=False):
    """All per-draw statistics. obs_mask (upper-tri edges) marks edges with data; others are BT-imputed."""
    W, N = mats_from_cells(c, n)
    iu = np.triu_indices(n, 1)
    Y = logit_hat(W, N)
    r = None
    if obs_mask is not None and not obs_mask.all() or want_g2:
        r = bt_fit(W, N)
    if obs_mask is not None and not obs_mask.all():
        D = r[:, None] - r[None, :]
        M = np.zeros((n, n), bool); M[iu] = obs_mask; M = M | M.T
        Y = np.where(M, Y, D); np.fill_diagonal(Y, 0)
    kappa, s, R = hodge(Y)
    # delta-method variance of Y_e (observed edges only)
    Ne = np.maximum(c.sum(1), 1)
    p = (c[:, 0] + 0.5 * c[:, 1] + 0.5) / (Ne + 1)
    m2 = (c[:, 0] + 0.25 * c[:, 1]) / Ne
    vy = np.maximum(m2 - ((c[:, 0] + 0.5 * c[:, 1]) / Ne) ** 2, 1e-6)
    v = vy / (Ne * p ** 2 * (1 - p) ** 2)
    if obs_mask is not None:
        v = np.where(obs_mask, v, 0.0)
    Ry, Yy = (R[iu] ** 2).sum(), (Y[iu] ** 2).sum()
    k_db = (Ry - (1 - 2 / n) * v.sum()) / (Yy - v.sum())
    # inverse-variance weighted Hodge
    w = np.zeros((n, n)); w[iu] = 1 / v if obs_mask is None else np.where(obs_mask, 1 / np.maximum(v, 1e-12), 1 / np.median(v[obs_mask]))
    w = w + w.T
    k_w, _, _ = hodge(Y, w)
    # P-scale Hodge (A = P - 1/2), the matrix the dynamics see
    P = sig(Y)
    k_P, _, RP = hodge(P - 0.5)
    out = dict(kappa=kappa, kappa_debiased=k_db, kappa_weighted=k_w, kappa_P=k_P,
               noise_energy_share=v.sum() / Yy)
    if want_g2:
        Sm = sig(r[:, None] - r[None, :])
        Wv, Nv = W[iu], N[iu]
        ph = np.clip(Wv / np.maximum(Nv, 1), 1e-12, 1 - 1e-12)
        ll_sat = (Wv * np.log(ph) + (Nv - Wv) * np.log1p(-ph)).sum()
        ll_bt = (Wv * np.log(Sm[iu]) + (Nv - Wv) * np.log1p(-Sm[iu])).sum()
        out["G2"] = 2 * (ll_sat - ll_bt)
    return out, Y, R, RP, r


def triad_orient(Y, T):
    i, j, k = T
    a, b, cc = Y[i, j] > 0, Y[j, k] > 0, Y[k, i] > 0
    a2, b2, c2 = Y[i, j] < 0, Y[j, k] < 0, Y[k, i] < 0
    return np.where(a & b & cc, 1, np.where(a2 & b2 & c2, -1, 0)).astype(np.int8)


# ----------------------------------------------------------------------------------------------- analysis

def analyze(c, models, n_boot, rng, label, obs_mask=None, triads=True):
    n = len(models)
    T_votes = int(c.sum())
    base, Y, R, RP, _ = stats_from_cells(c, n, obs_mask, want_g2=True)
    iu = np.triu_indices(n, 1)
    # BT null: same pair totals and tie rates, decisive votes from the BT fit on these votes
    W, N = mats_from_cells(c, n)
    r_hat = bt_fit(W, N)
    Ne = np.maximum(c.sum(1), 1)
    t = c[:, 1] / Ne
    Sbt = sig(r_hat[:, None] - r_hat[None, :])[iu]
    q = np.clip((Sbt - t / 2) / np.maximum(1 - t, 1e-12), 0, 1)
    pnull = np.stack([(1 - t) * q, t, (1 - t) * (1 - q)], 1) * c.sum(1)[:, None]
    pnull = (pnull / pnull.sum()).ravel()
    pboot = (c / c.sum()).ravel()
    keys = ["kappa", "kappa_debiased", "kappa_weighted", "kappa_P", "G2"]
    B = {k: np.zeros(n_boot) for k in keys}; Nl = {k: np.zeros(n_boot) for k in keys}
    if triads:
        T = np.array([(i, j, k) for i in range(n) for j in range(i + 1, n) for k in range(j + 1, n)]).T
        o0 = triad_orient(Y, T)
        supp = np.zeros(T.shape[1]); ntri_b = np.zeros(n_boot); ntri_n = np.zeros(n_boot)
    for b in range(n_boot):
        cb = rng.multinomial(T_votes, pboot).reshape(c.shape).astype(float)
        sb, Yb, *_ = stats_from_cells(cb, n, obs_mask, want_g2=True)
        cn = rng.multinomial(T_votes, pnull).reshape(c.shape).astype(float)
        sn, Yn, *_ = stats_from_cells(cn, n, obs_mask, want_g2=True)
        for k in keys:
            B[k][b] = sb[k]; Nl[k][b] = sn[k]
        if triads:
            ob = triad_orient(Yb, T)
            supp += (ob == o0) & (o0 != 0)
            ntri_b[b] = (ob != 0).sum(); ntri_n[b] = (triad_orient(Yn, T) != 0).sum()
        if (b + 1) % max(1, n_boot // 10) == 0:
            progress(0.1 + 0.8 * (b + 1) / n_boot, **{f"{label}_boot_done": b + 1})
    k0 = base["kappa"]
    exc = k0 - Nl["kappa"].mean()
    spread = B["kappa"] - B["kappa"].mean()
    res = dict(
        n_models=n, n_pairs=len(iu[0]), n_votes=T_votes,
        min_pair_battles=int(c.sum(1).min()), median_pair_battles=float(np.median(c.sum(1))),
        tie_share=float(c[:, 1].sum() / c.sum()),
        cyclic_share_kappa=k0,
        kappa_boot_mean=float(B["kappa"].mean()), kappa_boot_ci=[float(np.quantile(B["kappa"], .025)), float(np.quantile(B["kappa"], .975))],
        kappa_null_mean=float(Nl["kappa"].mean()), kappa_null_sd=float(Nl["kappa"].std()),
        kappa_null_q95=float(np.quantile(Nl["kappa"], .95)),
        kappa_excess=float(exc),
        kappa_excess_ci=[float(exc - np.quantile(spread, .975)), float(exc - np.quantile(spread, .025))],
        kappa_excess_ci_naive=[float(np.quantile(B["kappa"], .025) - Nl["kappa"].mean()), float(np.quantile(B["kappa"], .975) - Nl["kappa"].mean())],
        kappa_excess_z=float(exc / max(Nl["kappa"].std(), 1e-15)),
        p_null_tail=float((Nl["kappa"] >= k0).mean()),
        kappa_debiased=base["kappa_debiased"],
        kappa_debiased_ci=[float(2 * base["kappa_debiased"] - np.quantile(B["kappa_debiased"], .975)),
                           float(2 * base["kappa_debiased"] - np.quantile(B["kappa_debiased"], .025))],
        kappa_debiased_null_mean=float(Nl["kappa_debiased"].mean()),
        kappa_weighted=base["kappa_weighted"], kappa_weighted_null_mean=float(Nl["kappa_weighted"].mean()),
        kappa_weighted_excess=float(base["kappa_weighted"] - Nl["kappa_weighted"].mean()),
        kappa_weighted_p_null_tail=float((Nl["kappa_weighted"] >= base["kappa_weighted"]).mean()),
        kappa_P=base["kappa_P"], kappa_P_null_mean=float(Nl["kappa_P"].mean()),
        noise_energy_share=base["noise_energy_share"],
        G2=base["G2"], G2_null_mean=float(Nl["G2"].mean()), G2_p_null_tail=float((Nl["G2"] >= base["G2"]).mean()),
        beta_max_cyclic_P=float(np.abs(np.linalg.eigvals(RP).imag).max()),
        bt_scores=dict(zip(models, map(float, r_hat))),
    )
    extra = dict(Y=Y, R=R, boot=B, null=Nl, r=r_hat)
    if triads:
        supp /= n_boot
        res.update(n_intransitive_triads=int((o0 != 0).sum()), n_triads=int(T.shape[1]),
                   n_intransitive_null_mean=float(ntri_n.mean()), n_intransitive_null_q95=float(np.quantile(ntri_n, .95)),
                   n_intransitive_boot_mean=float(ntri_b.mean()),
                   n_triads_support95=int((supp >= .95).sum()), n_triads_support80=int((supp >= .8).sum()))
        rows = []
        for m in np.nonzero(o0)[0]:
            i, j, k = T[:, m]
            if o0[m] < 0:
                j, k = k, j                            # write as i > j > k > i
            rows.append(dict(a=models[i], b=models[j], c=models[k], P_ab=sig(Y[i, j]), P_bc=sig(Y[j, k]), P_ca=sig(Y[k, i]),
                             N_ab=N[i, j], N_bc=N[j, k], N_ca=N[k, i], curl=Y[i, j] + Y[j, k] + Y[k, i],
                             support=supp[m]))
        extra["triads"] = pd.DataFrame(rows).sort_values("support", ascending=False) if rows else pd.DataFrame()
    return res, extra


# ----------------------------------------------------------------------------------------------- control

def planted_votes(rng, n=20, kappa_true=0.05, scale=0.6, tie=0.2):
    s = rng.normal(0, scale, n)
    G = s[:, None] - s[None, :]
    X = rng.normal(size=(n, n)); X = X - X.T
    _, _, C = hodge(X)
    iu = np.triu_indices(n, 1)
    if kappa_true > 0:
        C *= np.sqrt(kappa_true / (1 - kappa_true) * (G[iu] ** 2).sum() / (C[iu] ** 2).sum())
    else:
        C *= 0
    Yt = G + C
    rows = []
    for i, j in zip(*iu):
        Nij = int(np.exp(rng.uniform(np.log(60), np.log(3000))))
        if (i, j) == (n - 2, n - 1):
            Nij = 20                                     # one pair below 50: main set must drop one model
        p = sig(Yt[i, j]); q = np.clip((p - tie / 2) / (1 - tie), 0, 1)
        o = rng.choice(3, size=Nij, p=[(1 - tie) * q, tie, (1 - tie) * (1 - q)])
        rows.append(pd.DataFrame(dict(model_a=f"m{i:02d}", model_b=f"m{j:02d}", y=np.select([o == 0, o == 1], [1.0, 0.5], 0.0))))
    v = pd.concat(rows, ignore_index=True)
    flip = rng.random(len(v)) < 0.5                       # random seat order
    a, b = v["model_a"].copy(), v["model_b"].copy()
    v.loc[flip, "model_a"], v.loc[flip, "model_b"] = b[flip], a[flip]
    v.loc[flip, "y"] = 1 - v.loc[flip, "y"]
    return v, Yt


# ----------------------------------------------------------------------------------------------- figures

def figures(models, P, r, boot, null, k0, tag):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # figures are optional
        print("no matplotlib:", e); return
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10})
    o = np.argsort(-r)
    n = len(models)
    fig, ax = plt.subplots(figsize=(max(5, .16 * n + 2), max(4.5, .16 * n + 1.5)))
    im = ax.imshow(P[np.ix_(o, o)], cmap="RdBu_r", vmin=0, vmax=1)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels([models[k][:28] for k in o], rotation=90, fontsize=5)
    ax.set_yticklabels([models[k][:28] for k in o], fontsize=5)
    ax.set_title(f"Arena $\\hat P$ (row beats column), ordered by BT score [{tag}]")
    fig.colorbar(im, ax=ax, fraction=.04)
    fig.tight_layout(); fig.savefig(os.path.join(RUN, f"P_heatmap_{tag}.png"), dpi=150); fig.savefig(os.path.join(RUN, f"P_heatmap_{tag}.pdf"))
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(4.5, 3))
    ax.hist(null, bins=40, alpha=.6, color="#999999", label="BT null")
    ax.hist(boot, bins=40, alpha=.6, color="#0072B2", label="bootstrap")
    ax.axvline(k0, color="#D55E00", lw=2, label=r"observed $\kappa$")
    ax.set_xlabel(r"cyclic share $\kappa$ of logit$(\hat P)$"); ax.set_ylabel("draws"); ax.legend(frameon=False)
    ax.set_title(f"Cyclic share vs BT null [{tag}]")
    fig.tight_layout(); fig.savefig(os.path.join(RUN, f"kappa_null_{tag}.png"), dpi=150); fig.savefig(os.path.join(RUN, f"kappa_null_{tag}.pdf"))
    plt.close(fig)


def save_matrix(M, models, name):
    pd.DataFrame(M, index=models, columns=models).to_csv(os.path.join(RUN, name), float_format="%.6g")


def jsonable(x):
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


# ----------------------------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="140k")
    ap.add_argument("--min-battles", type=int, default=50)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--no-side", action="store_true")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    progress(0.0, stage="start")

    if a.control:
        out = {}
        for kt_target in (0.05, 0.0):
            votes, Yt = planted_votes(np.random.default_rng(1), kappa_true=kt_target)
            M = build(votes, a.min_battles)
            assert len(M["models"]) == 19, f"max-clique main set has {len(M['models'])} models, expected 19"
            keep = [int(m[1:]) for m in M["models"]]
            kt = hodge(Yt[np.ix_(keep, keep)])[0]          # true kappa on the selected main set
            c = cells_from_votes(votes, M["models"])
            res, ex = analyze(c, M["models"], a.boot, rng, f"control{kt_target}", triads=False)
            out[f"planted_{kt_target}"] = dict(kappa_true=kt, **{k: v for k, v in res.items() if k != "bt_scores"})
            print(json.dumps(jsonable(out[f"planted_{kt_target}"]), indent=1))
        p5, p0 = out["planted_0.05"], out["planted_0.0"]
        metrics = dict(kappa_debiased=p5["kappa_debiased"], kappa_true=p5["kappa_true"],
                       cyclic_share_kappa=p5["cyclic_share_kappa"], kappa_excess=p5["kappa_excess"],
                       kappa_excess_null_planted=p0["kappa_excess"], kappa_excess_ci_null_planted=p0["kappa_excess_ci"],
                       kappa_excess_ci_naive_null_planted=p0["kappa_excess_ci_naive"],
                       p_null_tail_null_planted=p0["p_null_tail"], kappa_debiased_null_planted=p0["kappa_debiased"],
                       control_abs_err=abs(p5["kappa_debiased"] - p5["kappa_true"]))
        ok = metrics["control_abs_err"] < 0.005 and abs(p0["kappa_excess"]) < 3 * max(p0["kappa_null_sd"], 1e-6)
        json.dump(jsonable(out), open(os.path.join(RUN, "control_detail.json"), "w"), indent=1)
        json.dump(jsonable(dict(metrics=metrics, state=dict(cyclic_share_kappa=p5["cyclic_share_kappa"]),
                                cost=4 * (time.time() - T0) / 3600, control_pass=bool(ok))),
                  open(os.path.join(RUN, "result.json"), "w"), indent=1)
        progress(1.0, control_pass=bool(ok))
        sys.exit(0 if ok else 3)

    votes = load_votes(a.dataset)
    if len(votes) < 1000:
        print("too few votes:", len(votes)); sys.exit(2)
    progress(0.05, n_votes=len(votes), stage="downloaded")
    M = build(votes, a.min_battles)
    models = M["models"]
    print(f"dataset {votes.attrs.get('dataset')} raw={votes.attrs.get('n_raw')} kept={len(votes)} all_models={len(M['all_models'])} "
          f"main={len(models)} hash={M['hash']}", flush=True)
    if len(models) < 3:
        print("main set too small"); sys.exit(2)
    c = cells_from_votes(votes, models)
    res, ex = analyze(c, models, a.boot, rng, "main")
    tag = f"{a.dataset}_mb{a.min_battles}"
    save_matrix(M["P"], models, f"P_main_{tag}.csv"); save_matrix(M["N"], models, f"N_main_{tag}.csv")
    save_matrix(ex["R"], models, f"curl_main_{tag}.csv")
    if len(ex.get("triads", [])):
        ex["triads"].to_csv(os.path.join(RUN, f"triads_{tag}.csv"), index=False, float_format="%.5g")
    pd.DataFrame({"kappa_boot": ex["boot"]["kappa"], "kappa_null": ex["null"]["kappa"],
                  "kappa_debiased_boot": ex["boot"]["kappa_debiased"], "kappa_debiased_null": ex["null"]["kappa_debiased"],
                  "kappa_weighted_boot": ex["boot"]["kappa_weighted"], "kappa_weighted_null": ex["null"]["kappa_weighted"]}
                 ).to_csv(os.path.join(RUN, f"kappa_draws_{tag}.csv"), index=False, float_format="%.6g")
    figures(models, M["P"], ex["r"], ex["boot"]["kappa"], ex["null"]["kappa"], res["cyclic_share_kappa"], tag)

    side = {}
    if not a.no_side:
        # side matrix: all models, pairs below min_battles imputed by the BT fit (refit in every draw)
        am = M["all_models"]
        cs = cells_from_votes(votes, am)
        obs = cs.sum(1) >= a.min_battles
        sres, sex = analyze(cs, am, max(200, a.boot // 5), np.random.default_rng(a.seed + 1), "side", obs_mask=obs, triads=False)
        side = {f"side_{k}": v for k, v in sres.items() if k != "bt_scores"}
        side["side_imputed_share"] = M["imputed_share"]
        save_matrix(M["P_side"], am, f"P_side_{tag}.csv"); save_matrix(M["N_all"], am, f"N_side_{tag}.csv")

    bt = res.pop("bt_scores")
    pd.Series(bt).sort_values(ascending=False).to_csv(os.path.join(RUN, f"bt_scores_{tag}.csv"), header=["bt_score"])
    metrics = dict(res, **side, dataset=votes.attrs.get("dataset"), n_votes_total=len(votes),
                   n_models_all=len(M["all_models"]), min_battles=a.min_battles, matrix_hash=M["hash"],
                   kappa_excess_ci_lo=res["kappa_excess_ci"][0], kappa_excess_ci_hi=res["kappa_excess_ci"][1])
    state = dict(cyclic_share_kappa=res["cyclic_share_kappa"])
    top = ex.get("triads", pd.DataFrame()).head(15)
    with open(os.path.join(RUN, f"section_{tag}.md"), "w") as f:
        f.write(f"## R1 Arena cyclic share [{tag}]\n\n{votes.attrs.get('dataset')}: {len(votes)} votes, {len(M['all_models'])} models; "
                f"main set {res['n_models']} models, {res['n_votes']} votes, min pair battles {res['min_pair_battles']}; hash {M['hash']}.\n\n")
        for k in ["cyclic_share_kappa", "kappa_null_mean", "kappa_null_sd", "kappa_excess", "kappa_excess_ci", "kappa_excess_ci_naive",
                  "p_null_tail", "kappa_debiased", "kappa_debiased_ci", "kappa_weighted", "kappa_weighted_excess", "kappa_P",
                  "G2", "G2_null_mean", "G2_p_null_tail", "n_intransitive_triads", "n_intransitive_null_mean", "n_triads_support95"]:
            f.write(f"- {k}: {jsonable(res.get(k))}\n")
        for k, v in side.items():
            f.write(f"- {k}: {jsonable(v)}\n")
        if len(top):
            f.write("\nTop intransitive triads (a > b > c > a) by bootstrap support:\n\n```\n" + top.to_string(index=False) + "\n```\n")
    json.dump(jsonable(dict(metrics=metrics, state=state, cost=4 * (time.time() - T0) / 3600, tracking_url="")),
              open(os.path.join(RUN, "result.json"), "w"), indent=1)
    progress(1.0, cyclic_share_kappa=res["cyclic_share_kappa"], kappa_excess=res["kappa_excess"])


if __name__ == "__main__":
    main()
