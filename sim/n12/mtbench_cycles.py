#!/usr/bin/env python3
"""Block 12 (R4): how cyclic is the per-question 6-model preference matrix of MT-Bench?

Data: lmsys/mt_bench_human_judgments (ungated). Splits: "human" (expert votes) and
"gpt4_pair" (GPT-4 as judge, one vote per question, turn and model pair).

Pipeline for one "level" (what a unit is: question x turn, question, category, ..., all):
  1. counts W[u,k] (score of model i over model j, ties = 1/2) and N[u,k] per unit u and pair k=(i<j).
  2. smoothing prior P0 over the 15 pairs: Chatbot Arena P-hat of the same six models
     (lmarena-ai/arena-human-preference-55k, ungated), each Arena pair rate shrunk toward the Arena BT fit with
     10 pseudo-votes; fallback for models missing from Arena: the pooled MT-Bench P-hat of the same split.
  3. smoothed P~[u,k] = (W + m P0) / (N + m), m chosen by exact leave-one-vote-out log-likelihood.
  4. kappa = Hodge cyclic share of logit(P~) on the complete graph (curl / total, convention C1);
     triad statistic T = largest weakest-link strength min(|P~-1/2|) over majority 3-cycles (0 if none).
  5. BT null per unit: truth = per-unit BT MAP fit (Gaussian prior around the pooled BT scores, precision rho by
     10-fold CV); resample every vote of the real design (same pairs and counts, same tie rate), smooth the same way,
     recompute kappa and T. One-sided p-values; a unit is "cyclic above null" when its triad test has p < 0.05
     (so it has a majority 3-cycle stronger than BT noise gives).
  6. null distribution of the share of cyclic-above-null units (pick one null draw per unit as pseudo-data),
     global tests (sum of kappa, sum of T), BH discoveries, Storey pi1.
  7. held-out (10-fold over votes) log-likelihood of: pooled BT, pooled saturated, per-unit BT, per-unit saturated
     shrunk toward the per-unit BT fit (cycle model), per-unit saturated shrunk toward Arena, toward pooled.
     cycle_gain_cv = LL(per-unit cycle model) - LL(per-unit BT), with a bootstrap over units.

Modes: real data (--split), synthetic BT control (--synthetic bt: real design, BT truth; the triad test's
false-positive share must be <= ~0.05), planted cycles (--synthetic planted: power).
Writes $LOOP_RUN_DIR/result.json (metrics, state, tables) and progress.jsonl.
"""
import argparse
import itertools
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

T0 = time.time()
RUN_DIR = os.environ.get("LOOP_RUN_DIR", "./n12_out")
os.makedirs(RUN_DIR, exist_ok=True)

MT_REPO = "lmsys/mt_bench_human_judgments"
ARENA_REPO = "lmarena-ai/arena-human-preference-55k"
CATS = ["writing", "roleplay", "reasoning", "math", "coding", "extraction", "stem", "humanities"]
ARENA_ALIAS = {
    "gpt-4": ["gpt-4-0314", "gpt-4"],
    "gpt-3.5-turbo": ["gpt-3.5-turbo-0314", "gpt-3.5-turbo-0301", "gpt-3.5-turbo"],
    "claude-v1": ["claude-1", "claude-v1"],
    "vicuna-13b-v1.2": ["vicuna-13b", "vicuna-13b-v1.2"],
    "alpaca-13b": ["alpaca-13b"],
    "llama-13b": ["llama-13b"],
}
NM = 6
PAIRS = list(itertools.combinations(range(NM), 2))
KP = len(PAIRS)
PIDX = {p: k for k, p in enumerate(PAIRS)}
B_INC = np.zeros((KP, NM))
for _k, (_i, _j) in enumerate(PAIRS):
    B_INC[_k, _i] = 1.0
    B_INC[_k, _j] = -1.0
# complete graph: least-squares potential s = B^T Y / n, gradient part G Y with G = B B^T / n
Q_CURL = np.eye(KP) - B_INC @ B_INC.T / NM
TRIADS = list(itertools.combinations(range(NM), 3))
TRI_K = np.array([[PIDX[(a, b)], PIDX[(b, c)], PIDX[(a, c)]] for a, b, c in TRIADS])
EPS = 1e-9


def progress(frac, **metrics):
    with open(os.path.join(RUN_DIR, "progress.jsonl"), "a") as f:
        f.write(json.dumps({"fraction": round(frac, 3), "metrics": metrics, "elapsed_s": round(time.time() - T0, 1)}) + "\n")


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def category(qid):
    return CATS[(int(qid) - 81) // 10]


# ----------------------------------------------------------------------------- data

def load_mtbench(split):
    from huggingface_hub import hf_hub_download, list_repo_files
    files = [f for f in list_repo_files(MT_REPO, repo_type="dataset") if f.startswith(f"data/{split}-")]
    if not files:
        raise RuntimeError(f"no parquet file for split {split} in {MT_REPO}")
    path = hf_hub_download(MT_REPO, files[0], repo_type="dataset")
    df = pd.read_parquet(path, columns=["question_id", "model_a", "model_b", "winner", "judge", "turn"])
    df["judge"] = df["judge"].astype(str)
    w = df["winner"].astype(str)
    score = np.where(w == "model_a", 1.0, np.where(w == "model_b", 0.0, np.where(w.str.startswith("tie"), 0.5, np.nan)))
    df["ya"] = score
    n_bad = int(np.isnan(score).sum())
    df = df[~np.isnan(score)].reset_index(drop=True)
    return df, {"file": files[0], "rows": int(len(df) + n_bad), "rows_unparsed_winner": n_bad,
                "winner_values": {str(k): int(v) for k, v in w.value_counts().items()}}


def votes_from_df(df, models):
    mi = {m: i for i, m in enumerate(models)}
    ia = df["model_a"].map(mi).to_numpy()
    ib = df["model_b"].map(mi).to_numpy()
    ya = df["ya"].to_numpy(float)
    lo = np.minimum(ia, ib)
    hi = np.maximum(ia, ib)
    k = np.array([PIDX[(a, b)] for a, b in zip(lo, hi)])
    y = np.where(ia < ib, ya, 1.0 - ya)
    return k, y


def load_arena(models):
    """Arena counts over the six MT-Bench models. Returns (W, N, mapped-name dict) or (None, None, info)."""
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(ARENA_REPO, "train.csv", repo_type="dataset")
    ar = pd.read_csv(path, usecols=["model_a", "model_b", "winner_model_a", "winner_model_b", "winner_tie"])
    names = set(ar["model_a"]).union(set(ar["model_b"]))
    mapping = {}
    for m in models:
        for alias in ARENA_ALIAS.get(m, [m]):
            if alias in names:
                mapping[alias] = m
                break
    inv = {v: k for k, v in mapping.items()}
    sub = ar[ar["model_a"].isin(mapping) & ar["model_b"].isin(mapping)].copy()
    sub["ma"] = sub["model_a"].map(mapping)
    sub["mb"] = sub["model_b"].map(mapping)
    sub = sub[sub["ma"] != sub["mb"]]
    sub["ya"] = sub["winner_model_a"].astype(float) + 0.5 * sub["winner_tie"].astype(float)
    k, y = votes_from_df(pd.DataFrame({"model_a": sub["ma"].to_numpy(), "model_b": sub["mb"].to_numpy(),
                                       "ya": sub["ya"].to_numpy()}), models)
    W = np.bincount(k, weights=y, minlength=KP)
    N = np.bincount(k, minlength=KP).astype(float)
    info = {"source": ARENA_REPO, "rows_total": int(len(ar)), "rows_used": int(len(sub)),
            "names": {m: inv.get(m) for m in models}, "pair_counts": N.astype(int).tolist(),
            "tie_rate": float(sub["winner_tie"].mean()) if len(sub) else None}
    return W, N, info


# ----------------------------------------------------------------------------- statistics

def bt_map(W, N, s0, rho, iters=50):
    """Batched BT MAP: W,N (U,KP); s0 (U,NM) or (NM,); prior precision rho. Returns (U,NM)."""
    U = W.shape[0]
    s0 = np.broadcast_to(s0, (U, NM)).astype(float)
    s = s0.copy()
    eye = np.eye(NM)
    for _ in range(iters):
        sg = sigmoid(s @ B_INC.T)
        g = (W - N * sg) @ B_INC - rho * (s - s0)
        wg = N * sg * (1 - sg)
        H = -np.einsum("ki,uk,kj->uij", B_INC, wg, B_INC) - rho * eye
        step = np.linalg.solve(H, -g[..., None])[..., 0]
        s = s + step
        if np.max(np.abs(step)) < 1e-10:
            break
    return s - s.mean(axis=1, keepdims=True) + s0.mean(axis=1, keepdims=True)


def pooled_bt(W, N):
    return bt_map(W.sum(0, keepdims=True), N.sum(0, keepdims=True), np.zeros(NM), 1e-6)[0]


def kappa_of(P):
    Y = logit(P)
    c = Y @ Q_CURL.T
    tot = np.sum(Y * Y, axis=-1)
    return np.where(tot > 1e-12, np.sum(c * c, axis=-1) / np.maximum(tot, 1e-300), 0.0)


def triad_stat(P):
    """Weakest-link strength of the strongest majority 3-cycle (0 if none) and number of cyclic triads."""
    x = P[..., TRI_K] - 0.5  # (..., 20, 3): (ab, bc, ac)
    c1 = np.minimum(np.minimum(x[..., 0], x[..., 1]), -x[..., 2])
    c2 = np.minimum(np.minimum(-x[..., 0], -x[..., 1]), x[..., 2])
    st = np.maximum(np.maximum(c1, c2), 0.0)
    return st.max(axis=-1), (st > 0).sum(axis=-1)


def smooth(W, N, P0, m):
    if np.isinf(m):
        return np.broadcast_to(P0, W.shape).copy()
    return (W + m * P0) / (N + m)


def ll(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return y * np.log(p) + (1 - y) * np.log(1 - p)


NULL_RHO = None  # set from --null-rho
M_GRID = np.concatenate([np.logspace(-1, 3, 33), [np.inf]])
RHO_GRID = np.logspace(-2, 2, 17)


def loo_m(u, k, y, W, N, P0):
    """Exact leave-one-vote-out mean log-lik of the shrinkage P~ = (W + m P0)/(N + m) for each m."""
    Wv, Nv, P0v = W[u, k] - y, N[u, k] - 1, np.broadcast_to(P0, W.shape)[u, k]
    out = []
    for m in M_GRID:
        p = P0v if np.isinf(m) else (Wv + m * P0v) / (Nv + m)
        out.append(float(ll(y, p).mean()))
    return np.array(out)


def counts(u, k, y, U, mask=None):
    if mask is not None:
        u, k, y = u[mask], k[mask], y[mask]
    W = np.zeros((U, KP))
    N = np.zeros((U, KP))
    np.add.at(W, (u, k), y)
    np.add.at(N, (u, k), 1.0)
    return W, N


def cv_models(u, k, y, U, P0, rng, folds=10, n_boot=2000):
    """Held-out log-lik per vote of the competing models (10-fold CV over votes)."""
    fold = rng.permutation(len(y)) % folds
    pred = {}
    # grid models: store predictions for every grid value, pick the best afterwards
    grid_pred = {"unit_bt": np.zeros((len(RHO_GRID), len(y))),
                 "unit_sat_to_arena": np.zeros((len(M_GRID), len(y))),
                 "unit_sat_to_pooled": np.zeros((len(M_GRID), len(y)))}
    pred["pooled_bt"] = np.zeros(len(y))
    pred["pooled_sat"] = np.zeros(len(y))
    tr_store = []
    for f in range(folds):
        te = fold == f
        W, N = counts(u, k, y, U, ~te)
        s_pool = pooled_bt(W, N)
        Wt, Nt = W.sum(0), N.sum(0)
        P_pool_sat = (Wt + 0.5) / (Nt + 1.0)
        pred["pooled_bt"][te] = sigmoid(s_pool @ B_INC.T)[k[te]]
        pred["pooled_sat"][te] = P_pool_sat[k[te]]
        S = []
        for r, rho in enumerate(RHO_GRID):
            s = bt_map(W, N, s_pool, rho)
            S.append(s)
            grid_pred["unit_bt"][r, te] = sigmoid(s @ B_INC.T)[u[te], k[te]]
        for a, m in enumerate(M_GRID):
            grid_pred["unit_sat_to_arena"][a, te] = smooth(W, N, P0, m)[u[te], k[te]]
            grid_pred["unit_sat_to_pooled"][a, te] = smooth(W, N, P_pool_sat, m)[u[te], k[te]]
        tr_store.append((te, W, N, S))
    best = {}
    for name, G in grid_pred.items():
        scores = ll(y[None, :], G).mean(axis=1)
        b = int(np.argmax(scores))
        pred[name] = G[b]
        grid = RHO_GRID if name == "unit_bt" else M_GRID
        best[name] = {"value": float(grid[b]), "grid_ll": [round(float(s), 6) for s in scores]}
    rbest = int(np.argmax(ll(y[None, :], grid_pred["unit_bt"]).mean(axis=1)))
    # cycle model: per-unit saturated shrunk toward the per-unit BT fit (at the CV-best rho)
    G = np.zeros((len(M_GRID), len(y)))
    for te, W, N, S in tr_store:
        Pbt = sigmoid(S[rbest] @ B_INC.T)
        for a, m in enumerate(M_GRID):
            G[a, te] = smooth(W, N, Pbt, m)[u[te], k[te]]
    scores = ll(y[None, :], G).mean(axis=1)
    b = int(np.argmax(scores))
    pred["unit_sat_to_unit_bt"] = G[b]
    best["unit_sat_to_unit_bt"] = {"value": float(M_GRID[b]), "grid_ll": [round(float(s), 6) for s in scores]}
    table = {name: float(ll(y, p).mean()) for name, p in pred.items()}
    # paired bootstrap over units for the two key differences
    d_cyc = ll(y, pred["unit_sat_to_unit_bt"]) - ll(y, pred["unit_bt"])
    d_het = ll(y, pred["unit_bt"]) - ll(y, pred["pooled_bt"])
    su_c = np.bincount(u, weights=d_cyc, minlength=U)
    su_h = np.bincount(u, weights=d_het, minlength=U)
    nu = np.bincount(u, minlength=U).astype(float)
    bc, bh = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, U, U)
        tot = nu[idx].sum()
        bc.append(su_c[idx].sum() / tot)
        bh.append(su_h[idx].sum() / tot)
    return {"heldout_ll_per_vote": table, "best_hyper": best,
            "cycle_gain_cv": float(d_cyc.mean()), "cycle_gain_cv_q": [float(np.quantile(bc, q)) for q in (0.025, 0.5, 0.975)],
            "cycle_gain_cv_prob_pos": float(np.mean(np.array(bc) > 0)),
            "heterogeneity_gain_cv": float(d_het.mean()), "heterogeneity_gain_cv_q": [float(np.quantile(bh, q)) for q in (0.025, 0.5, 0.975)],
            "rho_best": float(RHO_GRID[rbest])}


def simulate_wt(P, N, tie, rng, nb):
    """nb resamples of the design N (U,KP) under truth P (U,KP): ties w.p. tie, mean score P.
    Returns (wins, ties), each (nb,U,KP)."""
    t = np.minimum(tie, 2 * np.minimum(P, 1 - P))  # keep win/loss probabilities nonnegative
    pw = (P - t / 2) / np.maximum(1 - t, 1e-12)
    n = np.broadcast_to(N.astype(np.int64), (nb,) + N.shape)
    ties = rng.binomial(n, np.broadcast_to(t, n.shape))
    wins = rng.binomial(n - ties, np.broadcast_to(np.clip(pw, 0, 1), n.shape))
    return wins.astype(float), ties.astype(float)


def simulate_counts(P, N, tie, rng, nb):
    w, t = simulate_wt(P, N, tie, rng, nb)
    return w + 0.5 * t


def loo_counts(Wn, Tn, N, P0):
    """Exact leave-one-vote-out mean log-lik per vote of P~ = (S + m P0)/(N + m) for every m in M_GRID, from counts.
    Wn wins, Tn ties, N totals: (..., U, KP). Returns (..., len(M_GRID)). Same value as loo_m on the votes."""
    S = Wn + 0.5 * Tn
    L = N - Wn - Tn
    P0 = np.broadcast_to(P0, N.shape[-2:])
    tot = np.maximum(N.sum(axis=(-2, -1)), 1.0)
    out = []
    for m in M_GRID:
        if np.isinf(m):
            pw = pt = pl = np.broadcast_to(P0, N.shape)
        else:
            den = np.where(N > 0, N - 1 + m, 1.0)
            pw, pt, pl = (S - 1 + m * P0) / den, (S - 0.5 + m * P0) / den, (S + m * P0) / den
        pw, pt, pl = (np.clip(x, EPS, 1 - EPS) for x in (pw, pt, pl))
        c = Wn * np.log(pw) + Tn * 0.5 * (np.log(pt) + np.log1p(-pt)) + L * np.log1p(-pl)
        out.append(c.sum(axis=(-2, -1)) / tot)
    return np.stack(out, axis=-1)


def smooth_per_draw(W, N, P0, m):
    """W (b,U,KP), m (b,) -> smoothed (b,U,KP); m = inf means P0."""
    mb = m[:, None, None]
    fin = np.isfinite(mb)
    mf = np.where(fin, mb, 0.0)
    return np.where(fin, (W + mf * P0) / np.maximum(N + mf, 1e-12), np.broadcast_to(P0, W.shape))


def masked_curl_proj(mask):
    """Per-unit projector onto the cycle space of the observed-pair subgraph: (U,KP,KP). Unobserved pairs -> 0."""
    U = mask.shape[0]
    Q = np.zeros((U, KP, KP))
    for i in range(U):
        idx = np.nonzero(mask[i])[0]
        if len(idx) == 0:
            continue
        B = B_INC[idx]
        Qi = np.eye(len(idx)) - B @ np.linalg.pinv(B)
        Q[i][np.ix_(idx, idx)] = Qi
    return Q


def kappa_masked(P, Q, mask):
    """Hodge cyclic share of logit(P) on each unit's observed subgraph. P (...,U,KP)."""
    Y = np.where(mask, logit(P), 0.0)
    c = np.einsum("ukl,...ul->...uk", Q, Y)
    tot = np.sum(Y * Y, axis=-1)
    return np.where(tot > 1e-12, np.sum(c * c, axis=-1) / np.maximum(tot, 1e-300), 0.0)


def bt_project(P0):
    """Hodge gradient (BT) projection of a full 15-pair matrix on the logit scale: cycle-free version of P0."""
    Y = logit(P0)
    return sigmoid(Y @ (B_INC @ B_INC.T / NM).T)


def null_test_multi(W, Wn, Tn, N, versions, Ptruth, tie, rng, nb):
    """Parametric BT-null bootstrap per unit, every smoothing version evaluated on the SAME simulated data.
    versions: name -> P0 (KP,) for Beta shrinkage toward P0 with strength chosen by LOO likelihood (re-chosen on
    every null draw), or None for raw votes (Haldane +1/2 correction, kappa on the observed-pair subgraph).
    Returns {name: dict(obs..., null arrays)}."""
    mask = N > 0
    Qm = masked_curl_proj(mask)
    res = {}
    for name, P0 in versions.items():
        if P0 is None:
            Pt = (W + 0.5) / (N + 1.0)
            kap = kappa_masked(Pt, Qm, mask)
            m, loo = None, None
        else:
            loo = loo_counts(Wn, Tn, N, P0)
            m = float(M_GRID[int(np.argmax(loo))])
            Pt = smooth(W, N, P0, m)
            kap = kappa_of(Pt)
        T, ntri = triad_stat(Pt)
        res[name] = {"P": Pt, "kappa": kap, "T": T, "ntri": ntri, "m": m,
                     "loo": None if loo is None else [round(float(v), 6) for v in loo],
                     "KN": [], "TN": [], "NT": [], "mN": []}
    chunk = max(1, min(nb, int(4e6 // max(1, W.size))))
    done = 0
    while done < nb:
        b = min(chunk, nb - done)
        wn, tn = simulate_wt(Ptruth, N, tie, rng, b)
        Ws = wn + 0.5 * tn
        for name, P0 in versions.items():
            r = res[name]
            if P0 is None:
                Ps = (Ws + 0.5) / (N[None] + 1.0)
                r["KN"].append(kappa_masked(Ps, Qm, mask))
            else:
                mi = np.argmax(loo_counts(wn, tn, N[None], P0), axis=-1)
                mb = M_GRID[mi]
                r["mN"].append(mb)
                Ps = smooth_per_draw(Ws, N[None], P0, mb)
                r["KN"].append(kappa_of(Ps))
            t_, n_ = triad_stat(Ps)
            r["TN"].append(t_)
            r["NT"].append(n_)
        done += b
    for r in res.values():
        for key in ("KN", "TN", "NT"):
            r[key] = np.concatenate(r[key])
        r["mN"] = np.concatenate(r["mN"]) if r["mN"] else None
    return res


def pval(obs, null):
    return (1.0 + (null >= obs[None, :] - 1e-12).sum(axis=0)) / (null.shape[0] + 1.0)


def null_pvals_of_draws(null):
    """p-value of each null draw against the other draws of the same unit: (nb,U)."""
    nb = null.shape[0]
    srt = np.sort(null, axis=0)
    out = np.empty_like(null)
    for uu in range(null.shape[1]):
        ge = nb - np.searchsorted(srt[:, uu], null[:, uu] - 1e-12, side="left")
        out[:, uu] = ge / nb  # = (1 + #others >= x) / nb
    return out


def bh_count(p, q=0.1):
    p = np.sort(np.asarray(p))
    n = len(p)
    ok = np.nonzero(p <= q * np.arange(1, n + 1) / n)[0]
    return int(ok[-1] + 1) if len(ok) else 0


def analyze_level(u, k, y, U, unit_names, versions, P0_cv, tie, rng, nb, do_cv=True, alpha=0.05):
    """versions: name -> P0 or None (raw). Primary call (node n12): a unit is cyclic from human votes when its kappa
    exceeds the BT null under 'raw' (a) AND under 'arena_bt' (c); 'imported' = above null under 'arena' (b) only."""
    W, N = counts(u, k, y, U)
    Wn, _ = counts(u, k, (y == 1.0).astype(float), U)
    Tn, _ = counts(u, k, (y == 0.5).astype(float), U)
    s_pool = pooled_bt(W, N)
    cv = None
    if do_cv and U > 1:
        cv = cv_models(u, k, y, U, P0_cv, rng)
        rho = cv["rho_best"]
    else:
        rho = 1.0
    rho_null = rho if NULL_RHO is None else NULL_RHO
    S = bt_map(W, N, s_pool, rho_null) if U > 1 else s_pool[None]
    Ptruth = sigmoid(S @ B_INC.T)
    nt = null_test_multi(W, Wn, Tn, N, versions, Ptruth, tie, rng, nb)
    R = 4000
    pick = rng.integers(0, nb, size=(R, U))
    cols = np.arange(U)[None, :]
    vres, above_k, above_t, null_ak, null_at = {}, {}, {}, {}, {}
    for name, r in nt.items():
        KN, TN = r["KN"], r["TN"]
        pk, pt = pval(r["kappa"], KN), pval(r["T"], TN)
        pkn, ptn = null_pvals_of_draws(KN), null_pvals_of_draws(TN)
        above_k[name] = pk < alpha
        above_t[name] = (pt < alpha) & (r["T"] > 0)
        null_ak[name] = (pkn < alpha)[pick, cols]
        null_at[name] = ((ptn < alpha) & (TN > 0))[pick, cols]
        sum_k = KN[pick, cols].sum(axis=1)
        sh_k = null_ak[name].mean(axis=1)
        sh_t = null_at[name].mean(axis=1)
        r.update({"pk": pk, "pt": pt})
        vres[name] = {
            "m_smoothing": r["m"], "loo_ll_by_m": r["loo"],
            "m_null_median": None if r["mN"] is None else float(np.median(r["mN"])),
            "m_null_q": None if r["mN"] is None else [float(np.quantile(np.minimum(r["mN"], 1e9), q)) for q in (0.05, 0.95)],
            "m_null_share_inf": None if r["mN"] is None else float(np.mean(np.isinf(r["mN"]))),
            "share_kappa_above_null": float(above_k[name].mean()), "null_share_kappa_mean": float(sh_k.mean()),
            "null_share_kappa_q95": float(np.quantile(sh_k, 0.95)),
            "p_global_share_kappa": float((1 + (sh_k >= above_k[name].mean() - 1e-12).sum()) / (R + 1)),
            "share_triad_above_null": float(above_t[name].mean()), "null_share_triad_mean": float(sh_t.mean()),
            "p_global_share_triad": float((1 + (sh_t >= above_t[name].mean() - 1e-12).sum()) / (R + 1)),
            "p_global_sum_kappa": float((1 + (sum_k >= r["kappa"].sum() - 1e-12).sum()) / (R + 1)),
            "kappa_median": float(np.median(r["kappa"])), "kappa_mean": float(r["kappa"].mean()),
            "kappa_null_mean": float(KN.mean()), "kappa_excess_mean": float((r["kappa"] - KN.mean(0)).mean()),
            "share_units_with_cyclic_triad": float((r["ntri"] > 0).mean()),
            "null_share_units_with_cyclic_triad": float((r["NT"][pick, cols] > 0).mean()),
            "bh_discoveries_q0.1_kappa": bh_count(pk), "bh_discoveries_q0.1_triad": bh_count(pt),
            "storey_pi1_kappa": float(1 - min(1.0, np.mean(pk > 0.5) / 0.5)),
        }
    A, C, Bv = "raw", "arena_bt", "arena"
    prim = above_k[A] & above_k[C]
    prim_null = (null_ak[A] & null_ak[C]).mean(axis=1)
    imported = above_k[Bv] & ~above_k[C]
    imported_null = (null_ak[Bv] & ~null_ak[C]).mean(axis=1)
    prim_t = above_t[A] & above_t[C]
    prim_t_null = (null_at[A] & null_at[C]).mean(axis=1)
    share = float(prim.mean())
    res = {
        "n_units": int(U), "n_votes": int(len(y)), "votes_per_unit_median": float(np.median(N.sum(1))),
        "pairs_observed_per_unit_median": float(np.median((N > 0).sum(1))), "rho_bt": rho, "rho_null": rho_null, "tie_rate": tie,
        "share_cyclic_above_null": share,
        "null_share_mean": float(prim_null.mean()), "null_share_q95": float(np.quantile(prim_null, 0.95)),
        "excess_share": float(share - prim_null.mean()),
        "p_global_share": float((1 + (prim_null >= share - 1e-12).sum()) / (R + 1)),
        "share_imported_from_arena": float(imported.mean()), "null_share_imported_mean": float(imported_null.mean()),
        "n_imported_from_arena": int(imported.sum()), "n_cyclic_above_null": int(prim.sum()),
        "share_triad_above_null_a_and_c": float(prim_t.mean()), "null_share_triad_a_and_c": float(prim_t_null.mean()),
        "m_smoothing": nt[Bv]["m"], "m_smoothing_arena_bt": nt[C]["m"],
        "kappa_median": vres[C]["kappa_median"], "kappa_raw_median": vres[A]["kappa_median"],
        "versions": vres, "cv": cv,
        "units": [
            {"unit": unit_names[i], "votes": int(N[i].sum()), "pairs_observed": int((N[i] > 0).sum()),
             "cyclic_above_null": bool(prim[i]), "imported_from_arena": bool(imported[i]),
             **{f"kappa_{v}": round(float(nt[v]["kappa"][i]), 5) for v in nt},
             **{f"p_kappa_{v}": round(float(nt[v]["pk"][i]), 4) for v in nt},
             **{f"p_triad_{v}": round(float(nt[v]["pt"][i]), 4) for v in nt},
             "n_cyclic_triads_raw": int(nt[A]["ntri"][i]),
             "bt_scores": [round(float(v), 4) for v in S[i]],
             "P_arena_bt": [round(float(v), 4) for v in nt[C]["P"][i]]}
            for i in range(U)],
        "_P_truth": Ptruth, "_W": W, "_N": N, "_S": S,
    }
    return res


def strip(res):
    return {k: v for k, v in res.items() if not k.startswith("_")}


# ----------------------------------------------------------------------------- units

def unit_index(df, level):
    if level == "qturn":
        key = df["question_id"].astype(str) + "/t" + df["turn"].astype(str)
    elif level == "question":
        key = df["question_id"].astype(str)
    elif level == "category_turn":
        key = df["question_id"].map(category) + "/t" + df["turn"].astype(str)
    elif level == "category":
        key = df["question_id"].map(category)
    elif level == "turn":
        key = "t" + df["turn"].astype(str)
    elif level == "all":
        key = pd.Series(["all"] * len(df))
    else:
        raise ValueError(level)
    names = sorted(key.unique(), key=lambda s: (len(s), s))
    idx = {n: i for i, n in enumerate(names)}
    return key.map(idx).to_numpy(), names


def arena_prior(models, W_mt, N_mt, args):
    info = {"used": "pooled_mtbench"}
    Wp, Np = W_mt.sum(0), N_mt.sum(0)
    P_mt = (Wp + 0.5) / (Np + 1.0)
    if args.prior == "mtbench":
        return P_mt, info, None
    try:
        Wa, Na, ainfo = load_arena(models)
    except Exception as e:  # noqa: BLE001
        log(f"Arena download failed ({type(e).__name__}: {e}); prior falls back to pooled MT-Bench")
        info["arena_error"] = f"{type(e).__name__}: {e}"
        return P_mt, info, None
    have = np.array([ainfo["names"][m] is not None for m in models])
    s_a = bt_map(Wa[None], Na[None], np.zeros(NM), 1e-3)[0]
    P_bt = sigmoid(s_a @ B_INC.T)
    P_a = (Wa + 10.0 * P_bt) / (Na + 10.0)
    use = np.array([have[i] and have[j] for i, j in PAIRS])
    P0 = np.where(use, P_a, P_mt)
    info = {"used": "arena", "arena": ainfo, "pairs_from_arena": int(use.sum()), "arena_bt_scores": s_a.tolist(),
            "P_arena_raw": [float(w / n) if n > 0 else None for w, n in zip(Wa, Na)], "P0": P0.tolist()}
    return P0, info, (Wa, Na, P_bt, ainfo["tie_rate"])


def make_versions(P0, Wall, Nall):
    """(a) raw votes, (b) shrink toward Arena P-hat, (c) toward its BT (Hodge-gradient) projection, (d) toward pooled MT-Bench."""
    P_mt = (Wall[0] + 0.5) / (Nall[0] + 1.0)
    return {"raw": None, "arena": P0, "arena_bt": bt_project(P0), "pooled_mt": P_mt}


def agreement(df_h, df_g):
    """MT-Bench paper style agreement between a human vote and the GPT-4 vote on the same (q, turn, pair)."""
    def key(d):
        a = np.where(d["model_a"] < d["model_b"], d["model_a"], d["model_b"])
        b = np.where(d["model_a"] < d["model_b"], d["model_b"], d["model_a"])
        y = np.where(d["model_a"] < d["model_b"], d["ya"], 1 - d["ya"])
        return pd.DataFrame({"q": d["question_id"].values, "t": d["turn"].values, "a": a, "b": b, "y": y})
    h, g = key(df_h), key(df_g)
    g = g.groupby(["q", "t", "a", "b"], as_index=False)["y"].first().rename(columns={"y": "yg"})
    mm = h.merge(g, on=["q", "t", "a", "b"])
    s1 = float((mm["y"] == mm["yg"]).mean())
    nt = mm[(mm["y"] != 0.5) & (mm["yg"] != 0.5)]
    s2 = float((nt["y"] == nt["yg"]).mean())
    out = {"matched_votes": int(len(mm)), "agree_S1_with_ties": s1, "agree_S2_no_ties": s2, "matched_no_ties": int(len(nt))}
    for t in (1, 2):
        sub = mm[mm["t"] == t]
        snt = sub[(sub["y"] != 0.5) & (sub["yg"] != 0.5)]
        out[f"turn{t}_S1"] = float((sub["y"] == sub["yg"]).mean())
        out[f"turn{t}_S2"] = float((snt["y"] == snt["yg"]).mean())
    return out


# ----------------------------------------------------------------------------- main

def run_real(args):
    rng = np.random.default_rng(args.seed)
    df, dinfo = load_mtbench(args.split)
    models = sorted(set(df["model_a"]).union(df["model_b"]))
    log(f"loaded {args.split}: {dinfo}; models {models}")
    if len(models) != NM:
        raise RuntimeError(f"expected 6 models, found {models}")
    progress(0.1, n_votes=int(len(df)))
    k, y = votes_from_df(df, models)
    tie = float(np.mean(y == 0.5))
    u_all, _ = unit_index(df, "all")
    Wall, Nall = counts(u_all, k, y, 1)
    P0, pinfo, arena = arena_prior(models, Wall, Nall, args)
    log(f"prior: {pinfo['used']}")
    versions = make_versions(P0, Wall, Nall)
    pinfo["P0_arena_bt"] = versions["arena_bt"].tolist()
    pinfo["kappa_P0"] = float(kappa_of(P0))
    out = {"split": args.split, "models": models, "pairs": [[models[i], models[j]] for i, j in PAIRS],
           "data": dinfo, "prior": pinfo, "levels": {}}
    levels = args.levels.split(",")
    store = {}
    for li, lev in enumerate(levels):
        u, names = unit_index(df, lev)
        r = analyze_level(u, k, y, len(names), names, versions, P0, tie, rng, args.nb, do_cv=(lev != "all"))
        store[lev] = r
        out["levels"][lev] = strip(r)
        log(f"level {lev}: units {len(names)} share_above_null {r['share_cyclic_above_null']:.4f} "
            f"(null {r['null_share_mean']:.4f}) kappa_med {r['kappa_median']:.4f} m {r['m_smoothing']}")
        progress(0.1 + 0.8 * (li + 1) / len(levels), **{f"share_{lev}": r["share_cyclic_above_null"]})
    # pooled raw matrix (no smoothing) with its BT null on the pooled design
    s_pool = pooled_bt(Wall, Nall)
    Ppool = (Wall[0] + 0.5) / (Nall[0] + 1.0)
    KNp = kappa_of(smooth(simulate_counts(sigmoid(s_pool @ B_INC.T)[None], Nall, tie, rng, 4000)[:, 0], Nall[0], 0.5, 1.0))
    kpool = float(kappa_of(Ppool))
    Tpool, ntpool = triad_stat(Ppool)
    pooled = {"kappa": kpool, "kappa_null_mean": float(KNp.mean()), "kappa_null_q95": float(np.quantile(KNp, 0.95)),
              "kappa_excess": kpool - float(KNp.mean()), "p_kappa": float((1 + (KNp >= kpool).sum()) / (len(KNp) + 1)),
              "triad_stat": float(Tpool), "n_cyclic_triads": int(ntpool), "P_raw": Ppool.tolist(), "bt_scores": s_pool.tolist()}
    # mixture of the per-unit BT fits (prompt heterogeneity alone) pooled with the same vote weights
    if "qturn" in store:
        r = store["qturn"]
        Pmix = (r["_N"] * r["_P_truth"]).sum(0) / np.maximum(r["_N"].sum(0), 1)
        pooled["kappa_mixture_of_unit_bt"] = float(kappa_of(Pmix))
    out["pooled_raw"] = pooled
    if arena is not None:
        Wa, Na, P_bt, atie = arena
        Pa = (Wa + 0.5) / (Na + 1.0)
        KNa = kappa_of(smooth(simulate_counts(P_bt[None], Na[None], atie or tie, rng, 4000)[:, 0], Na, 0.5, 1.0))
        ka = float(kappa_of(Pa))
        out["arena_six"] = {"kappa": ka, "kappa_null_mean": float(KNa.mean()), "kappa_excess": ka - float(KNa.mean()),
                            "p_kappa": float((1 + (KNa >= ka).sum()) / (len(KNa) + 1)),
                            "n_cyclic_triads": int(triad_stat(Pa)[1])}
    if args.agreement:
        other = "gpt4_pair" if args.split == "human" else "human"
        try:
            df_o, _ = load_mtbench(other)
            out["agreement_human_gpt4"] = agreement(df if args.split == "human" else df_o, df_o if args.split == "human" else df)
            # cross-rater: per-qturn cyclic triad overlap
            if "qturn" in store:
                ko, yo = votes_from_df(df_o, models)
                uo_key = df_o["question_id"].astype(str) + "/t" + df_o["turn"].astype(str)
                names = out["levels"]["qturn"]["units"]
                nm = {d["unit"]: i for i, d in enumerate(names)}
                keep = uo_key.map(nm).notna().to_numpy()
                uo = uo_key[keep].map(nm).to_numpy().astype(int)
                Wo, No = counts(uo, ko[keep], yo[keep], len(names))
                Po = smooth(Wo, No, P0, store["qturn"]["m_smoothing"])
                Ph = smooth(store["qturn"]["_W"], store["qturn"]["_N"], P0, store["qturn"]["m_smoothing"])
                xh = Ph[:, TRI_K] - 0.5
                xo = Po[:, TRI_K] - 0.5
                def cyc(x):
                    return np.sign(x[..., 0]) * ((np.sign(x[..., 0]) == np.sign(x[..., 1])) & (np.sign(x[..., 2]) == -np.sign(x[..., 0])))
                ch, co = cyc(xh), cyc(xo)
                both = (ch != 0) & (ch == co)
                out["cross_rater_qturn"] = {
                    "corr_P_smoothed": float(np.corrcoef(Ph.ravel(), Po.ravel())[0, 1]),
                    "corr_raw_where_both_observed": float(np.corrcoef((store["qturn"]["_W"] / np.maximum(store["qturn"]["_N"], 1))[(store["qturn"]["_N"] > 0) & (No > 0)],
                                                                        (Wo / np.maximum(No, 1))[(store["qturn"]["_N"] > 0) & (No > 0)])[0, 1]),
                    "cyclic_triads_this": int((ch != 0).sum()), "cyclic_triads_other": int((co != 0).sum()),
                    "same_cyclic_triad_both": int(both.sum()),
                    "expected_same_if_independent": float((ch != 0).mean() * (co != 0).mean() / 2 * ch.size)}
        except Exception as e:  # noqa: BLE001
            log(f"agreement step skipped: {type(e).__name__}: {e}")
            out["agreement_error"] = f"{type(e).__name__}: {e}"
    return out


def run_synthetic(args):
    """Real design (units, pairs, counts) from the split; truth = per-unit BT fit (+ planted 3-cycles)."""
    rng = np.random.default_rng(args.seed)
    df, dinfo = load_mtbench(args.split)
    models = sorted(set(df["model_a"]).union(df["model_b"]))
    k, y = votes_from_df(df, models)
    tie = float(np.mean(y == 0.5))
    u_all, _ = unit_index(df, "all")
    Wall, Nall = counts(u_all, k, y, 1)
    P0, pinfo, _ = arena_prior(models, Wall, Nall, args)
    versions = make_versions(P0, Wall, Nall)
    u, names = unit_index(df, "qturn")
    U = len(names)
    W, N = counts(u, k, y, U)
    s_pool = pooled_bt(W, N)
    cv = cv_models(u, k, y, U, P0, rng, n_boot=10)
    rho_truth = cv["rho_best"] if args.truth_rho == "cv" else float(args.truth_rho)
    S = bt_map(W, N, s_pool, rho_truth)
    base_logit = S @ B_INC.T
    progress(0.1)
    cs = [0.0] if args.synthetic == "bt" else [float(c) for c in args.planted_c.split(",")]
    out = {"split": args.split, "synthetic": args.synthetic, "prior": pinfo["used"], "rho_truth": rho_truth, "rho_cv": cv["rho_best"],
           "truth_bt_score_sd_across_units": float(S.std(axis=0).mean()), "by_c": {}}
    step = 0
    for c in cs:
        reps = []
        for rep in range(args.reps):
            Y = base_logit.copy()
            if c > 0:
                tri = rng.integers(0, len(TRIADS), U)
                sgn = rng.choice([-1.0, 1.0], U)
                for i in range(U):
                    kab, kbc, kac = TRI_K[tri[i]]
                    Y[i, kab] += sgn[i] * c
                    Y[i, kbc] += sgn[i] * c
                    Y[i, kac] -= sgn[i] * c
            Ptrue = sigmoid(Y)
            # resample every real vote's outcome under the truth
            Pv = Ptrue[u, k]
            t = np.minimum(tie, 2 * np.minimum(Pv, 1 - Pv))
            r = rng.random(len(k))
            ys = np.where(r < t, 0.5, np.where(r < t + (Pv - t / 2), 1.0, 0.0))
            res = analyze_level(u, k, ys, U, names, versions, P0, tie, rng, args.nb, do_cv=True)
            tri_true = (triad_stat(Ptrue)[1] > 0).mean()
            reps.append({"share_cyclic_above_null": res["share_cyclic_above_null"], "null_share_mean": res["null_share_mean"],
                         "excess_share": res["excess_share"], "share_imported_from_arena": res["share_imported_from_arena"],
                         "share_kappa_above_null": res["versions"]["arena"]["share_kappa_above_null"],
                         "share_kappa_raw_above_null": res["versions"]["raw"]["share_kappa_above_null"],
                         "share_triad_a_and_c": res["share_triad_above_null_a_and_c"],
                         "p_global_share": res["p_global_share"],
                         "p_global_sum_kappa": res["versions"]["arena_bt"]["p_global_sum_kappa"], "kappa_median": res["kappa_median"],
                         "m_smoothing": res["m_smoothing"], "cycle_gain_cv": res["cv"]["cycle_gain_cv"],
                         "cycle_gain_cv_prob_pos": res["cv"]["cycle_gain_cv_prob_pos"],
                         "share_units_with_true_cyclic_triad": float(tri_true)})
            step += 1
            log(f"c={c} rep {rep}: share {res['share_cyclic_above_null']:.4f} kappa-share {res['versions']['arena']['share_kappa_above_null']:.4f} "
                f"p_glob {res['p_global_share']:.3f} cycle_gain {res['cv']['cycle_gain_cv']:.5f}")
            progress(0.1 + 0.85 * step / (len(cs) * args.reps), share=res["share_cyclic_above_null"], c=c)
        agg = {key: float(np.mean([r_[key] for r_ in reps])) for key in reps[0]}
        agg["share_cyclic_above_null_sd"] = float(np.std([r_["share_cyclic_above_null"] for r_ in reps]))
        agg["frac_reps_global_share_p_lt_0.05"] = float(np.mean([r_["p_global_share"] < 0.05 for r_ in reps]))
        agg["frac_reps_global_kappa_p_lt_0.05"] = float(np.mean([r_["p_global_sum_kappa"] < 0.05 for r_ in reps]))
        agg["frac_reps_cycle_gain_pos"] = float(np.mean([r_["cycle_gain_cv"] > 0 for r_ in reps]))
        out["by_c"][str(c)] = {"mean": agg, "reps": reps}
    return out


def finite(x):
    """JSON-safe copy: numpy scalars to Python, inf/nan to None (an infinite shrinkage strength means 'prior only')."""
    if isinstance(x, dict):
        return {str(k_): finite(v) for k_, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [finite(v) for v in x]
    if isinstance(x, np.ndarray):
        return finite(x.tolist())
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="human", choices=["human", "gpt4_pair"])
    ap.add_argument("--prior", default="arena", choices=["arena", "mtbench"])
    ap.add_argument("--levels", default="qturn,question,category_turn,category,turn,all")
    ap.add_argument("--nb", type=int, default=2000, help="null bootstrap draws per unit")
    ap.add_argument("--synthetic", default="", choices=["", "bt", "planted"])
    ap.add_argument("--planted-c", default="0.5,1,2,4")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--agreement", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--truth-rho", default="cv", help="synthetic modes: prior precision of the per-unit BT fit used as truth")
    ap.add_argument("--null-rho", default="cv", help="prior precision of the per-unit BT fit that generates the null: "
                    "'cv' (10-fold CV choice) or a number (small = close to each unit's own unpenalized BT fit)")
    ap.add_argument("--chips", type=float, default=1.0, help="chips the arm holds (for the cost field)")
    args = ap.parse_args()
    global NULL_RHO
    NULL_RHO = None if args.null_rho == "cv" else float(args.null_rho)
    progress(0.0)
    if args.synthetic:
        out = run_synthetic(args)
        first = out["by_c"][next(iter(out["by_c"]))]["mean"]
        metrics = {"share_questions_cyclic_above_null": first["share_cyclic_above_null"],
                   "share_questions_cyclic_above_null_sd": first["share_cyclic_above_null_sd"],
                   "null_share_mean": first["null_share_mean"], "excess_share": first["excess_share"],
                   "share_imported_from_arena": first["share_imported_from_arena"],
                   "share_kappa_above_null": first["share_kappa_above_null"],
                   "share_triad_a_and_c": first["share_triad_a_and_c"],
                   "frac_reps_global_share_p_lt_0.05": first["frac_reps_global_share_p_lt_0.05"],
                   "frac_reps_cycle_gain_pos": first["frac_reps_cycle_gain_pos"]}
        for c, v in out["by_c"].items():
            metrics[f"power_share_c{c}"] = v["mean"]["share_cyclic_above_null"]
            metrics[f"power_kappa_share_c{c}"] = v["mean"]["share_kappa_above_null"]
            metrics[f"power_global_c{c}"] = v["mean"]["frac_reps_global_share_p_lt_0.05"]
            metrics[f"true_cyclic_share_c{c}"] = v["mean"]["share_units_with_true_cyclic_triad"]
        metrics["rho_truth"] = out["rho_truth"]
        metrics["rho_cv"] = out["rho_cv"]
        state = {"cyclic_share_kappa": first["kappa_median"]}
    else:
        out = run_real(args)
        q = out["levels"].get("qturn") or next(iter(out["levels"].values()))
        metrics = {"share_questions_cyclic_above_null": q["share_cyclic_above_null"],
                   "null_share_mean": q["null_share_mean"], "null_share_q95": q["null_share_q95"],
                   "excess_share": q["excess_share"], "p_global_share": q["p_global_share"],
                   "n_cyclic_above_null": q["n_cyclic_above_null"],
                   "share_imported_from_arena": q["share_imported_from_arena"], "n_imported_from_arena": q["n_imported_from_arena"],
                   "null_share_imported_mean": q["null_share_imported_mean"],
                   "share_triad_a_and_c": q["share_triad_above_null_a_and_c"], "null_share_triad_a_and_c": q["null_share_triad_a_and_c"],
                   "kappa_unit_median": q["kappa_median"], "kappa_raw_unit_median": q["kappa_raw_median"],
                   "m_smoothing": q["m_smoothing"], "m_smoothing_arena_bt": q["m_smoothing_arena_bt"],
                   "n_votes": out["data"]["rows"], "n_units": q["n_units"], "rho_bt_cv": q["rho_bt"], "rho_null": q["rho_null"]}
        for vn, vr in q["versions"].items():
            metrics[f"share_kappa_above_null_{vn}"] = vr["share_kappa_above_null"]
            metrics[f"null_share_kappa_{vn}"] = vr["null_share_kappa_mean"]
            metrics[f"p_global_sum_kappa_{vn}"] = vr["p_global_sum_kappa"]
            metrics[f"kappa_excess_mean_{vn}"] = vr["kappa_excess_mean"]
            metrics[f"share_triad_above_null_{vn}"] = vr["share_triad_above_null"]
        if q.get("cv"):
            metrics.update({"cycle_gain_cv": q["cv"]["cycle_gain_cv"], "cycle_gain_cv_lo": q["cv"]["cycle_gain_cv_q"][0],
                            "cycle_gain_cv_hi": q["cv"]["cycle_gain_cv_q"][2],
                            "cycle_gain_cv_prob_pos": q["cv"]["cycle_gain_cv_prob_pos"],
                            "heterogeneity_gain_cv": q["cv"]["heterogeneity_gain_cv"]})
        for lev, r in out["levels"].items():
            if lev != "qturn":
                metrics[f"share_above_null_{lev}"] = r["share_cyclic_above_null"]
                metrics[f"null_share_{lev}"] = r["null_share_mean"]
        pr = out["pooled_raw"]
        metrics["prior_is_arena"] = float(out["prior"]["used"] == "arena")
        metrics.update({"kappa_pooled": pr["kappa"], "kappa_excess_pooled": pr["kappa_excess"], "p_kappa_pooled": pr["p_kappa"]})
        if "kappa_mixture_of_unit_bt" in pr:
            metrics["kappa_mixture_of_unit_bt"] = pr["kappa_mixture_of_unit_bt"]
        if "arena_six" in out:
            metrics.update({"kappa_arena_six": out["arena_six"]["kappa"], "kappa_excess_arena_six": out["arena_six"]["kappa_excess"],
                            "p_kappa_arena_six": out["arena_six"]["p_kappa"]})
        if "agreement_human_gpt4" in out:
            a = out["agreement_human_gpt4"]
            metrics.update({"agree_human_gpt4_S1": a["agree_S1_with_ties"], "agree_human_gpt4_S2": a["agree_S2_no_ties"],
                            "agree_turn1_S1": a["turn1_S1"], "agree_turn1_S2": a["turn1_S2"],
                            "agree_turn2_S2": a["turn2_S2"]})
        if "cross_rater_qturn" in out:
            metrics["cross_rater_same_cyclic_triads"] = out["cross_rater_qturn"]["same_cyclic_triad_both"]
            metrics["cross_rater_expected_if_independent"] = out["cross_rater_qturn"]["expected_same_if_independent"]
        # per-category share among qturn units
        if "qturn" in out["levels"]:  # per-category shares need question-turn units
            cat_share = {}
            for d in q["units"]:
                c = category(d["unit"].split("/")[0])
                cat_share.setdefault(c, []).append((d["cyclic_above_null"], d["imported_from_arena"], d["p_kappa_raw"] < 0.05,
                                                    d["p_kappa_arena_bt"] < 0.05, d["p_kappa_arena"] < 0.05))
            out["qturn_share_by_category"] = {
                c: dict(zip(["cyclic_a_and_c", "imported_b_only", "above_raw", "above_arena_bt", "above_arena"],
                            np.mean(np.array(v, float), axis=0).tolist())) for c, v in cat_share.items()}
            for c, v in out["qturn_share_by_category"].items():
                metrics[f"share_cyclic_{c}"] = v["cyclic_a_and_c"]
        state = {"cyclic_share_kappa": pr["kappa"], "cyclic_share_kappa_unit_median": q["kappa_median"],
                 "cyclic_share_kappa_raw_unit_median": q["kappa_raw_median"], "kappa_arena_prior": out["prior"].get("kappa_P0")}
    elapsed_h = (time.time() - T0) / 3600
    chips = float(args.chips)
    result = {"metrics": metrics, "state": state, "cost": round(elapsed_h * chips, 4), "tracking_url": "",
              "config": vars(args), "elapsed_h": elapsed_h, "tables": out}
    result = finite(result)
    with open(os.path.join(RUN_DIR, "result.json"), "w") as f:
        json.dump(result, f, indent=1, default=float, allow_nan=False)
    progress(1.0, **{k_: v for k_, v in finite(metrics).items() if isinstance(v, (int, float))})
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
