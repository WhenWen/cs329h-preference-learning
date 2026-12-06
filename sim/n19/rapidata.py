"""n19 / R8: cycles in dense per-prompt human votes (Rapidata text-to-image preferences).

Data (ungated, CDLA-permissive): Rapidata/human-{style,coherence,alignment}-preferences-images; only the
non-image parquet columns are read. Items per prompt: the 6 generating models, votes summed over that prompt's
image pairs. Numerical work runs on compute hosts only.

Modes
  stats   per-prompt flags (q0039 winner status x cycle presence), kappa on logit P, cyclic triads, Borda vs the
          maximal-lottery support, each against a parametric BT-null simulated from the prompt's own ridge-shrunk BT
          fit with the real per-pair counts, bias-corrected by a parametric double bootstrap (as in n18). Held-out
          halves: votes of every image pair split at random into two halves; selection on one, confirmation on the
          other, compared with the null's confirmation rate.
  dyn     the n16b dynamics pipeline (fixed points, Jacobian labels, trajectories, damped maps, averaging) on the
          prompts whose dynamics matrix has no weak Condorcet winner in the full data and in both halves (set a), plus
          a seeded sample of up to 4 winner-plus-cycle prompts confirmed in both halves (set c).
  control the same stats engine on synthetic votes with the real per-pair counts: exact BT (excess must be ~0) and
          10% planted Condorcet-paradox prompts (excess must recover the planted share).
Views: style | coherence | alignment | criteria (criteria as voters: hard 3-criterion majority = n17-style, the
equal-weight soft mixture, and votes pooled over criteria; their null is ONE common BT fitted to the pooled votes).
"""
import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.special import expit

CRITS = ["style", "coherence", "alignment"]
LAMS = [1e-4, 1e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]
FLAG_KEYS = ["no_weak_cw", "no_strict_cw", "has_cycle", "top_cycle"]
EYE6 = None


# ----------------------------------------------------------------------------- io
def clean(v):
    if isinstance(v, dict): return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [clean(x) for x in v]
    if isinstance(v, np.ndarray): return clean(v.tolist())
    if isinstance(v, np.bool_): return bool(v)
    if isinstance(v, np.integer): return int(v)
    if isinstance(v, (np.floating, float)): return float(v) if np.isfinite(v) else None
    return v


def write(path, obj):
    Path(path).write_text(json.dumps(clean(obj), indent=1, allow_nan=False))


def progress(out, fraction, **metrics):
    with (Path(out) / "progress.jsonl").open("a") as f:
        f.write(json.dumps(clean(dict(fraction=fraction, metrics=metrics))) + "\n")


def log(out, *a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    with (Path(out) / "log.txt").open("a") as f:
        f.write(s + "\n")


# ----------------------------------------------------------------------------- data
def _read_file(f):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    cols = ["prompt", "votes_image1", "votes_image2", "model1", "model2", "image1_path", "image2_path"]
    last = None
    for attempt in range(5):
        try:
            with fs.open(f, "rb", block_size=4 * 2 ** 20) as fh:
                return pq.ParquetFile(fh).read(columns=cols).to_pylist()
        except Exception as e:  # transient HF errors; a persistent one aborts the arm
            last = e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"read failed after retries: {f}: {last!r}")


def load(crit, out, max_files=None):
    from huggingface_hub import HfFileSystem
    files = sorted(HfFileSystem().glob(f"datasets/Rapidata/human-{crit}-preferences-images/data/*.parquet"))
    if max_files: files = files[:max_files]
    if not files: raise RuntimeError(f"no parquet files for {crit}")
    rows = []
    with ThreadPoolExecutor(8) as ex:
        for r in ex.map(_read_file, files): rows.extend(r)
    log(out, crit, "files", len(files), "rows", len(rows))
    return rows


def tables(rows):
    """Per prompt: list of image-pair records (model a, model b, v1, v2) and the global model list."""
    models = sorted({r["model1"] for r in rows} | {r["model2"] for r in rows})
    mi = {m: k for k, m in enumerate(models)}
    byp = defaultdict(list)
    for r in rows:
        a, b = mi[r["model1"]], mi[r["model2"]]
        if a == b: continue
        byp[r["prompt"]].append((a, b, int(r["votes_image1"] or 0), int(r["votes_image2"] or 0)))
    return models, dict(byp)


def split_halves(recs, rng):
    """Every image pair's votes split at random (hypergeometric) into two halves."""
    A, B = [], []
    for a, b, v1, v2 in recs:
        n = v1 + v2
        if n == 0: continue
        h = n // 2 + (rng.random() < 0.5 if n % 2 else 0)
        x = rng.hypergeometric(v1, v2, h) if h > 0 else 0
        A.append((a, b, x, h - x)); B.append((a, b, v1 - x, v2 - h + x))
    return A, B


def count_matrix(recs, n):
    W = np.zeros((n, n))
    for a, b, v1, v2 in recs:
        W[a, b] += v1; W[b, a] += v2
    return W


def build_view(view, out, max_files=None):
    """Returns models, prompts (sorted), and per prompt a dict with full/A/B count stacks of shape (C,n,n)."""
    crits = CRITS if view == "criteria" else [view]
    data = {c: tables(load(c, out, max_files)) for c in crits}
    models = data[crits[0]][0]
    if any(data[c][0] != models for c in crits): raise RuntimeError("model lists differ across criteria")
    prompts = sorted(set.intersection(*[set(data[c][1]) for c in crits]))
    union = sorted(set.union(*[set(data[c][1]) for c in crits]))
    n = len(models)
    rng = np.random.default_rng(19)
    per = {}
    for p in prompts:
        full, A, B = [], [], []
        for c in crits:
            recs = data[c][1][p]
            ha, hb = split_halves(recs, rng)
            full.append(count_matrix(recs, n)); A.append(count_matrix(ha, n)); B.append(count_matrix(hb, n))
        per[p] = dict(full=np.stack(full), A=np.stack(A), B=np.stack(B))
    log(out, view, "models", models, "prompts", len(prompts), "union", len(union))
    return models, prompts, per, len(union)


# ----------------------------------------------------------------------------- statistics (batched)
def bt_fit_batch(W, lam, iters=80):
    """Ridge BT MLE for a batch of count matrices W (B,n,n); W[i,j] = wins of i over j. Returns centred s (B,n)."""
    Bn, n, _ = W.shape
    N = W + np.swapaxes(W, 1, 2)
    s = np.zeros((Bn, n)); I = np.eye(n); J = np.ones((n, n)) / n
    for _ in range(iters):
        S = expit(s[:, :, None] - s[:, None, :])
        g = (W - N * S).sum(2) - lam * s
        Hm = N * S * (1 - S)
        H = -Hm + I * (Hm.sum(2)[:, :, None]) + lam * I + J
        step = np.linalg.solve(H, g[..., None])[..., 0]
        step = np.clip(step, -5, 5)
        s = s + step; s -= s.mean(1, keepdims=True)
        if np.abs(step).max() < 1e-10: break
    return s


def loglik(W, s):
    """Total BT log-likelihood of a batch W (B,n,n) under strengths s (B,n)."""
    S = expit(s[:, :, None] - s[:, None, :])
    return float((W * np.log(np.clip(S, 1e-300, 1))).sum())


def simulate(s, N, R, rng):
    """Votes from BT strengths s (n,) keeping the per-pair totals of the win-count stack N (C,n,n) -> (R,C,n,n).
    N holds wins (N[c,i,j] = votes for i over j); the pair total is N[c,i,j] + N[c,j,i]. (Bug fixed after control
    r7177: the totals were read as N[c,i,j] alone, about half the real votes, so the null was far too noisy.)"""
    C, n, _ = N.shape
    iu = np.triu_indices(n, 1)
    p = expit(s[iu[0]] - s[iu[1]])
    out = np.zeros((R, C, n, n))
    for c in range(C):
        tot = (N[c] + N[c].T)[iu].astype(np.int64)
        w = rng.binomial(tot[None, :], p[None, :], size=(R, len(p)))
        out[:, c, iu[0], iu[1]] = w; out[:, c, iu[1], iu[0]] = tot[None, :] - w
    return out


def simulate_multi(S, N, R, rng):
    """Votes from a batch of strengths S (K,n), R draws each, keeping the pair totals of win counts N -> (K*R,C,n,n)."""
    K = S.shape[0]; C, n, _ = N.shape
    iu = np.triu_indices(n, 1)
    p = expit(S[:, iu[0]] - S[:, iu[1]])  # (K,E)
    out = np.zeros((K, R, C, n, n))
    for c in range(C):
        tot = (N[c] + N[c].T)[iu].astype(np.int64)
        w = rng.binomial(tot[None, None, :], p[:, None, :], size=(K, R, len(tot)))
        out[:, :, c, iu[0], iu[1]] = w; out[:, :, c, iu[1], iu[0]] = tot[None, None, :] - w
    return out.reshape(K * R, C, n, n)


def margins(Ws, kind):
    """Ws (R,C,n,n) counts -> margin M (R,n,n), P for Borda/ML (R,n,n), smoothed P for kappa (R,n,n)."""
    Wt = np.swapaxes(Ws, 2, 3)
    N = Ws + Wt
    Psm_c = (Ws + 0.5) / (N + 1.0)
    if kind in ("single", "pooled"):
        W = Ws.sum(1); Nt = N.sum(1)
        M = W - np.swapaxes(W, 1, 2)
        P = np.where(Nt > 0, W / np.maximum(Nt, 1), 0.5)
        Psm = (W + 0.5) / (Nt + 1.0)
    elif kind == "majority":
        M = np.sign(Ws - Wt).sum(1)
        P = (M / Ws.shape[1] + 1) / 2
        Psm = Psm_c.mean(1)
    elif kind == "mixture":
        Psm = Psm_c.mean(1)
        M = np.where(np.abs(Psm - 0.5) < 1e-12, 0.0, Psm - 0.5)
        P = Psm
    else:
        raise ValueError(kind)
    n = M.shape[1]
    idx = np.arange(n)
    P = P.copy(); P[:, idx, idx] = 0.5
    Psm = Psm.copy(); Psm[:, idx, idx] = 0.5
    return M, P, Psm


def flags(M):
    """q0039 flags for a batch of antisymmetric margins M (R,n,n)."""
    R, n, _ = M.shape
    eye = np.eye(n, dtype=bool)
    win = M > 0
    out = {}
    out["no_strict_cw"] = ~((win | eye).all(2).any(1))
    out["no_weak_cw"] = ~((M >= 0).all(2).any(1))
    reach = (win | eye).astype(np.float64)
    for _ in range(3):
        reach = (np.einsum("rij,rjk->rik", reach, reach) > 0).astype(np.float64)
    Rb = reach > 0
    mutual = Rb & np.swapaxes(Rb, 1, 2)
    scc = mutual.sum(2)
    out["has_cycle"] = (scc > 1).any(1)
    # node i is in a top component iff every node reaching i is reached by i
    top = ~((np.swapaxes(Rb, 1, 2) & ~Rb).any(2))
    out["top_cycle"] = (top & (scc > 1)).any(1)
    wf = win.astype(np.float64)
    out["cyc_triads"] = np.einsum("rij,rjk,rki->r", wf, wf, wf) / 3.0
    return out


def kappa_batch(Psm):
    """Campaign kappa (sim/t5/core.hodge_kappa): cyclic share of logit P on the complete graph."""
    Y = np.log(Psm) - np.log1p(-Psm)
    s = Y.mean(2)
    G = s[:, :, None] - s[:, None, :]
    den = (Y ** 2).sum((1, 2))
    return np.where(den > 0, ((Y - G) ** 2).sum((1, 2)) / np.maximum(den, 1e-300), 0.0)


def borda_ml(P, M):
    """Borda winner outside the maximal-lottery support (union over the Nash set), and l1(Borda policy, one ML)."""
    n = P.shape[0]
    sc = P.mean(1); bw = np.flatnonzero(sc >= sc.max() - 1e-12)
    borda = np.zeros(n); borda[bw] = 1 / len(bw)
    win = M > 0
    strict = np.flatnonzero((win | np.eye(n, dtype=bool)).all(1))
    if len(strict):
        ml = np.eye(n)[strict[0]]; support = [int(strict[0])]
    else:
        A = P - 0.5
        kw = dict(A_ub=A, b_ub=np.zeros(n), A_eq=np.ones((1, n)), b_eq=[1.0], bounds=(0.0, None), method="highs")
        lp = linprog(np.zeros(n), **kw)
        if not lp.success: return None, None, None
        ml = lp.x; support = []
        for i in range(n):
            c = np.zeros(n); c[i] = -1
            r = linprog(c, **kw)
            if r.success and r.x[i] > 1e-7: support.append(i)
    outside = any(int(i) not in support for i in bw)
    return bool(outside), float(np.abs(borda - ml).sum()), len(support)


def stat_batch(Ws, kind):
    M, P, Psm = margins(Ws, kind)
    f = flags(M)
    f["kappa"] = kappa_batch(Psm)
    return f, M, P, Psm


# ----------------------------------------------------------------------------- per prompt
def choose_lambda(per, prompts):
    """Ridge precision by 2-fold cross-validation on the vote halves (fit on one half, held-out log-lik on the other),
    pooled over criteria (the null's common BT), summed over prompts."""
    A = np.stack([per[p]["A"].sum(0) for p in prompts]); B = np.stack([per[p]["B"].sum(0) for p in prompts])
    best = None; table = {}
    for lam in LAMS:
        ll = loglik(B, bt_fit_batch(A, lam)) + loglik(A, bt_fit_batch(B, lam))
        table[lam] = ll
        if best is None or ll > table[best]: best = lam
    return best, table


def analyse_prompt(job):
    p, idx, rec, kinds, lam, cfg, seed = job
    rng = np.random.default_rng(seed)
    full, A, B = rec["full"], rec["A"], rec["B"]
    s0 = bt_fit_batch(full.sum(0)[None], lam)[0]
    out = dict(prompt=p, prompt_index=idx, votes=float(full.sum()), min_pair_votes=float((full + np.swapaxes(full, 1, 2)).sum(0)[np.triu_indices(full.shape[1], 1)].min()),
               bt_spread=float(s0.max() - s0.min()))
    R, Bo, R2 = cfg["null"], cfg["outer"], cfg["inner"]
    sims0 = simulate(s0, full, R, rng)
    outer = simulate(s0, full, Bo, rng)
    s_b = bt_fit_batch(outer.sum(1), lam)
    simsA = simulate(s0, A, R, rng); simsB = simulate(s0, B, R, rng)
    # inner null draws for every refit, vectorized in chunks; equal R2 per refit, so the pooled mean is the
    # mean over refits of each refit's null probability
    inner_sums = defaultdict(float); n_inner = 0
    chunk = max(1, 20000 // R2)
    for b0 in range(0, Bo, chunk):
        ib = simulate_multi(s_b[b0:b0 + chunk], full, R2, rng)
        for kind in kinds:
            f, *_ = stat_batch(ib, kind)
            for k, v in f.items(): inner_sums[(kind, k)] += float(v.sum())
        n_inner += len(ib)
    inner_means = {key: v / n_inner for key, v in inner_sums.items()}
    for kind in kinds:
        fo, M, P, Psm = stat_batch(full[None], kind)
        f0, M0, P0, _ = stat_batch(sims0, kind)
        fb, *_ = stat_batch(outer, kind)
        fa_obs, *_ = stat_batch(A[None], kind); fb_obs, *_ = stat_batch(B[None], kind)
        fa0, *_ = stat_batch(simsA, kind); fbb0, *_ = stat_batch(simsB, kind)
        for k in fo:
            x = float(fo[k][0]); p0 = float(f0[k].mean())
            bias = float(fb[k].mean() - inner_means[(kind, k)])
            out[f"{kind}:{k}"] = x; out[f"{kind}:{k}:null_raw"] = p0; out[f"{kind}:{k}:bias"] = bias
            out[f"{kind}:{k}:null"] = p0 + bias
            if k in FLAG_KEYS:
                out[f"{kind}:{k}:A"] = float(fa_obs[k][0]); out[f"{kind}:{k}:B"] = float(fb_obs[k][0])
                out[f"{kind}:{k}:A_null"] = float(fa0[k].mean()); out[f"{kind}:{k}:B_null"] = float(fbb0[k].mean())
        # Borda vs maximal lottery: observed and a plain (not bias-corrected) null on the first cfg['borda'] draws.
        o, l1, supp = borda_ml(P[0], M[0])
        out[f"{kind}:borda_outside_ml"] = o; out[f"{kind}:l1_borda_ml"] = l1; out[f"{kind}:ml_support"] = supp
        nb = [borda_ml(P0[r], M0[r])[0] for r in range(min(cfg["borda"], R))]
        nb = [v for v in nb if v is not None]
        out[f"{kind}:borda_outside_ml:null_raw"] = float(np.mean(nb)) if nb else None
        if kind in ("single", "pooled", "mixture"):
            out[f"{kind}:P"] = Psm[0].round(6).tolist()
    if "majority" in kinds:
        # Infinite-vote limit of transitive but different criteria: majority of the per-criterion fitted BT orders.
        sc = bt_fit_batch(full, lam)
        Mlim = np.sign(sc[:, :, None] - sc[:, None, :]).sum(0)[None]
        fl = flags(Mlim)
        for k in FLAG_KEYS: out[f"majority:{k}:bt_limit"] = float(fl[k][0])
        out["criteria_rank_corr_mean"] = float(np.mean([np.corrcoef(sc[a], sc[b])[0, 1] for a in range(len(sc)) for b in range(a + 1, len(sc))]))
    return out


def summarize_kind(rows, kind, rng, nboot=10000):
    """Prompt-level shares; excess = observed - (raw null + bootstrap bias); intervals two ways."""
    m = {}
    n = len(rows)
    for k in FLAG_KEYS + ["cyc_triads", "kappa"]:
        x = np.array([r[f"{kind}:{k}"] for r in rows], float)
        q = np.array([r[f"{kind}:{k}:null"] for r in rows], float)
        q0 = np.array([r[f"{kind}:{k}:null_raw"] for r in rows], float)
        e = x - q
        bs = rng.choice(e, (nboot, n)).mean(1)
        name = {"no_weak_cw": "no_condorcet", "no_strict_cw": "no_strict_condorcet", "has_cycle": "has_cycle",
                "top_cycle": "top_cycle", "cyc_triads": "cyc_triads_per_prompt", "kappa": "kappa_logit"}[k]
        m[f"share_{name}" if k in FLAG_KEYS else f"{name}_mean"] = float(x.mean())
        base = f"share_{name}" if k in FLAG_KEYS else f"{name}"
        m[f"{base}_null_raw"] = float(q0.mean())
        m[f"{base}_null"] = float(q.mean())
        m[f"{base}_above_null"] = float(e.mean())
        m[f"{base}_above_null_ci_low"] = float(np.quantile(bs, 0.025))
        m[f"{base}_above_null_ci_high"] = float(np.quantile(bs, 0.975))
        if k in FLAG_KEYS:
            qq = np.clip(q, 0, 1)
            sd = float(np.sqrt((qq * (1 - qq)).sum()) / n)
            m[f"{base}_null_sd"] = sd
            sims = (rng.random((20000, n)) < qq[None]).mean(1)
            m[f"{base}_null_p"] = float((np.sum(sims >= x.mean()) + 1) / (len(sims) + 1))
            m[f"{base}_count"] = int(x.sum())
            # held-out halves
            a = np.array([r[f"{kind}:{k}:A"] for r in rows]); b = np.array([r[f"{kind}:{k}:B"] for r in rows])
            pa = np.array([r[f"{kind}:{k}:A_null"] for r in rows]); pb = np.array([r[f"{kind}:{k}:B_null"] for r in rows])
            m[f"{base}_half_A_count"] = int(a.sum()); m[f"{base}_half_B_count"] = int(b.sum())
            m[f"{base}_half_both_count"] = int((a * b).sum())
            m[f"{base}_half_both_null_expected"] = float((pa * pb).sum())
            m[f"{base}_half_A_null_expected"] = float(pa.sum())
            m[f"{base}_confirm_rate"] = float((a * b).sum() / a.sum()) if a.sum() else None
            m[f"{base}_confirm_rate_null"] = float((pa * pb).sum() / pa.sum()) if pa.sum() else None
    # joint table winner status x cycle presence (q0039)
    for r in rows:
        ws = "none" if r[f"{kind}:no_weak_cw"] else ("weak_only" if r[f"{kind}:no_strict_cw"] else "strict")
        cy = "cycle" if r[f"{kind}:has_cycle"] else "nocycle"
        m[f"joint_{ws}_{cy}"] = m.get(f"joint_{ws}_{cy}", 0) + 1
    bo = [r[f"{kind}:borda_outside_ml"] for r in rows if r[f"{kind}:borda_outside_ml"] is not None]
    bn = [r[f"{kind}:borda_outside_ml:null_raw"] for r in rows if r[f"{kind}:borda_outside_ml:null_raw"] is not None]
    l1 = [r[f"{kind}:l1_borda_ml"] for r in rows if r[f"{kind}:l1_borda_ml"] is not None]
    m["share_borda_outside_ml"] = float(np.mean(bo)) if bo else None
    m["share_borda_outside_ml_null_raw"] = float(np.mean(bn)) if bn else None
    m["l1_borda_ml_mean"] = float(np.mean(l1)) if l1 else None
    m["prompts"] = n
    return m


def run_stats(view, out, cfg, per=None, prompts=None, models=None, n_union=None, tag="", lam=None):
    t0 = time.time()
    if per is None:
        models, prompts, per, n_union = build_view(view, out, cfg.get("max_files"))
    kinds = ["majority", "mixture", "pooled"] if view == "criteria" else ["single"]
    lam_cv, table = choose_lambda(per, prompts)
    # The null plugs in a lightly regularized fit (fixed lam, n18's 0.1). The CV-optimal lam (10-30 here) predicts
    # held-out votes best but shrinks strengths toward ties, so its null over-predicts no-winner prompts; the
    # double bootstrap around the shrunk point does not undo that (control r7113: excess -0.056 on exact BT data).
    if lam is None: lam = lam_cv
    log(out, "ridge cv", json.dumps({str(k): v for k, v in table.items()}), "cv-optimal", lam_cv, "used", lam)
    progress(out, 0.1, phase="loaded", prompts=len(prompts), ridge=lam)
    vh = int(hashlib.sha256((view + tag).encode()).hexdigest()[:6], 16)
    jobs = [(p, i, per[p], kinds, lam, cfg, 19_000_000 + 1000 * (vh % 1000) + i) for i, p in enumerate(prompts)]
    rows, fails = [], []
    with ProcessPoolExecutor(cfg["workers"]) as ex:
        futs = {ex.submit(analyse_prompt, j): j[0] for j in jobs}
        for k, fu in enumerate(as_completed(futs)):
            try: rows.append(fu.result())
            except Exception: fails.append((futs[fu], traceback.format_exc()[-400:]))
            if (k + 1) % 20 == 0: progress(out, 0.1 + 0.85 * (k + 1) / len(jobs), prompts_done=k + 1)
    if fails:
        log(out, "PROMPT FAILURES", len(fails), fails[:3])
        raise RuntimeError(f"{len(fails)} prompts failed; prevalence needs every prompt")
    rows.sort(key=lambda r: r["prompt_index"])
    rng = np.random.default_rng(1919)
    summ = {kind: summarize_kind(rows, kind, rng) for kind in kinds}
    import csv
    flat = [{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items()} for r in rows]
    with open(Path(out) / f"rapidata_{view}{tag}_per_prompt.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(flat[0].keys())); w.writeheader(); w.writerows(flat)
    write(Path(out) / f"rapidata_{view}{tag}_summary.json", dict(summary=summ, ridge_lambda=lam, ridge_lambda_cv=lam_cv, ridge_cv=table, models=models,
                                                                prompts=len(prompts), prompts_union=n_union, cfg=cfg))
    return rows, summ, lam, models, len(prompts), n_union, time.time() - t0


# ----------------------------------------------------------------------------- dynamics (n16b pipeline)
def dyn_matrices(view, per, prompts):
    """Dynamics matrix per prompt: smoothed P (single) or the equal-weight criteria mixture (criteria), for full/A/B."""
    kind = "mixture" if view == "criteria" else "single"
    res = {}
    for p in prompts:
        d = {}
        for h in ("full", "A", "B"):
            M, P, Psm = margins(per[p][h][None], kind)
            d[h] = (Psm[0], {k: bool(v[0]) for k, v in flags(M).items() if k in FLAG_KEYS})
        res[p] = d
    return res


def select_dyn(view, per, prompts):
    mats = dyn_matrices(view, per, prompts)
    seta = [p for p in prompts if all(mats[p][h][1]["no_weak_cw"] for h in ("full", "A", "B"))]
    candc = [p for p in prompts if p not in seta and not mats[p]["full"][1]["no_weak_cw"]
             and all(mats[p][h][1]["has_cycle"] for h in ("full", "A", "B"))]
    setc = []
    if candc:
        ids = np.random.default_rng(0).choice(len(candc), min(4, len(candc)), replace=False)
        setc = [candc[i] for i in sorted(ids)]
    sel = [(p, "a") for p in seta] + [(p, "c") for p in setc]
    return sel, mats, len(candc)


def run_dyn(args, out):
    t0 = time.monotonic()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from sim.n16b import driver as d
    from sim.n16b.check import run as check_run
    check_run()  # n16b's numerical invariants gate the dynamics
    models, prompts, per, n_union = build_view(args.view, out, args.max_files)
    sel, mats, n_candc = select_dyn(args.view, per, prompts)
    if args.smoke_any and not sel:
        sel = [(prompts[0], "smoke")]  # code smoke only: exercises the pipeline on an unselected matrix
    mine = [x for j, x in enumerate(sel) if j % args.dyn_shards == args.dyn_shard]
    write(Path(out) / "selection.json", dict(view=args.view, selected=[dict(prompt=p, set=s) for p, s in sel],
                                             set_a=sum(s == "a" for _, s in sel), set_c_candidates=n_candc, mine=[p for p, _ in mine]))
    progress(out, 0.05, phase="selected", selected=len(sel), mine=len(mine))
    base_metrics = dict(dyn_selected_total=len(sel), dyn_set_a=sum(s == "a" for _, s in sel), dyn_set_c_candidates=n_candc,
                        dyn_matrices=len(mine), prompts=len(prompts))
    state = {k: None for k in ("exploitability_E0", "regularized_gap_Etau", "max_real_eigenvalue", "oscillation_amplitude", "cyclic_share_kappa")}
    if not mine:
        metrics = dict(base_metrics, label_agreement=None,
                       note="no confirmed cyclic prompt falls in this shard: a measured empty selection, not a dynamics result")
        state.update(view=args.view, tau_indices=args.tau_indices, wall_seconds=time.monotonic() - t0)
        write(Path(out) / "result.json", dict(metrics=metrics, state=state, cost=0.0, tracking_url=None))
        return
    results = []
    for j, (p, s) in enumerate(mine):
        dest = Path(out) / f"matrix-{prompts.index(p)}"; dest.mkdir(exist_ok=True)
        rec = dict(id=p, judge=f"rapidata-{args.view}", source_run="hf:Rapidata", models=models, source_sha256=None,
                   matrices=dict(logit_average=mats[p]["full"][0].tolist(), first=mats[p]["A"][0].tolist(), reverse=mats[p]["B"][0].tolist()))
        P = np.array(rec["matrices"]["logit_average"])
        info = d.matrix_info(P)
        fps, sols = d.static_rows(rec, args.tau_indices)
        tasks, rows = d.build_tasks(P, args.tau_indices, sols, args.cell_seconds)
        with ProcessPoolExecutor(args.workers) as pool:
            for got in pool.map(d.execute, tasks): rows += got
        metrics_m, state_m = d.summarize(rows, fps, info)
        d.write(dest / "fixed-points.json", fps)
        with (dest / "cells.jsonl").open("w") as f:
            for r in rows: f.write(json.dumps(d.clean(d.stripped(r))) + "\n")
        try: d.figure(dest, rows, f"Rapidata {args.view} / prompt {prompts.index(p)} / set {info['set']}")
        except Exception: pass
        d.write(dest / "result.json", dict(metrics=metrics_m, state=state_m, prompt=p, rapidata_set=s, matrix_set=info["set"]))
        results.append(dict(metrics=metrics_m, state=state_m))
        progress(out, 0.05 + 0.95 * (j + 1) / len(mine), matrices_done=j + 1)
    ns = sum(r["metrics"]["n_small"] for r in results); na = sum(r["metrics"]["n_agree"] for r in results)
    metrics = dict(base_metrics, label_agreement=na / ns if ns else None, n_small=ns, n_agree=na,
                   n_unresolved=sum(r["metrics"]["n_unresolved"] for r in results),
                   definite_unstable_cells=sum(r["metrics"]["definite_unstable_cells"] for r in results),
                   tau_critical=max((r["metrics"]["tau_critical"] for r in results if r["metrics"]["tau_critical"] is not None), default=None),
                   n_fixed_point_failures=sum(r["metrics"]["n_fixed_point_failures"] for r in results))
    for key in state:
        vals = [r["state"][key] for r in results if r["state"].get(key) is not None]
        state[key] = float(np.median(vals)) if vals else None
    state.update(view=args.view, tau_indices=args.tau_indices, wall_seconds=time.monotonic() - t0,
                 scope="Selected confirmed-cyclic prompts, not prevalence")
    write(Path(out) / "result.json", dict(metrics=metrics, state=state, cost=0.0, tracking_url=None))


# ----------------------------------------------------------------------------- control
def run_control(args, out, cfg):
    """Synthetic votes on the real style per-pair counts: (1) exact BT from each prompt's fit -> excess ~ 0;
    (2) 10% of prompts planted with a 3-item Condorcet cycle (margin 0.62 on top of BT) -> excess ~ planted share."""
    models, prompts, per, n_union = build_view("style", out, args.max_files)
    rng = np.random.default_rng(7)
    n = len(models)
    planted = set(rng.choice(len(prompts), max(1, len(prompts) // 10), replace=False).tolist())
    # truth: each prompt's lightly regularized fit to the real style votes
    fits = {p: bt_fit_batch(per[p]["full"].sum(0)[None], 1e-2)[0] for p in prompts}
    planted_share = len(planted) / len(prompts)
    res = defaultdict(list)
    plan = [("bt", r, lam_c) for r in range(args.control_reps) for lam_c in args.lam_list] + \
           [("planted", r, args.lam_list[0]) for r in range(args.control_planted_reps)]
    for name, rep_i, lam_c in plan:
        rs = np.random.default_rng(1000 + rep_i)
        perS = {}
        for i, p in enumerate(prompts):
            full = per[p]["full"]
            if name == "planted" and i in planted:
                W = syn_planted(fits[p], full, rs)
            else:
                W = simulate(fits[p], full, 1, rs)[0]
            A, B = split_halves_counts(W, rs)
            perS[p] = dict(full=W, A=A, B=B)
        _, summ, *_ = run_stats("style", out, cfg, per=perS, prompts=prompts, models=models, n_union=n_union,
                                tag=f"_control_{name}_r{rep_i}_lam{lam_c:g}", lam=lam_c)
        res[(name, lam_c)].append(summ["single"])
        log(out, "control rep", name, rep_i, lam_c, summ["single"]["share_no_condorcet_above_null"])
    m = dict(control_planted_share_true=planted_share, control_reps=args.control_reps)
    for (name, lam_c), lst in res.items():
        pre = f"control_{name}" + ("" if lam_c == args.lam_list[0] else f"_lam{lam_c:g}")
        ex = np.array([x["share_no_condorcet_above_null"] for x in lst])
        m[f"{pre}_excess"] = float(ex.mean())
        m[f"{pre}_excess_rep_sd"] = float(ex.std(ddof=1)) if len(ex) > 1 else None
        m[f"{pre}_excess_se"] = float(ex.std(ddof=1) / np.sqrt(len(ex))) if len(ex) > 1 else None
        m[f"{pre}_share"] = float(np.mean([x["share_no_condorcet"] for x in lst]))
        m[f"{pre}_null"] = float(np.mean([x["share_no_condorcet_null"] for x in lst]))
        m[f"{pre}_null_raw"] = float(np.mean([x["share_no_condorcet_null_raw"] for x in lst]))
        m[f"{pre}_kappa_excess"] = float(np.mean([x["kappa_logit_above_null"] for x in lst]))
        m[f"{pre}_has_cycle_excess"] = float(np.mean([x["share_has_cycle_above_null"] for x in lst]))
        m[f"{pre}_reps"] = [float(v) for v in ex]
    m["control_planted_gain"] = m["control_planted_excess"] - m["control_bt_excess"]
    m["control_planted_recovery"] = m["control_planted_gain"] / planted_share
    ok = abs(m["control_bt_excess"]) <= 0.02 and m["control_planted_recovery"] >= 0.5
    m["control_pass"] = float(ok)
    write(Path(out) / "result.json", dict(metrics=m, state=dict(cyclic_share_kappa=None,
                                                               exploitability_E0=None, regularized_gap_Etau=None,
                                                               max_real_eigenvalue=None, oscillation_amplitude=None),
                                          cost=0.0, tracking_url=None))
    log(out, "CONTROL", json.dumps(clean(m)))
    if not ok: raise SystemExit("control failed")


def syn_planted(s, full, rng):
    """BT from s with a 3-cycle (margins .62) planted among the top 3 items."""
    n = len(s)
    Pt = expit(s[:, None] - s[None, :])
    top = np.argsort(-s)[:3]
    for a, b in ((0, 1), (1, 2), (2, 0)):
        Pt[top[a], top[b]] = 0.62; Pt[top[b], top[a]] = 0.38
    iu = np.triu_indices(n, 1)
    W = np.zeros((1, n, n)); tot = (full[0] + full[0].T)[iu].astype(int)
    w = rng.binomial(tot, Pt[iu]); W[0][iu] = w; W[0][(iu[1], iu[0])] = tot - w
    return W


def split_halves_counts(W, rng):
    """Split a (C,n,n) count stack into two halves pair by pair (hypergeometric)."""
    A = np.zeros_like(W); B = np.zeros_like(W)
    C, n, _ = W.shape
    for c in range(C):
        for i in range(n):
            for j in range(i + 1, n):
                v1, v2 = int(W[c, i, j]), int(W[c, j, i]); t = v1 + v2
                if t == 0: continue
                h = t // 2 + (rng.random() < 0.5 if t % 2 else 0)
                x = rng.hypergeometric(v1, v2, h) if h > 0 else 0
                A[c, i, j], A[c, j, i] = x, h - x; B[c, i, j], B[c, j, i] = v1 - x, v2 - h + x
    return A, B


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["stats", "dyn", "control", "selftest"], required=True)
    ap.add_argument("--view", default="style", choices=CRITS + ["criteria"])
    ap.add_argument("--null", type=int, default=2000); ap.add_argument("--outer", type=int, default=200)
    ap.add_argument("--inner", type=int, default=200); ap.add_argument("--borda", type=int, default=200)
    ap.add_argument("--workers", type=int, default=32); ap.add_argument("--max-files", type=int, default=None)
    ap.add_argument("--tau-indices", type=int, nargs="+", default=[0, 4, 8, 12])
    ap.add_argument("--dyn-shard", type=int, default=0); ap.add_argument("--dyn-shards", type=int, default=1)
    ap.add_argument("--cell-seconds", type=float, default=40.0)
    ap.add_argument("--min-prompts", type=int, default=250)
    ap.add_argument("--smoke-any", action="store_true")
    ap.add_argument("--lam-list", type=float, nargs="+", default=[0.1],
                    help="first value is the headline ridge; the rest are sensitivity runs on the same data")
    ap.add_argument("--control-reps", type=int, default=6); ap.add_argument("--control-planted-reps", type=int, default=2)
    args = ap.parse_args()
    out = Path(os.environ.get("LOOP_RUN_DIR", "out_n19")); out.mkdir(parents=True, exist_ok=True)
    progress(out, 0.0, phase="start")
    cfg = dict(null=args.null, outer=args.outer, inner=args.inner, borda=args.borda, workers=args.workers, max_files=args.max_files)
    if args.mode == "selftest":
        selftest(); return
    if args.mode == "control":
        run_control(args, out, cfg); return
    if args.mode == "dyn":
        run_dyn(args, out); return
    models, prompts, per, n_union = build_view(args.view, out, args.max_files)
    sens = {}
    for lam_s in args.lam_list[1:]:
        _, summ_s, *_ = run_stats(args.view, out, cfg, per=per, prompts=prompts, models=models, n_union=n_union,
                                  tag=f"_lam{lam_s:g}", lam=lam_s)
        sens[lam_s] = summ_s
    rows, summ, lam, models, n_prompts, n_union, secs = run_stats(args.view, out, cfg, per=per, prompts=prompts, models=models,
                                                                 n_union=n_union, lam=args.lam_list[0])
    if n_prompts < args.min_prompts:
        raise RuntimeError(f"only {n_prompts} prompts loaded (expected 282)")
    head = summ["majority"] if args.view == "criteria" else summ["single"]
    metrics = dict(head)
    if args.view == "criteria":
        for kind in ("mixture", "pooled"):
            for k, v in summ[kind].items(): metrics[f"{kind}_{k}"] = v
        # infinite-vote limit of transitive but different criteria: majority of the three fitted BT rankings
        for k in FLAG_KEYS:
            metrics[f"majority_{k}_bt_limit_share"] = float(np.mean([r[f"majority:{k}:bt_limit"] for r in rows]))
        metrics["criteria_rank_corr_mean"] = float(np.nanmean([r["criteria_rank_corr_mean"] for r in rows]))
    for lam_s, summ_s in sens.items():
        hk = "majority" if args.view == "criteria" else "single"
        for k in ("share_no_condorcet", "share_no_condorcet_null", "share_no_condorcet_above_null",
                  "share_no_condorcet_above_null_ci_low", "share_no_condorcet_above_null_ci_high",
                  "share_has_cycle_above_null", "kappa_logit_above_null"):
            metrics[f"lam{lam_s:g}_{k}"] = summ_s[hk][k]
    metrics.update(view=args.view, ridge_lambda=lam, prompts_union=n_union, seconds=secs)
    state = dict(cyclic_share_kappa=head["kappa_logit_mean"], cyclic_share_kappa_null=head["kappa_logit_null"],
                 exploitability_E0=None, regularized_gap_Etau=None, max_real_eigenvalue=None, oscillation_amplitude=None)
    write(out / "result.json", dict(metrics=metrics, state=state, cost=0.0, tracking_url=None))
    progress(out, 1.0, share_no_condorcet_above_null=metrics["share_no_condorcet_above_null"])
    log(out, "METRICS", json.dumps(clean(metrics)))


def selftest():
    """Shapes and invariants on synthetic inputs (no data)."""
    rng = np.random.default_rng(0)
    cyc = np.array([[0, 6, 4], [4, 0, 6], [6, 4, 0]], float)[None, None]
    f, *_ = stat_batch(cyc, "single")
    assert f["no_weak_cw"][0] and f["has_cycle"][0] and f["top_cycle"][0] and f["cyc_triads"][0] == 1
    lin = np.array([[0, 6, 6], [4, 0, 6], [4, 4, 0]], float)[None, None]
    f, *_ = stat_batch(lin, "single")
    assert not f["no_weak_cw"][0] and not f["has_cycle"][0] and f["cyc_triads"][0] == 0
    # lower cycle below a winner: 0 beats all; 1>2>3>1
    W = np.full((4, 4), 5.0); np.fill_diagonal(W, 0)
    W[0, 1:] = 9; W[1:, 0] = 1
    for a, b in ((1, 2), (2, 3), (3, 1)): W[a, b] = 7; W[b, a] = 3
    f, *_ = stat_batch(W[None, None], "single")
    assert not f["no_strict_cw"][0] and f["has_cycle"][0] and not f["top_cycle"][0]
    # criteria paradox: three transitive criteria with rotated rankings -> majority cycle, mixture tie-free cycle
    def rank(order):
        M = np.zeros((3, 3))
        for i, a in enumerate(order):
            for b in order[i + 1:]: M[a, b] = 8; M[b, a] = 2
        return M
    Ws = np.stack([rank([0, 1, 2]), rank([1, 2, 0]), rank([2, 0, 1])])[None]
    f, *_ = stat_batch(Ws, "majority"); assert f["no_weak_cw"][0] and f["top_cycle"][0]
    s = np.array([1.0, 0.3, -0.2, -1.1, 0.0, 0.5])
    N = np.full((1, 6, 6), 300.0); N[0][np.diag_indices(6)] = 0
    sims = simulate(s, N, 50, rng)
    assert np.all(sims + np.swapaxes(sims, 2, 3) == (N + np.swapaxes(N, 1, 2))[None]), "pair totals not preserved"
    sh = bt_fit_batch(sims.sum(1), 1e-3)
    assert np.abs(sh.mean(0) - (s - s.mean())).max() < 0.05, sh.mean(0)
    o, l1, supp = borda_ml(np.array([[.5, .6, .4], [.4, .5, .6], [.6, .4, .5]]), np.array([[0, 1, -1], [-1, 0, 1], [1, -1, 0.]]))
    assert supp == 3 and not o
    # end-to-end engine on synthetic BT prompts (tiny sizes)
    per = {}
    for i in range(6):
        full = simulate(s * (i / 3), N, 1, rng)[0]
        A, B = split_halves_counts(full, rng)
        per[f"p{i}"] = dict(full=full, A=A, B=B)
    lam, _ = choose_lambda(per, list(per))
    cfg = dict(null=50, outer=5, inner=10, borda=5)
    rows = [analyse_prompt((p, i, per[p], ["single"], lam, cfg, i)) for i, p in enumerate(per)]
    summ = summarize_kind(rows, "single", rng, nboot=100)
    assert summ["prompts"] == 6 and "share_no_condorcet_above_null" in summ
    per3 = {p: dict(full=np.concatenate([v["full"]] * 3), A=np.concatenate([v["A"]] * 3), B=np.concatenate([v["B"]] * 3)) for p, v in per.items()}
    rows3 = [analyse_prompt((p, i, per3[p], ["majority", "mixture", "pooled"], lam, cfg, i)) for i, p in enumerate(per3)]
    for kind in ("majority", "mixture", "pooled"): summarize_kind(rows3, kind, rng, nboot=100)
    sel, mats, nc = select_dyn("criteria", per3, list(per3))
    print("selftest ok", lam, json.dumps(clean({k: v for k, v in summ.items() if "share_no_condorcet" in k})), flush=True)


if __name__ == "__main__":
    main()
