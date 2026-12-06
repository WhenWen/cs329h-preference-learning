"""Chatbot Arena preference-matrix builder (frozen recipe for R1-R3, nodes n09/n10/n11/n12).

Recipe (prereg R1, theory C1):
  * votes from an ungated lmarena-ai/arena-human-preference-* release (never accept terms);
  * models are the responses; a vote gives y = 1 (model_a wins), 0 (model_b wins), 1/2 (any tie, incl. both-bad);
  * counts: W[i, j] = sum of y for i over battles of i vs j, N[i, j] = battles;
  * main set = the largest set of models whose every pair has >= min_battles battles (maximum clique; ties broken by votes);
  * P_hat[i, j] = W/N on the main set; logit uses the continuity-corrected (W + 1/2)/(N + 1);
  * side matrix = all models, pairs below min_battles imputed by the BT fit on all votes.

Usage:
    from real.arena import load_votes, build
    votes = load_votes("140k")          # pandas DataFrame
    M = build(votes, min_battles=50)    # dict with models, W, N, P, Y, ...
    M["hash"]                           # sha256 of the main-set (models, W, N), to compare across nodes
"""
from __future__ import annotations

import hashlib
import io
import os
import urllib.request

import numpy as np
import pandas as pd

DATASETS = {
    "140k": ("lmarena-ai/arena-human-preference-140k",
             [f"data/train-0000{i}-of-00007.parquet" for i in range(7)]),
    "100k": ("lmarena-ai/arena-human-preference-100k", ["data/arena-explorer-preference-100k.parquet"]),
    "55k": ("lmarena-ai/arena-human-preference-55k", ["train.csv"]),
}
KEEP_COLS = ["model_a", "model_b", "winner", "language", "is_code", "category_tag", "anony",
             "winner_model_a", "winner_model_b", "winner_tie", "timestamp", "tstamp", "evaluation_session_id"]


def _fetch(repo: str, fname: str) -> str:
    """Download one file of an ungated dataset repo; returns a local path. No token, no terms."""
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    errs = []
    try:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(repo_id=repo, filename=fname, repo_type="dataset", token=False)
    except Exception as e:  # fall back to a plain HTTPS download
        errs.append(f"hf_hub_download: {e!r}")
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{fname}"
    cache = os.path.join(os.environ.get("TMPDIR", "/tmp"), "arena_cache", repo.replace("/", "__"))
    os.makedirs(cache, exist_ok=True)
    out = os.path.join(cache, fname.replace("/", "__"))
    if not os.path.exists(out):
        try:
            with urllib.request.urlopen(url, timeout=600) as r, open(out + ".part", "wb") as f:
                while True:
                    b = r.read(1 << 22)
                    if not b:
                        break
                    f.write(b)
            os.replace(out + ".part", out)
        except Exception as e:
            errs.append(f"urllib {url}: {e!r}")
            raise RuntimeError("download failed: " + " | ".join(errs))
    return out


def _flatten_tags(tags) -> dict:
    """category_tag (140k) is a nested dict; return {'group.key': bool} for boolean leaves."""
    out = {}
    if not isinstance(tags, dict):
        return out
    for g, d in tags.items():
        if isinstance(d, dict):
            for k, v in d.items():
                if isinstance(v, (bool, np.bool_)):
                    out[f"{g}.{k}"] = bool(v)
    return out


def load_votes(name: str = "140k", flatten_tags: bool = True) -> pd.DataFrame:
    """Return one row per vote: model_a, model_b, y in {0, .5, 1}, plus language / is_code / category flags if present."""
    repo, files = DATASETS[name]
    frames = []
    for f in files:
        path = _fetch(repo, f)
        if f.endswith(".parquet"):
            import pyarrow.parquet as pq
            schema = pq.read_schema(path)
            cols = [c for c in KEEP_COLS if c in schema.names]
            frames.append(pq.read_table(path, columns=cols).to_pandas())
        else:
            df = pd.read_csv(path, usecols=lambda c: c in KEEP_COLS)
            frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    n_raw = len(df)
    if "winner" in df.columns:
        w = df["winner"].astype(str).str.lower()
        y = np.where(w == "model_a", 1.0, np.where(w == "model_b", 0.0,
                     np.where(w.str.startswith("tie") | w.str.startswith("both"), 0.5, np.nan)))
    else:  # 55k one-hot
        y = np.where(df["winner_model_a"] == 1, 1.0, np.where(df["winner_model_b"] == 1, 0.0,
                     np.where(df["winner_tie"] == 1, 0.5, np.nan)))
    df["y"] = y
    if "anony" in df.columns:
        df = df[df["anony"].astype(bool)]
    df = df[np.isfinite(df["y"]) & (df["model_a"] != df["model_b"])].copy()
    if flatten_tags and "category_tag" in df.columns:
        flat = pd.DataFrame([_flatten_tags(t) for t in df["category_tag"]], index=df.index)
        df = pd.concat([df.drop(columns=["category_tag"]), flat.add_prefix("cat:")], axis=1)
    elif "category_tag" in df.columns:
        df = df.drop(columns=["category_tag"])
    df = df.drop(columns=[c for c in ["winner", "winner_model_a", "winner_model_b", "winner_tie"] if c in df.columns])
    df.attrs["n_raw"] = n_raw
    df.attrs["dataset"] = repo
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------------------------------- counts

def counts(votes: pd.DataFrame, models=None):
    """W[i,j] = sum y for i (ties 1/2), N[i,j] = battles, over the given model list (default: all)."""
    if models is None:
        models = sorted(set(votes["model_a"]) | set(votes["model_b"]))
    idx = {m: k for k, m in enumerate(models)}
    keep = votes["model_a"].isin(idx) & votes["model_b"].isin(idx)
    a = votes.loc[keep, "model_a"].map(idx).to_numpy()
    b = votes.loc[keep, "model_b"].map(idx).to_numpy()
    y = votes.loc[keep, "y"].to_numpy(float)
    n = len(models)
    W = np.zeros((n, n)); N = np.zeros((n, n))
    np.add.at(W, (a, b), y); np.add.at(W, (b, a), 1 - y)
    np.add.at(N, (a, b), 1); np.add.at(N, (b, a), 1)
    return list(models), W, N


def max_complete_set(models, N, min_battles=50, max_cliques=2_000_000):
    """Largest set whose every pair has >= min_battles battles (maximum clique; ties -> most votes)."""
    import networkx as nx
    n = len(models)
    G = nx.Graph(); G.add_nodes_from(range(n))
    G.add_edges_from((i, j) for i in range(n) for j in range(i + 1, n) if N[i, j] >= min_battles)
    best, best_key, seen = None, None, 0
    for c in nx.find_cliques(G):
        seen += 1
        key = (len(c), N[np.ix_(c, c)].sum())
        if best_key is None or key > best_key:
            best, best_key = c, key
        if seen > max_cliques:
            c2, _ = nx.max_weight_clique(G, weight=None)
            if len(c2) > len(best):
                best = c2
            break
    return [models[k] for k in sorted(best)]


# ----------------------------------------------------------------------------------------------- BT

def bt_fit(W, N, ridge=1e-6, iters=200):
    """Bradley-Terry MLE with ties counted as half wins: max sum_ij W_ij log sigma(r_i - r_j). Newton; mean-zero r."""
    n = len(W)
    r = np.zeros(n)
    for _ in range(iters):
        D = r[:, None] - r[None, :]
        S = 1 / (1 + np.exp(-D))
        g = (W - N * S).sum(1) - ridge * r          # gradient of log-lik
        H = -(N * S * (1 - S))
        H[np.diag_indices(n)] = -H.sum(1)            # Laplacian (negated Hessian)
        H += ridge * np.eye(n) + 1e-12
        step = np.linalg.lstsq(H, g, rcond=None)[0]
        r = r + step; r -= r.mean()
        if np.abs(step).max() < 1e-12:
            break
    return r


def sig(z):
    return 1 / (1 + np.exp(-z))


# ----------------------------------------------------------------------------------------------- Hodge

def hodge(Y, w=None):
    """Hodge decomposition of a skew matrix Y on the complete graph (C1).

    Gradient part s_i - s_j with s the (weighted) least-squares potential; on the complete graph the harmonic
    part is zero, so the cyclic (curl) part is the residual. Returns (kappa, s, R) with
    kappa = ||R||^2 / ||Y||^2 over i<j (weighted by w if given).
    """
    n = len(Y)
    iu = np.triu_indices(n, 1)
    if w is None:
        s = Y.mean(1)   # exact LS solution on the complete graph
        G = s[:, None] - s[None, :]
        R = Y - G
        return float((R[iu] ** 2).sum() / (Y[iu] ** 2).sum()), s, R
    L = -w.copy(); L[np.diag_indices(n)] = w.sum(1)
    s = np.linalg.lstsq(L, (w * Y).sum(1), rcond=None)[0]; s -= s.mean()
    R = Y - (s[:, None] - s[None, :])
    return float((w[iu] * R[iu] ** 2).sum() / (w[iu] * Y[iu] ** 2).sum()), s, R


def logit_hat(W, N):
    """Continuity-corrected logit of the empirical win rate (finite even for 0 or N wins)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        p = (W + 0.5) / (N + 1.0)
        Y = np.log(p) - np.log1p(-p)
    np.fill_diagonal(Y, 0.0)
    return Y


def build(votes: pd.DataFrame, min_battles: int = 50) -> dict:
    """Main matrix (largest complete set with >= min_battles per pair) and side matrix (all models, BT-imputed)."""
    all_models, Wa, Na = counts(votes)
    main = max_complete_set(all_models, Na, min_battles)
    ix = [all_models.index(m) for m in main]
    W, N = Wa[np.ix_(ix, ix)], Na[np.ix_(ix, ix)]
    with np.errstate(divide="ignore", invalid="ignore"):
        P = np.where(N > 0, W / np.maximum(N, 1), 0.5)
    np.fill_diagonal(P, 0.5)
    Y = logit_hat(W, N)
    # side matrix: all models with >= 1 battle against the connected component; BT fit on all votes
    r_all = bt_fit(Wa, Na)
    with np.errstate(divide="ignore", invalid="ignore"):
        Ps = np.where(Na >= min_battles, Wa / np.maximum(Na, 1), sig(r_all[:, None] - r_all[None, :]))
    np.fill_diagonal(Ps, 0.5)
    Ys = np.where(Na >= min_battles, logit_hat(Wa, Na), r_all[:, None] - r_all[None, :])
    np.fill_diagonal(Ys, 0.0)
    h = hashlib.sha256()
    h.update("\n".join(main).encode()); h.update(np.round(W, 3).tobytes()); h.update(N.tobytes())
    return dict(models=main, W=W, N=N, P=P, Y=Y,
                all_models=all_models, W_all=Wa, N_all=Na, P_side=Ps, Y_side=Ys, r_all=r_all,
                imputed_share=float(((Na < min_battles)[np.triu_indices(len(Na), 1)]).mean()),
                min_battles=min_battles, hash=h.hexdigest()[:16])
