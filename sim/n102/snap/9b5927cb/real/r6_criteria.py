"""R6 (node n17): criteria as voters. Per prompt, each rated aspect is a voter over the prompt's responses.

    python -m real.r6_criteria --dataset ultrafeedback --full-stats --dyn-ranks 0
    python -m real.r6_criteria --dataset ultrafeedback --dyn-ranks 7
    python -m real.r6_criteria --dataset helpsteer --full-stats --dyn-ranks 0
    python -m real.r6_criteria --control --full-stats --dyn-ranks 0          # synthetic Condorcet paradox

Preference matrix (equal weights): P_ij = sum_a w_a D_a(i, j), D_a = 1 if aspect a rates i above j, 1/2 if equal, 0 if
below; w_a = 1/k. A prompt is kept if it has >= 3 responses with every used aspect rated (responses with N/A dropped).

Per prompt (all definitions are on the strict-majority graph i -> j iff P_ij > 1/2):
  * no_condorcet (primary, share_no_condorcet): no weak Condorcet winner, i.e. every response is strictly beaten by
    some other. This implies a strict-majority cycle (follow the beaters). Ties (P_ij = 1/2) never count as cycles.
  * no_strict_condorcet: no response strictly beats every other (inflated by ties, reported for completeness).
  * has_cycle: the strict-majority graph has a directed cycle (a Condorcet winner may still exist outside it).
  * n_triads: intransitive (cyclic) triples.
  * kappa_lin: Hodge cyclic share of A = P - 1/2 (no clipping); kappa_logit: same on logit(P clipped to [1e-3, 1-1e-3])
    (the n09/n11 convention).
  * Borda winner(s) = argmax row mean of P; borda_outside_ml = no maximal lottery (with ties they form a polytope)
    puts mass > 1e-9 on a Borda winner; l1_borda_ml = || uniform over Borda winners - ML ||_1 for the maximal lottery
    with the most mass on the Borda winners (the tau -> 0 Borda policy).
Variants (--full-stats): leave-one-aspect-out, soft (P_ij = mean_a sigmoid(r_ia - r_ja), the fine-grained rating
gaps), aspects + overall score as a fifth voter, and Dirichlet(1) aspect weights with 1000 draws per prompt.

Dynamics (--dyn-ranks): the no-Condorcet prompts' equal-weight matrices are grouped into classes up to relabelling
the responses; classes are ordered by alternating (frequency desc, kappa_lin desc) and rank k is run through the n11
pipeline (sim/r3/run_r3.py: fixed points, two-timescale Jacobian labels, on-policy / averaged / damped trajectories)
at lambda = 1, plus the two-timescale flow with sampling mixture mu = (1 - lambda) uniform + lambda p at lambda = 1/2.
label_agreement = share of non-slow small-start cells whose trajectory label equals the Jacobian's.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import argparse  # noqa: E402
import gzip  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
from scipy.special import expit, softmax  # noqa: E402

from sim.r3 import dyn  # noqa: E402
from sim.r3 import run_r3 as R3  # noqa: E402

RUN = os.environ.get("LOOP_RUN_DIR", "runs_local/r6")
os.makedirs(RUN, exist_ok=True)
T0 = time.time()
EPS = 1e-9
N_DIR = 1000
UF_REPO = "openbmb/UltraFeedback"
UF_FILES = ["evol_instruct.jsonl", "false_qa.jsonl", "flan.jsonl", "sharegpt.jsonl", "truthful_qa.jsonl",
            "ultrachat.jsonl"]
UF_ASPECTS = ["helpfulness", "honesty", "instruction_following", "truthfulness"]
HS = {"helpsteer": ("nvidia/HelpSteer", ["train.jsonl.gz", "validation.jsonl.gz"]),
      "helpsteer2": ("nvidia/HelpSteer2", ["train.jsonl.gz", "validation.jsonl.gz"])}
HS_ATTR = ["helpfulness", "correctness", "coherence", "complexity", "verbosity"]
HS_MAIN = ["helpfulness", "correctness", "coherence"]  # quality attributes; complexity / verbosity are not "higher = better"
TF_FORMULA_N3 = 2 * (np.sqrt(3) / 6) / 3  # F1 n=3 c=1/6 (the paradox matrix): tau_critical = 2 beta / n = 0.19245


def log(*a):
    print(f"[{time.time() - T0:8.1f}s]", *a, flush=True)


def progress(frac, **m):
    with open(os.path.join(RUN, "progress.jsonl"), "a") as f:
        f.write(json.dumps({"fraction": round(float(frac), 4), "metrics": m}, default=float) + "\n")
    log(f"progress {frac:.3f}", json.dumps(m, default=float))


# ---------------------------------------------------------------------------------------------- data
def fetch(repo, fname, tries=5):
    from real.arena import _fetch
    for k in range(tries):
        try:
            return _fetch(repo, fname)
        except Exception as e:  # noqa: BLE001
            log(f"fetch {repo}/{fname} failed ({e!r}); retry {k}")
            if k == tries - 1:
                raise
            time.sleep(15 * 2 ** k)


def _rating(v):
    if isinstance(v, list):
        v = v[0] if v else None
    if isinstance(v, dict):
        v = v.get("Rating")
    try:
        x = float(v)
    except (TypeError, ValueError):
        return np.nan
    return x if np.isfinite(x) else np.nan


def _num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return np.nan
    return x if np.isfinite(x) else np.nan


def load_ultrafeedback():
    """List of prompts: dict(id, source, R (n x 4 aspect ratings, NaN = N/A), fg, overall)."""
    out, bad_lines = [], 0
    for fn in UF_FILES:
        path = fetch(UF_REPO, fn)
        n0 = len(out)
        with open(path) as f:
            for ln, line in enumerate(f):
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    bad_lines += 1
                    continue
                comps = d.get("completions") or []
                R = np.array([[_rating((c.get("annotations") or {}).get(a)) for a in UF_ASPECTS] for c in comps], float)
                if len(comps) == 0:
                    R = np.zeros((0, len(UF_ASPECTS)))
                fg = np.array([_num(c.get("fine-grained_score")) for c in comps], float)
                ov = np.array([_num(c.get("overall_score")) for c in comps], float)
                out.append(dict(id=f"{fn.split('.')[0]}:{ln}", source=fn.split(".")[0], R=R, fg=fg, overall=ov))
        log(f"{fn}: {len(out) - n0} prompts")
    log(f"ultrafeedback: {len(out)} prompts, {bad_lines} unparsable lines")
    return out, dict(aspects=UF_ASPECTS, bad_lines=bad_lines)


def load_helpsteer(name):
    repo, files = HS[name]
    groups, order = {}, []
    for fn in files:
        path = fetch(repo, fn)
        with gzip.open(path, "rt") as f:
            for line in f:
                d = json.loads(line)
                key = d["prompt"]
                if key not in groups:
                    groups[key] = []
                    order.append(key)
                groups[key].append([_num(d.get(a)) for a in HS_ATTR])
    out = []
    for k, key in enumerate(order):
        R = np.array(groups[key], float)
        out.append(dict(id=f"{name}:{k}", source=name, R=R, fg=R[:, :3].mean(1), overall=np.full(len(R), np.nan)))
    sizes = np.bincount([len(p["R"]) for p in out])
    log(f"{name}: {len(out)} prompts, responses-per-prompt histogram {sizes.tolist()}")
    return out, dict(aspects=HS_ATTR, n_resp_hist=sizes.tolist())


def synthetic_control():
    """Paradox prompts (3 aspects with rotated rankings), transitive prompts, all-tie prompts."""
    par = np.array([[3, 1, 2], [2, 3, 1], [1, 2, 3]], float)  # rows responses, cols aspects
    tra = np.array([[3, 3, 3], [2, 2, 2], [1, 1, 1]], float)
    tie = np.ones((3, 3))
    out = []
    for k in range(200):
        out.append(dict(id=f"paradox:{k}", source="paradox", R=par.copy(), fg=par.mean(1), overall=np.full(3, np.nan)))
    for k in range(100):
        out.append(dict(id=f"transitive:{k}", source="transitive", R=tra.copy(), fg=tra.mean(1), overall=np.full(3, np.nan)))
    for k in range(100):
        out.append(dict(id=f"tie:{k}", source="tie", R=tie.copy(), fg=tie.mean(1), overall=np.full(3, np.nan)))
    return out, dict(aspects=["a0", "a1", "a2"])


# ---------------------------------------------------------------------------------------------- preference matrices
def comparisons(R):
    """D[a, i, j] = 1 if R[i, a] > R[j, a], 1/2 if equal, 0 if below."""
    X = R.T
    return (X[:, :, None] > X[:, None, :]) + 0.5 * (X[:, :, None] == X[:, None, :])


def soft_comparisons(R):
    X = R.T
    return expit(X[:, :, None] - X[:, None, :])


def clean(prompts, cols):
    """Keep responses with every aspect in cols rated; keep prompts with >= 3 such responses."""
    kept, dropped_resp, dropped_prompts = [], 0, 0
    for p in prompts:
        R = p["R"][:, cols] if len(p["R"]) else np.zeros((0, len(cols)))
        ok = np.isfinite(R).all(1)
        dropped_resp += int((~ok).sum())
        if ok.sum() < 3:
            dropped_prompts += 1
            continue
        kept.append(dict(p, Rc=R[ok], fgc=p["fg"][ok], ovc=p["overall"][ok]))
    return kept, dict(dropped_responses=dropped_resp, dropped_prompts=dropped_prompts, prompts=len(kept))


def strict_graph(P):
    S = P > 0.5 + EPS
    np.fill_diagonal(S, False)
    return S


def has_cycle(S):
    n = len(S)
    M = S.astype(np.int64)
    Mk = M.copy()
    for _ in range(n):
        if np.trace(Mk) > 0:
            return True
        Mk = np.minimum(Mk @ M, 1)
    return False


def n_triads(S):
    c = 0
    for i, j, k in itertools.combinations(range(len(S)), 3):
        if (S[i, j] and S[j, k] and S[k, i]) or (S[j, i] and S[k, j] and S[i, k]):
            c += 1
    return c


def kappa(Y):
    s = Y.mean(1)
    tot = float((Y ** 2).sum())
    if tot < 1e-24:
        return 0.0
    return float(((Y - (s[:, None] - s[None, :])) ** 2).sum() / tot)


_ML_CACHE = {}


def ml_cached(P):
    key = (len(P), np.round(P, 10).tobytes())
    if key not in _ML_CACHE:
        _ML_CACHE[key] = dyn.maximal_lottery(P - 0.5)[0]
    return _ML_CACHE[key]


def ml_max_mass(P, idx):
    """Largest total mass a maximal lottery (any optimal strategy of the symmetric game A = P - 1/2) can put on idx.
    With ties the set of maximal lotteries is a polytope; one LP vertex can miss a tied Borda winner."""
    from scipy.optimize import linprog
    n = len(P)
    key = ("mass", n, np.round(P, 10).tobytes(), tuple(idx))
    if key not in _ML_CACHE:
        c = np.zeros(n)
        c[list(idx)] = -1.0
        res = linprog(c, A_ub=P - 0.5, b_ub=np.full(n, 1e-10), A_eq=np.ones((1, n)), b_eq=[1.0],
                      bounds=[(0, None)] * n, method="highs")
        x = np.clip(res.x, 0, None) if res.status == 0 else ml_cached(P)
        _ML_CACHE[key] = (float(x[list(idx)].sum()), x / x.sum())
    return _ML_CACHE[key]


def prompt_stats(P, fg=None):
    n = len(P)
    S = strict_graph(P)
    beaten = S.any(0)
    strict_cw = [i for i in range(n) if S[i, [j for j in range(n) if j != i]].all()]
    weak_cw = [j for j in range(n) if not beaten[j]]
    b = P.mean(1)
    bw = np.flatnonzero(b >= b.max() - 1e-12)
    mass, ml = ml_max_mass(P, tuple(int(i) for i in bw))  # the maximal lottery most favourable to the Borda winners
    bp = np.zeros(n)
    bp[bw] = 1.0 / len(bw)
    Pc = np.clip(P, 1e-3, 1 - 1e-3)
    cyc = bool(has_cycle(S))
    wstat = "strict" if strict_cw else ("weak_only" if weak_cw else "none")
    four = bool(n >= 4 and any(S[a, b] and S[b, c] and S[c, d] and S[d, a]
                               for a, b, c, d in itertools.permutations(range(n), 4)))
    out = dict(n=n, winner_status=wstat, lower_cycle=bool(cyc and len(weak_cw) > 0), top_cycle=bool(len(weak_cw) == 0),
               has_4cycle=four, no_condorcet=bool(len(weak_cw) == 0), no_strict_condorcet=bool(len(strict_cw) == 0),
               has_cycle=cyc, n_triads=n_triads(S), kappa_lin=kappa(P - 0.5),
               kappa_logit=kappa(np.log(Pc / (1 - Pc))), borda_ties=int(len(bw)),
               borda_outside_ml=bool(mass <= 1e-9), l1_borda_ml=float(np.abs(bp - ml).sum()),
               ml_support=int((ml > 1e-9).sum()))
    if fg is not None and np.isfinite(fg).all():
        fw = np.flatnonzero(fg >= fg.max() - 1e-12)
        out["cw_not_top_meanscore"] = bool(len(strict_cw) == 1 and strict_cw[0] not in fw)
        out["borda_not_top_meanscore"] = bool(len(set(bw) & set(fw)) == 0)
    return out


def summarize(rows, prefix=""):
    if not rows:
        return {}
    keys = ["no_condorcet", "no_strict_condorcet", "has_cycle", "borda_outside_ml"]
    out = {f"{prefix}share_{k}": float(np.mean([r[k] for r in rows])) for k in keys}
    out[f"{prefix}prompts"] = len(rows)
    out[f"{prefix}n_triads_mean"] = float(np.mean([r["n_triads"] for r in rows]))
    out[f"{prefix}share_any_triad"] = float(np.mean([r["n_triads"] > 0 for r in rows]))
    out[f"{prefix}kappa_lin_mean"] = float(np.mean([r["kappa_lin"] for r in rows]))
    out[f"{prefix}kappa_logit_mean"] = float(np.mean([r["kappa_logit"] for r in rows]))
    out[f"{prefix}l1_borda_ml_mean"] = float(np.mean([r["l1_borda_ml"] for r in rows]))
    cyc = [r for r in rows if r["no_condorcet"]]
    out[f"{prefix}kappa_lin_mean_cyclic"] = float(np.mean([r["kappa_lin"] for r in cyc])) if cyc else float("nan")
    out[f"{prefix}l1_borda_ml_mean_cyclic"] = float(np.mean([r["l1_borda_ml"] for r in cyc])) if cyc else float("nan")
    out[f"{prefix}n_no_condorcet"] = len(cyc)
    # joint table winner status x cycle presence (q0039); counts over prompts
    for w in ("strict", "weak_only", "none"):
        for c in (True, False):
            out[f"{prefix}joint_{w}_{'cycle' if c else 'nocycle'}"] = int(sum(r["winner_status"] == w and r["has_cycle"] == c
                                                                            for r in rows))
    out[f"{prefix}n_lower_cycle"] = int(sum(r["lower_cycle"] for r in rows))
    out[f"{prefix}n_triangle"] = int(sum(r["n_triads"] > 0 for r in rows))
    out[f"{prefix}n_4cycle"] = int(sum(r["has_4cycle"] for r in rows))
    out[f"{prefix}n_4cycle_no_triangle"] = int(sum(r["has_4cycle"] and r["n_triads"] == 0 for r in rows))
    for k in ("cw_not_top_meanscore", "borda_not_top_meanscore"):
        v = [r[k] for r in rows if k in r]
        if v:
            out[f"{prefix}share_{k}"] = float(np.mean(v))
    return out


def variant_rows(kept, cols_idx, kind="hard", extra_overall=False):
    rows = []
    for p in kept:
        R = p["Rc"][:, cols_idx]
        D = comparisons(R) if kind == "hard" else soft_comparisons(R)
        if extra_overall:
            ov = p["ovc"]
            if not np.isfinite(ov).all():
                continue
            D = np.concatenate([D, comparisons(ov[:, None])], 0)
        P = D.mean(0)
        rows.append(dict(prompt_stats(P, p["fgc"]), id=p["id"], source=p["source"]))
    return rows


def dirichlet_stats(kept, n_draws=N_DIR, seed=0):
    """Share of (prompt, weight draw) with no weak Condorcet winner / a strict cycle; weights ~ Dirichlet(1)."""
    rng = np.random.default_rng(seed)
    by_n = {}
    for p in kept:
        by_n.setdefault(len(p["Rc"]), []).append(comparisons(p["Rc"]))
    per_prompt_nc, per_prompt_cy = [], []
    joint = {f"dir_joint_{w}_{c}": 0 for w in ("strict", "weak_only", "none") for c in ("cycle", "nocycle")}
    for n, Ds in sorted(by_n.items()):
        Ds = np.stack(Ds).astype(np.float32)  # (Np, k, n, n)
        k = Ds.shape[1]
        for s in range(0, len(Ds), 256):
            D = Ds[s:s + 256]
            W = rng.dirichlet(np.ones(k), size=(len(D), n_draws)).astype(np.float32)
            P = np.einsum("pdk,pkij->pdij", W, D)
            S = P > 0.5 + 1e-6
            idx = np.arange(n)
            S[..., idx, idx] = False
            nc = S.any(-2).all(-1)
            M = S.astype(np.float32)
            Mk = M.copy()
            cyc = np.zeros(nc.shape, bool)
            for _ in range(n):
                cyc |= np.trace(Mk, axis1=-2, axis2=-1) > 0
                Mk = np.minimum(Mk @ M, 1.0)
            per_prompt_nc.append(nc.mean(1))
            per_prompt_cy.append(cyc.mean(1))
            offd = ~np.eye(n, dtype=bool)
            strict_w = (S | ~offd).all(-1).any(-1)
            for w, msk in (("strict", strict_w), ("weak_only", ~strict_w & ~nc), ("none", nc)):
                joint[f"dir_joint_{w}_cycle"] += int((msk & cyc).sum())
                joint[f"dir_joint_{w}_nocycle"] += int((msk & ~cyc).sum())
    nc = np.concatenate(per_prompt_nc) if per_prompt_nc else np.zeros(0)
    cy = np.concatenate(per_prompt_cy) if per_prompt_cy else np.zeros(0)
    if len(nc) == 0:
        return {}
    return dict(dir_share_no_condorcet=float(nc.mean()), dir_share_cycle=float(cy.mean()),
                dir_share_prompts_any_draw_no_condorcet=float((nc > 0).mean()),
                dir_share_prompts_majority_draws_no_condorcet=float((nc > 0.5).mean()),
                dir_q99_prompt_no_condorcet=float(np.quantile(nc, 0.99)), dir_draws=int(n_draws), dir_prompts=int(len(nc)),
                **joint)


def dirichlet_cyclic(kept, n_draws=N_DIR, seed=0, top=200, order="kappa"):
    """Per prompt, the Dirichlet(1) weight draw (same stream as dirichlet_stats) with no weak Condorcet winner and the
    largest kappa_lin; prompts ordered by that kappa. Returns class-like dicts (one per prompt)."""
    rng = np.random.default_rng(seed)
    by_n = {}
    for p in kept:
        by_n.setdefault(len(p["Rc"]), []).append(p)
    best = []
    for n, ps in sorted(by_n.items()):
        Ds = np.stack([comparisons(p["Rc"]) for p in ps]).astype(np.float32)
        k = Ds.shape[1]
        for s in range(0, len(Ds), 256):
            D = Ds[s:s + 256]
            W = rng.dirichlet(np.ones(k), size=(len(D), n_draws)).astype(np.float32)
            P = np.einsum("pdk,pkij->pdij", W, D)
            S = P > 0.5 + 1e-6
            idx = np.arange(n)
            S[..., idx, idx] = False
            nc = S.any(-2).all(-1)
            if not nc.any():
                continue
            Y = P - 0.5
            sm = Y.mean(-1)
            num = ((Y - (sm[..., :, None] - sm[..., None, :])) ** 2).sum((-1, -2))
            kap = np.where(nc, num / np.maximum((Y ** 2).sum((-1, -2)), 1e-30), -1.0)
            for q in np.flatnonzero(nc.any(1)):
                d = int(np.argmax(kap[q]))
                best.append(dict(n=n, count=1, ids=[ps[s + q]["id"]], kappa_lin=float(kap[q, d]),
                                 weights=W[q, d].astype(float).tolist(), P=P[q, d].astype(float),
                                 draws_no_condorcet=int(nc[q].sum())))
    best.sort(key=lambda c: (-c["kappa_lin"], c["ids"][0]))
    if order == "random":  # seeded sample of all Dirichlet-cyclic prompts, not only the most cyclic
        best = [best[i] for i in np.random.default_rng(seed + 1).permutation(len(best))]
    for r, c in enumerate(best[:top]):
        c["rank"] = r
    return best[:top]


# ---------------------------------------------------------------------------------------------- matrix classes
def canonical(P):
    n = len(P)
    best = None
    for perm in itertools.permutations(range(n)):
        q = np.round(P[np.ix_(perm, perm)], 9)
        key = tuple(q.ravel().tolist())
        if best is None or key < best[0]:
            best = (key, perm)
    return best[0]


def cyclic_classes(kept, cols_idx, mode="top", seed=0):
    """mode top: no weak Condorcet winner (ordered by alternating frequency / kappa_lin). mode lower: a weak winner exists
    but the strict-majority digraph has a cycle below it (seeded random order)."""
    classes = {}
    for p in kept:
        P = comparisons(p["Rc"][:, cols_idx]).mean(0)
        S = strict_graph(P)
        top = bool(S.any(0).all())
        if mode == "top" and not top:
            continue
        if mode == "lower" and (top or not has_cycle(S)):
            continue
        key = (len(P), canonical(P))
        c = classes.setdefault(key, dict(n=len(P), count=0, ids=[], kappa_lin=kappa(P - 0.5)))
        c["count"] += 1
        if len(c["ids"]) < 5:
            c["ids"].append(p["id"])
    keys = sorted(classes)
    if mode == "lower":
        perm = np.random.default_rng(seed).permutation(len(keys))
        return [dict(classes[keys[i]], rank=r, P=np.array(keys[i][1], float).reshape(keys[i][0], keys[i][0]))
                for r, i in enumerate(perm)]
    by_freq = sorted(keys, key=lambda k: (-classes[k]["count"], k))
    by_kap = sorted(keys, key=lambda k: (-classes[k]["kappa_lin"], -classes[k]["count"], k))
    order, seen = [], set()
    for a, b in itertools.zip_longest(by_freq, by_kap):
        for k in (a, b):
            if k is not None and k not in seen:
                seen.add(k)
                order.append(k)
    out = []
    for r, k in enumerate(order):
        n = k[0]
        out.append(dict(classes[k], rank=r, P=np.array(k[1], float).reshape(n, n)))
    return out


# ---------------------------------------------------------------------------------------------- dynamics
class MixModel(dyn.Model):
    """Sampling mixture mu = (1 - lam) nu + lam p (nu uniform), problem.md section 2; lam = 1 is dyn.Model."""

    def __init__(self, P, lam):
        super().__init__(P)
        self.lam = float(lam)
        self.nu = np.full(self.n, 1.0 / self.n)

    def mu(self, p):
        return (1 - self.lam) * self.nu + self.lam * p

    def M(self, kind, p):
        if kind == "ipo":
            return self.A @ self.mu(p)
        return super().M("dpo", self.mu(p))

    def DM(self, kind, p):
        if kind == "ipo":
            return self.lam * self.A
        mu = self.mu(p)
        r = self.M("dpo", p)
        return self.lam * dyn.dr_star(self.P, mu, r)

    def _HK(self, p, r):
        P, mu = self.P, self.mu(p)
        S = expit(r[:, None] - r[None, :])
        Wm = S * (1 - S)
        np.fill_diagonal(Wm, 0)
        H = np.diag(mu * (Wm @ mu)) - mu[:, None] * Wm * mu[None, :]
        m = (S - P) @ mu
        Gx = (np.diag(m) + mu[:, None] * (S - P)) @ (self.lam * dyn.jsm(p))
        return H, Gx, S

    def jac_two_timescale(self, alpha, tau, p, r):
        H, K, _ = self._HK(p, r)
        V, k = self.V, self.n - 1
        J = np.zeros((2 * k, 2 * k))
        J[:k, :k] = -alpha * V.T @ H @ V
        J[:k, k:] = -alpha * V.T @ K @ V
        J[k:, :k] = np.eye(k) / tau
        J[k:, k:] = -np.eye(k)
        return J, H, K

    def tt_field(self, alpha, tau):
        P, n, logrho = self.P, self.n, self.logrho

        def f(t, z):
            r, x = z[:n], z[n:]
            p = softmax(x)
            mu = self.mu(p)
            S = expit(r[:, None] - r[None, :])
            g = mu * ((S - P) @ mu)
            y = logrho + r / tau
            return np.concatenate([-alpha * g, (y - y.mean()) - x])

        def jac(t, z):
            r, x = z[:n], z[n:]
            p = softmax(x)
            H, Gx, _ = self._HK(p, r)
            J = np.zeros((2 * n, 2 * n))
            J[:n, :n] = -alpha * H
            J[:n, n:] = -alpha * Gx
            J[n:, :n] = (np.eye(n) - 1.0 / n) / tau
            J[n:, n:] = -np.eye(n)
            return J

        return f, jac


_ORIG_IC = dyn.integrate_chunks


def _init_pool(P, budget, lam, chunks=100):
    R3._G["m"] = dyn.Model(P) if lam >= 1 else MixModel(P, lam)
    R3._G["budget"] = budget
    if chunks != 100:  # finer chunks only make the per-trajectory wall budget bite sooner; labels use the same tail rule
        import functools
        dyn.integrate_chunks = functools.partial(_ORIG_IC, n_chunks=chunks)


def tasks_tt_only(m, sol, taus):
    tasks = []
    for tau in taus:
        xd, _, _ = sol.get("dpo", tau)
        pd = softmax(xd)
        r = m.M("dpo", pd)
        for a in R3.ALPHAS:
            J, _, _ = m.jac_two_timescale(a, tau, pd, r)
            re = float(np.linalg.eigvals(J).real.max())
            for st in ("small", "large"):
                tasks.append(dict(kind="tt", tau=float(tau), alpha=float(a), start=st, re_lam=re, x_star=xd.tolist()))
    tasks.sort(key=lambda t: -1.0 / max(abs(t["re_lam"]), 1e-12))
    return tasks


def run_dynamics(P, tag, procs, budget, frac0, frac1, lams=(1.0, 0.5), chunks=100):
    """n11 pipeline on one matrix at lambda = 1 (all kinds) and lambda = 1/2 (two-timescale). Returns cells, summaries."""
    P, n_clip = R3.finish_P(P)
    names = [f"y{i}" for i in range(len(P))]
    cells_all, out = [], {}
    for li, lam in enumerate(lams):
        m = dyn.Model(P) if lam >= 1 else MixModel(P, lam)
        sol = R3.Solver(m)
        rows, summ, extra = R3.analysis(m, names, P, sol)
        ltag = f"{tag}_lam{lam:g}"
        R3.write_csv(os.path.join(RUN, f"fixed_points_{ltag}.csv"), rows)
        fd = R3.jac_fd_check(m, sol, float(R3.TAUS[0]), 4.0 * m.n)
        tasks = R3.build_tasks(m, sol, R3.TAUS) if lam >= 1 else tasks_tt_only(m, sol, R3.TAUS)
        log(f"{ltag}: tau_critical {summ['tau_critical']:.4g} refined {summ['tau_critical_refined']:.4g}; "
            f"{len(tasks)} trajectories; jac fd err {fd:.2e}")
        cells = []
        with mp.get_context("fork").Pool(procs, initializer=_init_pool, initargs=(P, budget, lam, chunks)) as pool:
            for k, c in enumerate(pool.imap_unordered(R3.run_task, tasks)):
                c.pop("x_star", None)
                c["lam"] = lam
                c["matrix"] = tag
                cells.append(c)
                if (k + 1) % max(1, len(tasks) // 10) == 0:
                    f = frac0 + (frac1 - frac0) * (li + (k + 1) / len(tasks)) / len(lams)
                    progress(f, label_agreement=R3.agreement(cells, "small")[0], matrix=tag, lam=lam, done=k + 1)
        cells.sort(key=lambda c: (c["kind"], c["tau"], c.get("alpha") or 0, c.get("b") or 0, c["start"]))
        R3.write_csv(os.path.join(RUN, f"cells_{ltag}.csv"), cells)
        if lam >= 1:
            try:
                R3.figure(os.path.join(RUN, f"phase_{tag}"), tag, summ, rows, cells)
            except Exception as e:  # noqa: BLE001
                log(f"figure failed: {e!r}")
        r0 = rows[0]
        out[lam] = dict(summ={k: v for k, v in summ.items() if not isinstance(v, list)}, r0=r0, fd=fd,
                        dpo_fail=int(sum(not r["dpo_ok"] for r in rows)), ipo_fail=int(sum(not r["ipo_ok"] for r in rows)),
                        t4b_viol=int(sum(r["t4b_violation"] for r in rows)),
                        agreement=R3.agreement(cells, "small"), errors=sum(c["label"] == "error" for c in cells))
        cells_all += cells
    out["n_clipped_pairs"] = n_clip
    return cells_all, out


def full_variants(kept, dname, idx_main, names, all_cols):
    variants = {}
    for j in idx_main:
        loo = [c for c in idx_main if c != j]
        variants[f"drop_{names[j]}"] = summarize(variant_rows(kept, loo))
    variants["soft"] = summarize(variant_rows(kept, idx_main, kind="soft"))
    if dname == "ultrafeedback":
        variants["plus_overall"] = summarize(variant_rows(kept, idx_main, extra_overall=True))
    if dname == "helpsteer":
        variants["all5"] = summarize(variant_rows(kept, list(range(len(all_cols)))))
    progress(0.2, **{f"{dname}_{k}_share_no_condorcet": v.get("share_no_condorcet") for k, v in variants.items()})
    variants["dirichlet"] = dirichlet_stats(kept)
    log(f"{dname} dirichlet:", json.dumps(variants["dirichlet"]))
    if dname == "control":
        # all-tie prompts give P = 1/2 for every weight: exclude them from the planted Dirichlet check
        par = [p for p in kept if p["source"] == "paradox"]
        variants["dirichlet_paradox"] = dirichlet_stats(par)
    if dname == "helpsteer":
        try:
            p2, m2 = load_helpsteer("helpsteer2")
            k2, c2 = clean(p2, list(range(5)))
            variants["helpsteer2_info"] = dict(c2, n_resp_hist=m2["n_resp_hist"])
            if len(k2) >= 30:
                variants["helpsteer2_equal"] = summarize(variant_rows(k2, [0, 1, 2]))
                variants["helpsteer2_all5"] = summarize(variant_rows(k2, [0, 1, 2, 3, 4]))
                variants["helpsteer2_dirichlet"] = dirichlet_stats(k2)
        except Exception as e:  # noqa: BLE001
            log(f"helpsteer2 failed: {e!r}")
            variants["helpsteer2_error"] = repr(e)
    progress(0.3, dir_share_no_condorcet=variants["dirichlet"].get("dir_share_no_condorcet"))
    return variants


# ---------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ultrafeedback", choices=["ultrafeedback", "helpsteer"])
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--full-stats", action="store_true")
    ap.add_argument("--dyn-ranks", default="", help="comma list of cyclic-class ranks to run the dynamics on")
    ap.add_argument("--budget-s", type=float, default=40.0)
    ap.add_argument("--class-variant", default="equal",
                    help="matrices for the dynamics: equal | drop:<aspect> | plus_overall | dirichlet")
    ap.add_argument("--extra-helpsteer", action="store_true", help="also compute the HelpSteer / HelpSteer2 variants")
    ap.add_argument("--lams", default="1,0.5", help="sampling-mixture lambdas for the dynamics (shard by lambda)")
    ap.add_argument("--chunks", type=int, default=100, help="integration chunks per trajectory (budget check granularity)")
    ap.add_argument("--procs", type=int, default=0)
    args = ap.parse_args()
    procs = args.procs or len(os.sched_getaffinity(0))
    ranks = [int(k) for k in args.dyn_ranks.split(",") if k.strip() != ""]
    lams = tuple(float(x) for x in args.lams.split(","))

    if args.control:
        prompts, meta = synthetic_control()
        dname, main_cols, all_cols = "control", [0, 1, 2], [0, 1, 2]
    elif args.dataset == "ultrafeedback":
        prompts, meta = load_ultrafeedback()
        dname, main_cols, all_cols = "ultrafeedback", [0, 1, 2, 3], [0, 1, 2, 3]
    else:
        prompts, meta = load_helpsteer("helpsteer")
        dname, main_cols, all_cols = "helpsteer", [0, 1, 2], [0, 1, 2, 3, 4]
    if len(prompts) < (300 if args.control else 1000):
        log(f"only {len(prompts)} prompts loaded: not a result")
        sys.exit(2)
    kept, cinfo = clean(prompts, all_cols)
    log(f"{dname}: kept {cinfo}")
    if len(kept) < (300 if args.control else 500):
        log("too few usable prompts: not a result")
        sys.exit(2)
    idx_main = list(range(len(main_cols)))  # Rc holds all_cols; the main voters are its first columns
    names = [meta["aspects"][c] for c in all_cols]

    rows = variant_rows(kept, idx_main)
    primary = summarize(rows)
    log("primary (equal weights):", json.dumps(primary))
    R3.write_csv(os.path.join(RUN, f"prompts_{dname}_equal.csv"), rows)
    by_n = {}
    for r in rows:
        by_n.setdefault(r["n"], []).append(r)
    by_src = {}
    for r in rows:
        by_src.setdefault(r["source"], []).append(r)
    variants = {"equal": primary}
    variants.update({f"equal_n{n}": summarize(v) for n, v in sorted(by_n.items())})
    variants.update({f"equal_src_{s}": summarize(v) for s, v in sorted(by_src.items())})
    progress(0.1, share_no_condorcet=primary["share_no_condorcet"])

    if args.full_stats:
        variants.update(full_variants(kept, dname, idx_main, names, all_cols))
    with open(os.path.join(RUN, f"variants_{dname}.json"), "w") as f:
        json.dump(variants, f, indent=1, default=float)

    extra = {}
    if args.extra_helpsteer:
        hp, hmeta = load_helpsteer("helpsteer")
        hk, hc = clean(hp, [0, 1, 2, 3, 4])
        hrows = variant_rows(hk, [0, 1, 2])
        hv = {"equal": summarize(hrows), "clean": hc}
        hv.update(full_variants(hk, "helpsteer", [0, 1, 2], HS_ATTR, [0, 1, 2, 3, 4]))
        with open(os.path.join(RUN, "variants_helpsteer.json"), "w") as f:
            json.dump(hv, f, indent=1, default=float)
        R3.write_csv(os.path.join(RUN, "prompts_helpsteer_equal.csv"), hrows)
        for k, v in hv.items():
            if isinstance(v, dict) and "share_no_condorcet" in v:
                extra[f"hs_{k}_share_no_condorcet"] = v["share_no_condorcet"]
                extra[f"hs_{k}_share_has_cycle"] = v["share_has_cycle"]
            if isinstance(v, dict) and "dir_share_no_condorcet" in v:
                extra[f"hs_{k}_dir_share_no_condorcet"] = v["dir_share_no_condorcet"]
        extra["hs_share_borda_outside_ml"] = hv["equal"]["share_borda_outside_ml"]
        extra["hs_prompts"] = hv["equal"]["prompts"]

    cv = args.class_variant
    if cv == "equal":
        classes = cyclic_classes(kept, idx_main)
    elif cv == "lower:equal":
        classes = cyclic_classes(kept, idx_main, mode="lower")
    elif cv == "lower:plus_overall":
        k5 = [dict(p, Rc=np.concatenate([p["Rc"], p["ovc"][:, None]], 1)) for p in kept if np.isfinite(p["ovc"]).all()]
        classes = cyclic_classes(k5, idx_main + [len(all_cols)], mode="lower")
    elif cv == "dirichlet_random":
        classes = dirichlet_cyclic(kept, top=100000, order="random")
    elif cv.startswith("drop:"):
        j = names.index(cv.split(":", 1)[1])
        classes = cyclic_classes(kept, [c for c in idx_main if c != j])
    elif cv == "plus_overall":
        k5 = [dict(p, Rc=np.concatenate([p["Rc"], p["ovc"][:, None]], 1)) for p in kept if np.isfinite(p["ovc"]).all()]
        classes = cyclic_classes(k5, idx_main + [len(all_cols)])
    elif cv == "dirichlet":
        classes = dirichlet_cyclic(kept)
    else:
        raise SystemExit(f"unknown --class-variant {cv}")
    log(f"{len(classes)} cyclic classes for variant {cv} (no weak Condorcet winner, up to relabelling; "
        f"equal-weight prompts without one: {primary['n_no_condorcet']})")
    with open(os.path.join(RUN, f"cyclic_classes_{dname}_{cv.replace(':', '-')}.json"), "w") as f:
        json.dump([dict({k: v for k, v in c.items() if k != "P"}, P=c["P"].tolist()) for c in classes[:500]], f,
                  default=float)

    control = {}
    if dname == "control":
        par_rows = [r for r in rows if r["source"] == "paradox"]
        tra_rows = [r for r in rows if r["source"] == "transitive"]
        tie_rows = [r for r in rows if r["source"] == "tie"]
        ok_par = all(r["n_triads"] == 1 and r["no_condorcet"] and r["has_cycle"] for r in par_rows)
        ok_tra = all(r["n_triads"] == 0 and not r["has_cycle"] and not r["no_condorcet"] for r in tra_rows)
        ok_tie = all(r["n_triads"] == 0 and not r["has_cycle"] and not r["no_condorcet"] for r in tie_rows)
        control = dict(control_cycles=int(par_rows[0]["n_triads"]) if (ok_par and ok_tra and ok_tie) else -1,
                       control_paradox_ok=ok_par, control_transitive_ok=ok_tra, control_tie_ok=ok_tie,
                       control_paradox_kappa_lin=par_rows[0]["kappa_lin"], control_n_classes=len(classes))
        if args.full_stats:
            control["control_dirichlet_paradox_cycle_share"] = variants["dirichlet_paradox"]["dir_share_cycle"]
            control["control_dirichlet_expected"] = 0.25
        log("control:", json.dumps(control))

    missing = [k for k in ranks if k >= len(classes)]
    if missing:
        log(f"ranks {missing} requested but only {len(classes)} cyclic classes exist for variant {cv}; skipping them")
        ranks = [k for k in ranks if k < len(classes)]
        if not ranks:
            log("no requested rank exists: not a result")
            sys.exit(4)

    dyn_out, cells = [], []
    for j, k in enumerate(ranks):
        c = classes[k]
        tag = f"{dname}-{cv.replace(':', '-')}-rank{k}"
        log(f"dynamics {tag}: n={c['n']} count={c['count']} kappa_lin={c['kappa_lin']:.4f} P=\n{np.round(c['P'], 4)}")
        f0 = 0.3 + 0.7 * j / len(ranks)
        f1 = 0.3 + 0.7 * (j + 1) / len(ranks)
        cc, o = run_dynamics(c["P"], tag, procs, args.budget_s, f0, f1, lams, args.chunks)
        cells += cc
        d = dict(rank=k, variant=cv, n=c["n"], count=c["count"], kappa_lin=c["kappa_lin"], example_ids=c["ids"],
                 P=c["P"].tolist(), weights=c.get("weights"))
        for lam in lams:
            oo = o[lam]
            a = oo["agreement"]
            d[f"lam{lam:g}"] = dict(label_agreement=a[0], lower=a[1], upper=a[2], nonslow=a[3], slow=a[4],
                                     errors=oo["errors"], fd=oo["fd"], dpo_fail=oo["dpo_fail"], ipo_fail=oo["ipo_fail"],
                                     t4b_violations=oo["t4b_viol"], **oo["summ"],
                                     **{k2: oo["r0"][k2] for k2 in ("l1_dpo_ml", "l1_ipo_ml", "l1_borda_ml", "l1_dpo_ipo",
                                                                     "E0_dpo", "Etau_dpo", "E0_ml", "E0_borda",
                                                                     "ranks_changed_borda_dpo", "kendall_borda_dpo",
                                                                     "min_p_dpo")})
        d["n_clipped_pairs"] = o["n_clipped_pairs"]
        dyn_out.append(d)
    with open(os.path.join(RUN, f"dynamics_{dname}.json"), "w") as f:
        json.dump(dyn_out, f, indent=1, default=float)

    metrics = dict(share_no_condorcet=primary["share_no_condorcet"],
                   share_no_strict_condorcet=primary["share_no_strict_condorcet"],
                   share_has_cycle=primary["share_has_cycle"], share_any_triad=primary["share_any_triad"],
                   share_borda_outside_ml=primary["share_borda_outside_ml"], l1_borda_ml_mean=primary["l1_borda_ml_mean"],
                   l1_borda_ml_mean_cyclic=primary["l1_borda_ml_mean_cyclic"], kappa_lin_mean=primary["kappa_lin_mean"],
                   kappa_logit_mean=primary["kappa_logit_mean"], prompts=primary["prompts"],
                   n_no_condorcet=primary["n_no_condorcet"], n_cyclic_classes=len(classes))
    for k in ("share_cw_not_top_meanscore", "share_borda_not_top_meanscore"):
        if k in primary:
            metrics[k] = primary[k]
    if args.full_stats:
        for k, v in variants.items():
            if isinstance(v, dict) and "share_no_condorcet" in v and not k.startswith("equal"):
                metrics[f"{k}_share_no_condorcet"] = v["share_no_condorcet"]
        metrics.update({k: v for k, v in variants["dirichlet"].items()})
    metrics.update(control)
    metrics.update(extra)
    state = dict(cyclic_share_kappa=primary["kappa_lin_mean"])
    if ranks:
        la = R3.agreement(cells, "small")
        lal = R3.agreement(cells, "large")
        metrics.update(label_agreement=la[0], label_agreement_lower=la[1], label_agreement_upper=la[2],
                       cells_small_nonslow=la[3], cells_small_slow=la[4], label_agreement_large=lal[0],
                       label_agreement_lam1=R3.agreement([c for c in cells if c["lam"] == 1.0], "small")[0],
                       label_agreement_lam05=R3.agreement([c for c in cells if c["lam"] == 0.5], "small")[0],
                       label_agreement_tt=R3.agreement(cells, "small", {"tt"})[0],
                       label_agreement_avg=R3.agreement(cells, "small", {"avg_ipo", "avg_dpo"})[0],
                       label_agreement_damped=R3.agreement(cells, "small", {"damped_ipo", "damped_dpo"})[0],
                       task_errors=sum(c["label"] == "error" for c in cells),
                       tt_unstable_cells=sum(c["kind"] == "tt" and c["re_lam"] > 0 for c in cells),
                       dyn_kappa_lin=dyn_out[0]["kappa_lin"], dyn_class_count=dyn_out[0]["count"],
                       jac_fd_rel_err=max(d[f"lam{l:g}"]["fd"] for d in dyn_out for l in lams),
                       t4b_violations=sum(d[f"lam{l:g}"]["t4b_violations"] for d in dyn_out for l in lams))
        for l in lams:
            sfx = "" if l == 1.0 else f"_lam{str(l).replace('.', '')}"
            d0 = dyn_out[0][f"lam{l:g}"]
            metrics.update({f"tau_critical{sfx}": d0["tau_critical"], f"tau_critical_refined{sfx}": d0["tau_critical_refined"],
                            f"ml_support{sfx}": d0["ml_support"], f"l1_dpo_ml{sfx}": d0["l1_dpo_ml"],
                            f"l1_borda_ml{sfx}": d0["l1_borda_ml"]})
        if dname == "control" and "tau_critical_refined" in metrics:
            metrics["control_tau_critical_formula"] = TF_FORMULA_N3
            metrics["control_tau_critical_err"] = abs(metrics["tau_critical_refined"] - TF_FORMULA_N3)
        tt = [c for c in cells if c["kind"] == "tt" and c["label"] != "error"]
        amps = [c["oscillation_amplitude"] for c in tt if np.isfinite(c["oscillation_amplitude"])]
        dl = dyn_out[0][f"lam{lams[0]:g}"]
        state.update(exploitability_E0=dl["E0_dpo"], regularized_gap_Etau=dl["Etau_dpo"],
                     max_real_eigenvalue=float(max(c["re_lam"] for c in tt)) if tt else float("nan"),
                     oscillation_amplitude=float(max(amps)) if amps else 0.0)
    wall_h = (time.time() - T0) / 3600
    chips = float(os.environ.get("LOOP_CHIPS", "0") or 0) or max(1.0, procs / 8)
    res = dict(metrics=metrics, state=state, cost=wall_h * chips, info=dict(meta, clean=cinfo, dataset=dname, dyn_ranks=args.dyn_ranks), tracking_url="")
    with open(os.path.join(RUN, "result.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    progress(1.0, share_no_condorcet=metrics["share_no_condorcet"], label_agreement=metrics.get("label_agreement"))
    log("result", json.dumps(metrics, default=float))
    if ranks:
        if not np.isfinite(metrics["label_agreement"]):
            sys.exit(3)
        if metrics["task_errors"] > 0.05 * len(cells):
            sys.exit(2)
    if dname == "control" and control.get("control_cycles") != 1:
        sys.exit(5)


if __name__ == "__main__":
    main()
