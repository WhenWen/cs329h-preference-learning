"""Block 11 (R3, node n11): fixed points, phase-diagram placement and dynamics on an estimated preference matrix.

    python -m sim.r3.run_r3 --matrix main --tau-index 0          # Arena main matrix (n09 recipe), tau = 1e-3
    python -m sim.r3.run_r3 --matrix imputed --tau-index all
    python -m sim.r3.run_r3 --matrix stratum:code --tau-index all
    python -m sim.r3.run_r3 --matrix f1:3:0.2 --tau-index all     # control: balanced F1, T4(c) edges known

Every arm (whatever its tau subset) computes, for its matrix:
  * Borda ranking (win rate against uniform), Borda policy softmax(log rho + r*(uniform)/tau) (off-policy DPO),
    maximal lottery (LP), IPO and DPO on-policy fixed points at tau in logspace(-3, 0, 13); l1 distances, Kendall
    rank distances, E_0, E_tau; DPO(tau) vs IPO(tau/4) (T2c).
  * Two-timescale Jacobian (T4a) at the DPO fixed point over alpha (dense) x tau (13-grid and fine grid
    logspace(-4, 0, 41)); tau_critical = largest grid tau with an unstable alpha window; tau_critical_refined by
    bisection; beta_max/(n tau) of the cyclic part of A; T4(b) certificate check.
Then, for the arm's own taus, trajectories (C3 starts, C4 labels):
  * on-policy two-timescale flow over alpha = logspace(-2, 4, 25), small (1e-3) and size-1 starts;
  * averaged IPO and DPO flows (T5);
  * damped on-policy IPO and DPO maps, b in {.01, .1, .5} (T3 analogue).
label_agreement = share of non-slow small-start cells whose label equals the Jacobian's (converged iff stable).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402
from scipy.special import softmax  # noqa: E402
from scipy.stats import kendalltau  # noqa: E402

from sim.r3 import dyn  # noqa: E402

RUN = os.environ.get("LOOP_RUN_DIR", "runs_local/r3")
os.makedirs(RUN, exist_ok=True)
T0 = time.time()
TAUS = np.logspace(-3, 0, 13)
ALPHAS = np.logspace(-2, 4, 25)
ALPHA_DENSE = np.logspace(-3, 6, 271)
TAU_FINE = np.logspace(-4, 0, 41)
BS = [0.01, 0.1, 0.5]
CLIP = 1e-3
CAP_T = 1e6


def _flag(v, name):
    if name not in v.columns:
        raise KeyError(f"column {name} missing; have {[c for c in v.columns][:60]}")
    return v[name].fillna(False).astype(bool)


STRATA = {
    "code": lambda v: _flag(v, "is_code"),
    "math": lambda v: _flag(v, "cat:math_v0.1.math"),
    "creative": lambda v: _flag(v, "cat:creative_writing_v0.1.creative_writing"),
    "instr": lambda v: _flag(v, "cat:if_v0.1.if"),
    "hard": lambda v: v[[c for c in v.columns if c.startswith("cat:criteria_v0.1.")]].fillna(False).astype(bool).sum(1) >= 6,
    "english": lambda v: v["language"].astype(str).str.lower().isin(["en", "english"]),
    "nonenglish": lambda v: ~v["language"].astype(str).str.lower().isin(["en", "english", "none", "nan", "unknown"]),
}


def log(*a):
    print(f"[{time.time() - T0:8.1f}s]", *a, flush=True)


def progress(frac, **m):
    with open(os.path.join(RUN, "progress.jsonl"), "a") as f:
        f.write(json.dumps({"fraction": round(float(frac), 4), "metrics": m}) + "\n")
    log(f"progress {frac:.3f}", m)


# ---------------------------------------------------------------------------------------------- matrices
def load_votes_retry(name, tries=5):
    from real.arena import load_votes
    for k in range(tries):
        try:
            return load_votes(name)
        except Exception as e:  # noqa: BLE001
            log(f"load_votes failed ({e!r}); retry {k}")
            if k == tries - 1:
                raise
            time.sleep(20 * 2 ** k)


def finish_P(P):
    P = np.asarray(P, float)
    n = len(P)
    n_clip = int(((P < CLIP) | (P > 1 - CLIP))[np.triu_indices(n, 1)].sum())
    U = np.clip(np.triu(P, 1), CLIP, 1 - CLIP)
    P = np.triu(U, 1) + np.tril(1 - U.T, -1)
    np.fill_diagonal(P, 0.5)
    return P, n_clip


def get_matrix(spec, dataset):
    info = {"spec": spec}
    if spec.startswith("f1:"):
        _, n, c = spec.split(":")
        n, c = int(n), float(c)
        P = np.full((n, n), 0.5)
        for i in range(n):
            for d in range(1, n):
                P[i, (i + d) % n] = 0.5 + c if d <= (n - 1) // 2 else 0.5 - c
        models = [f"r{i}" for i in range(n)]
        info.update(n=n, c=c, source="F1 balanced cyclic tournament")
        P, nc = finish_P(P)
        info["n_clipped_pairs"] = nc
        return models, P, None, info
    from real.arena import build, counts
    votes = load_votes_retry(dataset)
    info.update(dataset=votes.attrs.get("dataset"), votes_raw=int(votes.attrs.get("n_raw", -1)), votes=len(votes))
    log(f"votes {len(votes)} ({info['dataset']})")
    if spec.startswith("stratum:"):
        name = spec.split(":", 1)[1]
        mask = np.asarray(STRATA[name](votes), bool)
        votes = votes[mask].reset_index(drop=True)
        info["stratum_votes"] = int(mask.sum())
        log(f"stratum {name}: {mask.sum()} votes")
        if len(votes) == 0:
            raise RuntimeError(f"stratum {name} has no votes (columns: {list(votes.columns)[:40]})")
    # Frozen recipe: pairs need >= 50 battles. Strata are smaller (r0607: math has 10892 votes and no pair of
    # models reaches 50 battles, so the clique is a single model); for strata only, relax to the largest
    # threshold in (50, 30, 20, 10) whose complete set has >= 6 models, and record it.
    ladder = (50, 30, 20, 10) if spec.startswith("stratum:") else (50,)
    for mb in ladder:
        M = build(votes, min_battles=mb)
        if len(M["models"]) >= 6:
            break
        log(f"min_battles {mb}: only {len(M['models'])} models")
    info["min_battles"] = mb
    info["n09_hash"] = M["hash"]
    if spec == "imputed":
        import networkx as nx
        Na = M["N_all"]
        G = nx.Graph()
        G.add_nodes_from(range(len(Na)))
        G.add_edges_from(zip(*np.nonzero(np.triu(Na > 0, 1))))
        comp = sorted(max(nx.connected_components(G), key=len))
        models = [M["all_models"][i] for i in comp]
        P = M["P_side"][np.ix_(comp, comp)]
        N = Na[np.ix_(comp, comp)]
        info["imputed_pair_share"] = float((N < 50)[np.triu_indices(len(comp), 1)].mean())
    else:
        models, P, N = M["models"], M["P"], M["N"]
    P, nc = finish_P(P)
    n = len(models)
    info.update(n=n, n_clipped_pairs=nc, battles_in_matrix=int(np.triu(N, 1).sum()),
                min_pair_battles=int(N[np.triu_indices(n, 1)].min()) if n > 1 else 0)
    if n < 3:
        raise RuntimeError(f"matrix {spec} has only {n} models")
    return models, P, N, info


def phash(models, P):
    h = hashlib.sha256()
    h.update("\n".join(models).encode())
    h.update(np.round(P, 8).tobytes())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------------------------- analysis
def kendall(a, b):
    t = kendalltau(a, b).statistic
    return float(t) if np.isfinite(t) else float("nan")


def ranks_changed(a, b):
    ra = np.argsort(np.argsort(-np.asarray(a), kind="stable"), kind="stable")
    rb = np.argsort(np.argsort(-np.asarray(b), kind="stable"), kind="stable")
    return int((ra != rb).sum())


class Solver:
    """Fixed points by continuation in tau (from tau = 1 down), with a uniform-start multistart check for DPO."""

    def __init__(self, m):
        self.m = m
        self.cache = {}

    def path(self, kind, taus):
        out = {}
        x = np.zeros(self.m.n)
        for tau in sorted(taus, reverse=True):
            key = (kind, float(tau))
            if key not in self.cache:
                x, err, ok = self.m.fixed_point(kind, tau, x)
                self.cache[key] = (x.copy(), err, ok)
            x = self.cache[key][0]
            out[float(tau)] = self.cache[key]
        return out

    def get(self, kind, tau):
        key = (kind, float(tau))
        if key in self.cache:
            return self.cache[key]
        larger = [k[1] for k in self.cache if k[0] == kind and k[1] > tau]
        best = min(larger) if larger else None
        x0 = self.cache[(kind, best)][0] if best is not None else np.zeros(self.m.n)
        x, err, ok = self.m.fixed_point(kind, tau, x0)
        self.cache[key] = (x.copy(), err, ok)
        return self.cache[key]


REL_TOL = 1e-8  # an eigenvalue counts as unstable only if Re > REL_TOL * max|eig| (round-off guard, see r0577)


def max_re_tt(m, p, r, tau, alphas, with_scale=False):
    out = np.empty(len(alphas))
    sc = np.empty(len(alphas))
    for k, a in enumerate(alphas):
        J, _, _ = m.jac_two_timescale(a, tau, p, r)
        ev = np.linalg.eigvals(J)
        out[k] = ev.real.max()
        sc[k] = np.abs(ev).max()
    return (out, sc) if with_scale else out


def window_strength_tol(m, sol, tau):
    x, _, _ = sol.get("dpo", tau)
    p = softmax(x)
    r = m.M("dpo", p)
    mre, sc = max_re_tt(m, p, r, tau, ALPHA_DENSE, with_scale=True)
    return float((mre - REL_TOL * sc).max())


def tau_edge(m, sol, fine, strength):
    unst = TAU_FINE[fine > 0]
    if len(unst) == 0:
        return 0.0
    lo = float(unst.max())
    k = int(np.where(TAU_FINE == lo)[0][0])
    if k == len(TAU_FINE) - 1:
        return lo
    hi = float(TAU_FINE[k + 1])
    for _ in range(30):
        mid = np.sqrt(lo * hi)
        if strength(m, sol, mid) > 0:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


def window_strength(m, sol, tau):
    x, _, _ = sol.get("dpo", tau)
    p = softmax(x)
    r = m.M("dpo", p)
    return float(max_re_tt(m, p, r, tau, ALPHA_DENSE).max())


def analysis(m, models, P, sol):
    A, n, logrho = m.A, m.n, m.logrho
    borda = P.mean(1)
    ml, ml_val = dyn.maximal_lottery(A)
    r_unif, _ = dyn.r_star(P, np.full(n, 1.0 / n))
    a = A.mean(1)
    Acyc = A - (a[:, None] - a[None, :])
    beta_cyc = float(np.abs(np.linalg.eigvals(Acyc).imag).max())
    beta_A = float(np.abs(np.linalg.eigvals(A).imag).max())
    Y = np.log(P / (1 - P))
    s = Y.mean(1)
    kappa = float(((Y - (s[:, None] - s[None, :])) ** 2).sum() / max((Y ** 2).sum(), 1e-300))
    ipo = sol.path("ipo", list(TAUS) + list(TAUS / 4))
    dpo = sol.path("dpo", TAUS)
    rows = []
    for tau in TAUS:
        xi, ei, oki = ipo[float(tau)]
        xd, ed, okd = dpo[float(tau)]
        xq, _, _ = ipo[float(tau / 4)]
        pi_, pd, pq = softmax(xi), softmax(xd), softmax(xq)
        pb = softmax(logrho + r_unif / tau)
        # DPO multistart: uniform and ML-ish starts
        alt = []
        for x0 in (np.zeros(n), np.log(np.maximum(ml, 1e-12)), 2 * borda / tau):
            xa, ea, oka = m.fixed_point("dpo", tau, x0)
            if oka:
                alt.append(softmax(xa))
        n_dpo_alt = int(sum(np.abs(q - pd).sum() > 1e-6 for q in alt))
        r = m.M("dpo", pd)
        _, H, K = m.jac_two_timescale(1.0, tau, pd, r)
        V = m.V
        lmin_H = float(np.linalg.eigvalsh(V.T @ H @ V).min())
        normK = float(np.linalg.norm(V.T @ K @ V, 2))
        mre, sc = max_re_tt(m, pd, r, tau, ALPHA_DENSE, with_scale=True)
        uns = ALPHA_DENSE[mre > 0]
        uns_tol = ALPHA_DENSE[mre > REL_TOL * sc]
        row = dict(tau=float(tau), ipo_ok=bool(oki), dpo_ok=bool(okd), ipo_err=float(ei), dpo_err=float(ed),
                   dpo_other_fixed_points=n_dpo_alt,
                   l1_dpo_ml=float(np.abs(pd - ml).sum()), l1_ipo_ml=float(np.abs(pi_ - ml).sum()),
                   l1_borda_ml=float(np.abs(pb - ml).sum()), l1_dpo_ipo=float(np.abs(pd - pi_).sum()),
                   l1_dpo_borda=float(np.abs(pd - pb).sum()), l1_ipo_borda=float(np.abs(pi_ - pb).sum()),
                   l1_dpo_ipo_tau4=float(np.abs(pd - pq).sum()),
                   kendall_borda_ipo=kendall(borda, pi_), kendall_borda_dpo=kendall(borda, pd),
                   kendall_borda_ml=kendall(borda, ml), kendall_ipo_dpo=kendall(pi_, pd),
                   ranks_changed_borda_dpo=ranks_changed(borda, pd), ranks_changed_borda_ipo=ranks_changed(borda, pi_),
                   top1_borda=models[int(np.argmax(borda))], top1_ipo=models[int(np.argmax(pi_))],
                   top1_dpo=models[int(np.argmax(pd))], top1_ml=models[int(np.argmax(ml))],
                   E0_borda=dyn.E0(A, pb), E0_ipo=dyn.E0(A, pi_), E0_dpo=dyn.E0(A, pd), E0_ml=dyn.E0(A, ml),
                   Etau_borda=dyn.Etau(A, pb, tau, logrho), Etau_ipo=dyn.Etau(A, pi_, tau, logrho),
                   Etau_dpo=dyn.Etau(A, pd, tau, logrho), Etau_ml=dyn.Etau(A, ml, tau, logrho),
                   min_p_dpo=float(pd.min()), eff_support_dpo=float(1 / (pd ** 2).sum()),
                   beta_cyc_over_ntau=beta_cyc / (n * tau), beta_A_over_ntau=beta_A / (n * tau),
                   balanced_formula_window=bool(beta_cyc > n * tau / 2),
                   lambda_min_H=lmin_H, norm_K=normK, t4b_certified=bool(normK < tau * lmin_H),
                   max_re_dense=float(mre.max()), alpha_at_max=float(ALPHA_DENSE[int(np.argmax(mre))]),
                   unstable_window=bool(len(uns) > 0), unstable_window_tol=bool(len(uns_tol) > 0),
                   n_neutral_alpha=int(((np.abs(mre) <= REL_TOL * sc)).sum()),
                   alpha_window_lo=float(uns.min()) if len(uns) else float("nan"),
                   alpha_window_hi=float(uns.max()) if len(uns) else float("nan"),
                   ml_support=int((ml > 1e-9).sum()))
        row["t4b_violation"] = bool(row["t4b_certified"] and row["unstable_window"])
        rows.append(row)
    # fine tau grid for the phase diagram and the refined tau_critical
    fine = []
    sol.path("dpo", TAU_FINE)
    for tau in TAU_FINE:
        fine.append(window_strength(m, sol, tau))
    fine = np.array(fine)
    fine_tol = np.array([window_strength_tol(m, sol, tau) for tau in TAU_FINE])
    tc_tol_grid = max([r["tau"] for r in rows if r["unstable_window_tol"]], default=0.0)
    tc_tol_ref = tau_edge(m, sol, fine_tol, window_strength_tol)
    unst = TAU_FINE[fine > 0]
    tc_grid = max([r["tau"] for r in rows if r["unstable_window"]], default=0.0)
    if len(unst) == 0:
        tc_ref = 0.0
    else:
        lo = float(unst.max())
        k = int(np.where(TAU_FINE == lo)[0][0])
        if k == len(TAU_FINE) - 1:
            tc_ref = lo
        else:
            hi = float(TAU_FINE[k + 1])
            for _ in range(30):
                mid = np.sqrt(lo * hi)
                if window_strength(m, sol, mid) > 0:
                    lo = mid
                else:
                    hi = mid
            tc_ref = float(np.sqrt(lo * hi))
    summ = dict(n=n, kappa=kappa, beta_cyc=beta_cyc, beta_A=beta_A, tau_balanced_formula=2 * beta_cyc / n,
                ml_value=float(ml_val), ml_support=int((ml > 1e-9).sum()), tau_critical=float(tc_grid),
                tau_critical_refined=float(tc_ref), fine_max_re=fine.tolist(),
                fine_unstable_share=float((fine > 0).mean()), tau_critical_tol=float(tc_tol_grid),
                tau_critical_tol_refined=float(tc_tol_ref), fine_max_re_minus_tol=fine_tol.tolist())
    return rows, summ, dict(borda=borda, ml=ml, r_unif=r_unif)


def jac_fd_check(m, sol, tau, alpha):
    """Central-difference check of the analytic two-timescale Jacobian at the DPO fixed point (C4)."""
    x, _, _ = sol.get("dpo", tau)
    p = softmax(x)
    r = m.M("dpo", p)
    f, jac = m.tt_field(alpha, tau)
    z = np.concatenate([r, x])
    Ja = jac(0, z)
    h = 1e-6
    Jn = np.zeros_like(Ja)
    for k in range(len(z)):
        e = np.zeros(len(z))
        e[k] = h
        Jn[:, k] = (f(0, z + e) - f(0, z - e)) / (2 * h)
    return float(np.abs(Ja - Jn).max() / max(np.abs(Ja).max(), 1e-12))


# ---------------------------------------------------------------------------------------------- trajectories
_G = {}


def _init(P, budget):
    _G["m"] = dyn.Model(P)
    _G["budget"] = budget


def unit_dir(dim):
    rng = np.random.default_rng(0)
    return rng.standard_normal(dim)


def _center(v):
    return v - v.mean()


def run_task(t):
    try:
        return _run_task(t)
    except Exception as e:  # noqa: BLE001
        return dict(t, label="error", error=repr(e), tb=traceback.format_exc()[-800:])


def horizon(re_lam, stable, cap=CAP_T, lo=50.0, efolds=30.0):
    T = efolds / max(abs(re_lam), 1e-300) * (1.0 if stable else 2.0)
    capped = T > cap
    return float(min(max(T, lo), cap)), bool(capped)


def _run_task(t):
    m = _G["m"]
    n, tau, kind = m.n, t["tau"], t["kind"]
    x_star = np.asarray(t["x_star"])
    p_star = softmax(x_star)
    size = 1e-3 if t["start"] == "small" else 1.0
    out = dict(kind=kind, tau=tau, alpha=t.get("alpha"), b=t.get("b"), start=t["start"], re_lam=t["re_lam"],
               jclass=t.get("jclass", ""), floor=t.get("floor", 0.0))
    stable = t["re_lam"] < 0
    if kind == "tt":
        r_star = m.M("dpo", p_star)
        u = unit_dir(2 * n)
        u = np.concatenate([_center(u[:n]), _center(u[n:])])
        u /= np.linalg.norm(u)
        zs = np.concatenate([r_star, x_star])
        z0 = zs + size * u
        T, capped = (t["T"], False) if "T" in t else horizon(t["re_lam"], stable)
        f, jac = m.tt_field(t["alpha"], tau)

        def dist(z):
            return float(np.sqrt(np.sum(_center(z[:n] - zs[:n]) ** 2) + np.sum(_center(z[n:] - zs[n:]) ** 2)))
        rec = dyn.integrate_chunks(f, jac, z0, T, dist, method="Radau", budget_s=_G["budget"])
        p_end = softmax(rec["z_end"][n:])
    elif kind in ("avg_ipo", "avg_dpo"):
        k2 = kind.split("_")[1]
        u = _center(unit_dir(n))
        u /= np.linalg.norm(u)
        y0 = x_star + size * u
        T, capped = (t["T"], False) if "T" in t else horizon(t["re_lam"], stable)
        f = m.avg_field(k2, tau)

        def dist(y):
            return float(np.linalg.norm(_center(y - x_star)))
        rec = dyn.integrate_chunks(f, None, y0, T, dist, method="LSODA", budget_s=_G["budget"])
        p_end = softmax(rec["z_end"])
    else:  # damped_ipo / damped_dpo
        k2 = kind.split("_")[1]
        b = t["b"]
        u = _center(unit_dir(n))
        u /= np.linalg.norm(u)
        x0 = x_star + size * u
        rate = t["re_lam"]  # log spectral radius
        iters = int(min(max(30 / max(abs(rate), 1e-300) * (1 if stable else 2), 200), 2e5))
        capped = 30 / max(abs(rate), 1e-300) > 2e5
        T = iters

        def step(x):
            y = (1 - b) * x + b * m.br_logits(k2, softmax(x), tau)
            return y - y.mean()

        def dist(x):
            return float(np.linalg.norm(_center(x - x_star)))
        rec = dyn.iterate_map(step, x0, iters, dist, budget_s=_G["budget"])
        p_end = softmax(rec["z_end"])
    D0 = size
    floor = float(t.get("floor", 0.0))
    lab, rate_env, tmax, tmin = dyn.label(rec, D0, tol_abs=max(1e-10, min(floor, 1e-4 * D0)))
    slow = bool(capped or rec["budget"])
    pred = "converged" if stable else "not_converged"
    agree = (lab == "converged") == stable
    out.update(label=lab, predicted=pred, agree=bool(agree), slow=slow, capped=bool(capped), budget_hit=bool(rec["budget"]),
               T=float(T), t_end=float(rec["t_end"]), wall=float(rec["wall"]), env_rate=rate_env,
               tail_max=tmax, tail_min=tmin, oscillation_amplitude=(tmax - tmin) / 2 if np.isfinite(tmax) else float("nan"),
               E0_end=dyn.E0(m.A, p_end), Etau_end=dyn.Etau(m.A, p_end, tau, m.logrho))
    return out


def build_tasks(m, sol, taus):
    tasks = []
    for tau in taus:
        xd, _, okd = sol.get("dpo", tau)
        xi, _, oki = sol.get("ipo", tau)
        pd, pi_ = softmax(xd), softmax(xi)
        r = m.M("dpo", pd)
        for a in ALPHAS:
            J, _, _ = m.jac_two_timescale(a, tau, pd, r)
            re = float(np.linalg.eigvals(J).real.max())
            for st in ("small", "large"):
                tasks.append(dict(kind="tt", tau=float(tau), alpha=float(a), start=st, re_lam=re, x_star=xd.tolist()))
        for k2, x, p in (("ipo", xi, pi_), ("dpo", xd, pd)):
            re = float(np.linalg.eigvals(m.jac_averaged(k2, tau, p)).real.max())
            for st in ("small", "large"):
                tasks.append(dict(kind=f"avg_{k2}", tau=float(tau), start=st, re_lam=re, x_star=x.tolist()))
            for b in BS:
                rad = float(np.abs(np.linalg.eigvals(m.jac_damped(k2, tau, b, p))).max())
                for st in ("small", "large"):
                    tasks.append(dict(kind=f"damped_{k2}", tau=float(tau), b=b, start=st, re_lam=float(np.log(rad)),
                                      x_star=x.tolist()))
    # longest first
    tasks.sort(key=lambda t: -1.0 / max(abs(t["re_lam"]), 1e-12))
    return tasks


def share(cells, cond):
    sel = [c for c in cells if cond(c)]
    return (float(np.mean([c["agree"] for c in sel])) if sel else float("nan")), len(sel)


def agreement(cells, start, kinds=None):
    base = [c for c in cells if c["start"] == start and c["label"] != "error" and (kinds is None or c["kind"] in kinds)]
    ns = [c for c in base if not c["slow"]]
    a = float(np.mean([c["agree"] for c in ns])) if ns else float("nan")
    lo = float(np.mean([c["agree"] and not c["slow"] for c in base])) if base else float("nan")
    hi = float(np.mean([c["agree"] or c["slow"] for c in base])) if base else float("nan")
    return a, lo, hi, len(ns), len(base) - len(ns)


def write_csv(path, rows):
    import csv
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows[1:]:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


def figure(path, tag, summ, rows, cells):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].semilogx(TAU_FINE, summ["fine_max_re"], color="#0072B2")
    ax[0].axhline(0, color="k", lw=0.6)
    if summ["tau_critical_refined"] > 0:
        ax[0].axvline(summ["tau_critical_refined"], color="#D55E00", ls="--", lw=1, label="tau_critical")
    ax[0].axvline(summ["tau_balanced_formula"], color="#009E73", ls=":", lw=1, label="2 beta_cyc / n")
    ax[0].set_xlabel("KL strength tau")
    ax[0].set_ylabel("max over alpha of Re lambda")
    ax[0].set_title(f"{tag}: two-timescale Jacobian")
    ax[0].legend(fontsize=7)
    t = np.array([r["tau"] for r in rows])
    for key, lab, col in (("l1_dpo_ml", "DPO vs ML", "#0072B2"), ("l1_ipo_ml", "IPO vs ML", "#E69F00"),
                          ("l1_borda_ml", "Borda policy vs ML", "#009E73"), ("l1_dpo_ipo", "DPO vs IPO", "#CC79A7")):
        ax[1].loglog(t, [r[key] for r in rows], marker="o", ms=3, label=lab, color=col)
    ax[1].set_xlabel("KL strength tau")
    ax[1].set_ylabel("l1 distance")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path + ".png", dpi=150)
    fig.savefig(path + ".pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", default="main")
    ap.add_argument("--dataset", default="140k")
    ap.add_argument("--tau-index", default="all", help="'all' or comma list of indices into logspace(-3,0,13)")
    ap.add_argument("--budget-s", type=float, default=300.0, help="wall budget per trajectory")
    ap.add_argument("--procs", type=int, default=0)
    args = ap.parse_args()
    taus = TAUS if args.tau_index == "all" else TAUS[[int(k) for k in args.tau_index.split(",")]]
    tag = args.matrix.replace(":", "-")
    models, P, N, info = get_matrix(args.matrix, args.dataset)
    info["P_hash"] = phash(models, P)
    log("matrix", json.dumps(info))
    np.savez_compressed(os.path.join(RUN, f"P_{tag}.npz"), P=P, models=np.array(models), N=N if N is not None else np.zeros(0))
    progress(0.05, n=len(models))
    m = dyn.Model(P)
    sol = Solver(m)
    rows, summ, extra = analysis(m, models, P, sol)
    log("analysis", json.dumps({k: v for k, v in summ.items() if k != "fine_max_re"}))
    fd_err = jac_fd_check(m, sol, float(taus[0]), 4.0 * m.n)
    write_csv(os.path.join(RUN, f"fixed_points_{tag}.csv"), rows)
    with open(os.path.join(RUN, f"rankings_{tag}.csv"), "w") as f:
        f.write("model,borda,r_uniform,maximal_lottery\n")
        for k, mod in enumerate(models):
            f.write(f"{mod},{extra['borda'][k]:.6f},{extra['r_unif'][k]:.6f},{extra['ml'][k]:.6f}\n")
    progress(0.2, tau_critical=summ["tau_critical"], tau_critical_refined=summ["tau_critical_refined"], jac_fd_err=fd_err)

    tasks = build_tasks(m, sol, taus)
    procs = args.procs or len(os.sched_getaffinity(0))
    log(f"{len(tasks)} trajectory tasks on {procs} processes")
    cells = []
    with mp.get_context("fork").Pool(procs, initializer=_init, initargs=(P, args.budget_s)) as pool:
        for k, c in enumerate(pool.imap_unordered(run_task, tasks)):
            c.pop("x_star", None)
            cells.append(c)
            if (k + 1) % max(1, len(tasks) // 20) == 0:
                a = agreement(cells, "small")[0]
                progress(0.2 + 0.78 * (k + 1) / len(tasks), label_agreement=a, done=k + 1)
    errs = [c for c in cells if c["label"] == "error"]
    for c in errs[:5]:
        log("task error", c.get("error"), c.get("tb"))
    cells.sort(key=lambda c: (c["kind"], c["tau"], c.get("alpha") or 0, c.get("b") or 0, c["start"]))
    write_csv(os.path.join(RUN, f"cells_{tag}.csv"), cells)
    figure(os.path.join(RUN, f"phase_{tag}"), tag, summ, rows, cells)

    la, la_lo, la_hi, n_ns, n_slow = agreement(cells, "small")
    lal, lal_lo, lal_hi, _, n_slow_l = agreement(cells, "large")
    lat = agreement(cells, "small", {"tt"})
    laa = agreement(cells, "small", {"avg_ipo", "avg_dpo"})
    lad = agreement(cells, "small", {"damped_ipo", "damped_dpo"})
    row_by_tau = {r["tau"]: r for r in rows}
    r0 = row_by_tau[float(taus[0])]
    tt_cells = [c for c in cells if c["kind"] == "tt" and c["label"] != "error"]
    amps = [c["oscillation_amplitude"] for c in tt_cells if np.isfinite(c["oscillation_amplitude"])]
    unstable_cells = [c for c in tt_cells if c["re_lam"] > 0]
    metrics = dict(
        label_agreement=la, label_agreement_lower=la_lo, label_agreement_upper=la_hi,
        label_agreement_large=lal, label_agreement_large_lower=lal_lo, label_agreement_large_upper=lal_hi,
        label_agreement_tt=lat[0], label_agreement_avg=laa[0], label_agreement_damped=lad[0],
        cells_small_nonslow=n_ns, cells_small_slow=n_slow, cells_large_slow=n_slow_l, task_errors=len(errs),
        tt_unstable_cells=len(unstable_cells),
        tt_unstable_cells_converged=sum(c["label"] == "converged" for c in unstable_cells if c["start"] == "small"),
        tau_critical=summ["tau_critical"], tau_critical_refined=summ["tau_critical_refined"],
        tau_critical_tol=summ["tau_critical_tol"], tau_critical_tol_refined=summ["tau_critical_tol_refined"],
        min_battles=info.get("min_battles", 0),
        tau_balanced_formula=summ["tau_balanced_formula"], beta_cyc=summ["beta_cyc"], n_models=len(models),
        ml_support=summ["ml_support"], t4b_violations=int(sum(r["t4b_violation"] for r in rows)),
        dpo_fixed_point_failures=int(sum(not r["dpo_ok"] for r in rows)),
        ipo_fixed_point_failures=int(sum(not r["ipo_ok"] for r in rows)),
        dpo_other_fixed_points=int(sum(r["dpo_other_fixed_points"] for r in rows)),
        jac_fd_rel_err=fd_err,
        l1_dpo_ml=r0["l1_dpo_ml"], l1_ipo_ml=r0["l1_ipo_ml"], l1_borda_ml=r0["l1_borda_ml"], l1_dpo_ipo=r0["l1_dpo_ipo"],
        l1_dpo_ipo_tau4=r0["l1_dpo_ipo_tau4"], kendall_borda_dpo=r0["kendall_borda_dpo"],
        kendall_borda_ml=r0["kendall_borda_ml"], ranks_changed_borda_dpo=r0["ranks_changed_borda_dpo"],
        tau=float(taus[0]) if len(taus) == 1 else float("nan"),
    )
    state = dict(
        exploitability_E0=r0["E0_dpo"], regularized_gap_Etau=r0["Etau_dpo"],
        max_real_eigenvalue=float(max(c["re_lam"] for c in tt_cells)) if tt_cells else float("nan"),
        oscillation_amplitude=float(max(amps)) if amps else 0.0, cyclic_share_kappa=summ["kappa"],
        E0_ml=r0["E0_ml"], E0_borda=r0["E0_borda"], E0_ipo=r0["E0_ipo"], min_p_dpo=r0["min_p_dpo"],
        eff_support_dpo=r0["eff_support_dpo"], beta_cyc_over_ntau=r0["beta_cyc_over_ntau"],
    )
    info["matrix_hash_n09"] = info.get("n09_hash")
    wall_h = (time.time() - T0) / 3600
    chips = float(os.environ.get("LOOP_CHIPS", "0") or 0) or max(1.0, procs / 8)
    res = dict(metrics=metrics, state=state, cost=wall_h * chips, info=info, taus=[float(t) for t in taus],
               summary={k: v for k, v in summ.items()}, tracking_url="")
    with open(os.path.join(RUN, "result.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    progress(1.0, label_agreement=la, tau_critical=summ["tau_critical"])
    log("result", json.dumps(metrics, default=float))
    if errs and len(errs) > 0.05 * len(cells):
        log(f"{len(errs)} of {len(cells)} tasks failed")
        sys.exit(2)
    if not np.isfinite(la):
        sys.exit(3)


if __name__ == "__main__":
    main()
