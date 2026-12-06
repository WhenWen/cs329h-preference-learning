"""n103 (q0093): one law for the critical temperature tau_crit across matrix sizes.

Saved data only. No trajectory is simulated here. For every matrix with saved small-start
trajectory labels on a tau grid, this reads the measured window status at each grid tau,
computes (i) the exact Jacobian edge at the solved fixed point and (ii) the balanced-tournament
formula (T4(c): unstable iff omega^2 > (u+1)^2/u, omega = 4 lam beta_max/(n tau), u = alpha/(4n)),
and compares them.

Sources (all read from the stores of the arms that produced them):
  F1   block 1 final cells (r3279), balanced tournaments n = 3, 5, 9; tau in {.05,.1,.3}
  F4   block 3 final cells (r24304, joined), random tournaments n = 10 and F5 BT/probit controls
  n23  real cyclic matrix panel (judges n16b/n16c/n16g, Arena n11, R6 n17b, Rapidata n19), sizes 3-53
  n16b judge matrices on the finer 13-point tau grid logspace(-3, 0, 13) (r6572 joined cells)

Commands: `python -m sim.n103.law check` (known-result control) and `python -m sim.n103.law read`.
"""
import argparse, gzip, hashlib, io, json, math, os, signal, sys, time, traceback
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar, linprog
from scipy.special import softmax
from scipy.stats import norm

from sim.n16b import driver as d
from sim.n02 import block2 as flow
from sim.t5 import core

STORE = 'gs://marin-us-central1/kaiyuew/research-loop/rloop-73aae347-'
ALPHAS = np.logspace(-2, 4, 25)                 # frozen alpha grid (C2)
ALPHA_FINE = np.logspace(-4, 7, 111)            # continuum maximisation over alpha
LAMS = (.25, .5, .75, 1.)
COARSE_TAUS = (.05, .1, .3)                      # F1, F4, n23
FINE_TAUS = tuple(float(t) for t in np.logspace(-3, 0, 13))  # n16b
SCAN = tuple(float(t) for t in np.logspace(-3, 1, 41))
TAU_LIST = tuple(sorted(set(SCAN) | set(COARSE_TAUS) | set(FINE_TAUS), reverse=True))
STATE = ('exploitability_E0', 'regularized_gap_Etau', 'max_real_eigenvalue', 'oscillation_amplitude', 'cyclic_share_kappa')


def out_dir():
    out = Path(os.environ.get('LOOP_RUN_DIR', 'n103-out')); out.mkdir(parents=True, exist_ok=True); return out


def progress(fraction, **metrics):
    with (out_dir() / 'progress.jsonl').open('a') as f:
        f.write(json.dumps(d.clean(dict(fraction=fraction, metrics=metrics))) + '\n')
    print(json.dumps(d.clean(dict(fraction=fraction, metrics=metrics))), flush=True)


def fetch(uri):
    import fsspec
    with fsspec.open(uri, 'rb') as f: return f.read()


def phash(P):
    return hashlib.sha256(np.round(np.asarray(P, float), 12).tobytes()).hexdigest()[:16]


# ----------------------------------------------------------------------------- theory side

class Alarm(Exception):
    pass


def _alarm(signum, frame):
    raise Alarm('wall limit')


def solve_fp(P, tau, lam, x0):
    """DPO / flow fixed point by the campaign's solver (sim.n16b.driver.fixed_point)."""
    if x0 is not None:
        try: return d.fixed_point(P, tau, lam, 'dpo', x0)[0]
        except Exception: pass
    return d.fixed_point(P, tau, lam, 'dpo')[0]


def jac_parts(P, tau, lam, x):
    """flow_jacobian at alpha: top half rows scale with alpha, bottom half does not."""
    J1 = d.flow_jacobian(flow.Model(P, tau, lam), x, 1.)
    k = len(J1) // 2
    return J1[:k], J1[k:]


def rate(T, B, alpha):
    """Max real part at alpha and its C5 sign label (unstable / stable / neutral)."""
    J = np.vstack([alpha * T, B]); ev = np.linalg.eigvals(J); r = float(ev.real.max())
    thr = 1e-8 * float(np.linalg.norm(J))       # Frobenius >= 2-norm
    if abs(r) > thr: return r, ('unstable' if r > 0 else 'stable')
    thr2 = 1e-8 * float(np.linalg.norm(J, 2))
    return r, ('unstable' if r > thr2 else ('stable' if r < -thr2 else 'neutral'))


def window_at(T, B):
    """Grid-alpha rates and the continuum maximum over alpha. The refinement starts from every interior local maximum of
    the fine curve, not only its argmax: as alpha -> 0 the reward-learning eigenvalues tend to 0 from below (~ -alpha k),
    so near the edge the curve's global maximum is the alpha = 1e-4 end, while the oscillatory peak (alpha* = 4n for
    balanced P) sits between fine points that are still slightly negative. r24311 and r25076: F1 n = 9 continuum edge
    fell to the edge at the fine point 39.8 (0.125% low, exactly (u+1)/(2 sqrt u) - 1 at u = 39.8/36)."""
    grid = [rate(T, B, a) for a in ALPHAS]
    fine = np.array([rate(T, B, a)[0] for a in ALPHA_FINE]); m = len(fine)
    peaks = [i for i in range(1, m - 1) if fine[i] >= fine[i - 1] and fine[i] >= fine[i + 1]]
    cands = sorted(set(sorted(peaks, key=lambda i: -fine[i])[:6]) | {int(np.argmax(fine))})
    k = int(np.argmax(fine)); best_a, best_r = float(ALPHA_FINE[k]), float(fine[k])
    for k in cands:
        lo = math.log(ALPHA_FINE[max(k - 1, 0)]); hi = math.log(ALPHA_FINE[min(k + 1, m - 1)])
        if hi <= lo: continue
        res = minimize_scalar(lambda la: -rate(T, B, math.exp(la))[0], bounds=(lo, hi), method='bounded', options={'xatol': 1e-8})
        if -res.fun > best_r: best_a, best_r = math.exp(res.x), float(-res.fun)
    cont = rate(T, B, best_a)
    return dict(grid_rates=[g[0] for g in grid], grid_labels=[g[1] for g in grid],
                grid_window=any(g[1] == 'unstable' for g in grid), grid_neutral=any(g[1] == 'neutral' for g in grid),
                cont_rate=cont[0], cont_alpha=best_a, cont_window=cont[1] == 'unstable', cont_neutral=cont[1] == 'neutral')


def balanced_beta(P):
    return float(np.max(np.abs(np.linalg.eigvals(np.asarray(P) - .5).imag)))


def balanced_edges(P, lam):
    """Closed forms of T4(c) with beta_max of P - 1/2: continuum and frozen-grid edges."""
    n = len(P); beta = balanced_beta(P); u = ALPHAS / (4 * n)
    cont = 2 * lam * beta / n                            # min over u of (u+1)/sqrt(u) is 2
    grid = float(np.max(4 * lam * beta * np.sqrt(u) / (n * (u + 1))))
    return beta, cont, grid


def bisect_edge(P, lam, t_in, t_out, x_in, key, iters=14):
    """Edge between t_in (window) < t_out (no window) in log tau."""
    a, b, x = math.log(t_in), math.log(t_out), x_in
    for _ in range(iters):
        m = .5 * (a + b); t = math.exp(m)
        try:
            xm = solve_fp(P, t, lam, x); T, B = jac_parts(P, t, lam, xm); w = window_at(T, B)
        except Exception:
            return math.exp(.5 * (a + b)), False
        if w[key]: a, x = m, xm
        else: b = m
    return math.exp(.5 * (a + b)), True


def edge_from_scan(taus, flags):
    """taus descending; flags True = window. Returns (largest window tau, next larger tau, n sign changes)."""
    changes = sum(flags[i] != flags[i + 1] for i in range(len(flags) - 1))
    for i, (t, f) in enumerate(zip(taus, flags)):
        if f: return t, (taus[i - 1] if i > 0 else None), changes
    return None, None, changes


def theory_unit(task):
    """All theory quantities for one matrix and one lambda. Never raises."""
    signal.signal(signal.SIGALRM, _alarm); signal.setitimer(signal.ITIMER_REAL, task.get('wall', 300.))
    P = np.asarray(task['P'], float); lam = task['lam']; n = len(P); t0 = time.monotonic()
    out = dict(mid=task['mid'], lam=lam, n=n)
    try:
        beta, bal_c, bal_g = balanced_edges(P, lam)
        Y = np.log(P) - np.log1p(-P)
        out.update(beta_max=beta, tau_bal=bal_c, tau_bal_grid=bal_g, kappa=core.hodge_kappa(P),
                   borda_spread=float(np.ptp(P.mean(1))))
        x = None; rows = {}; failures = []; streak = 0
        for t in TAU_LIST:
            if streak >= 2: failures.append(t); continue   # stop descending after two consecutive solver failures
            try:
                x = solve_fp(P, t, lam, x); T, B = jac_parts(P, t, lam, x); w = window_at(T, B)
                w['p_l1_uniform'] = float(np.abs(softmax(x) - 1 / n).sum()); w['x'] = x
                rows[t] = w; streak = 0
            except Alarm: raise
            except Exception as e:
                failures.append(t); x = None; streak += 1
        out['fp_failures'] = failures; out['fp_floor'] = min(rows) if rows else None
        ok = [t for t in TAU_LIST if t in rows]
        scan = [t for t in ok if t in set(SCAN)]
        for key, name in (('cont_window', 'tau_jac'), ('grid_window', 'tau_jac_grid')):
            flags = [rows[t][key] for t in scan]
            t_in, t_out, changes = edge_from_scan(scan, flags)
            out[name + '_sign_changes'] = changes
            if t_in is None:
                floor_ok = bool(scan) and min(scan) <= SCAN[0] * 1.0001
                out[name] = 0.; out[name + '_censor'] = 'below_scan' if floor_ok else 'below_fp_floor'
            elif t_out is None:
                out[name] = t_in; out[name + '_censor'] = 'above_scan'
            else:
                e, good = bisect_edge(P, lam, t_in, t_out, rows[t_in]['x'], key)
                out[name] = e; out[name + '_censor'] = None if good else 'bisection_fp_failure'
                if key == 'cont_window':
                    out['alpha_star_edge'] = rows[t_in]['cont_alpha']; out['p_l1_uniform_edge'] = rows[t_in]['p_l1_uniform']
                    out['u_star_edge'] = rows[t_in]['cont_alpha'] / (4 * n)
        # statuses on the measurement grids (grid alpha, as the trajectories saw them)
        meas = {}
        for t in set(COARSE_TAUS) | set(FINE_TAUS):
            if t in rows:
                r = rows[t]
                meas[repr(t)] = dict(grid_window=r['grid_window'], grid_neutral=r['grid_neutral'], cont_window=r['cont_window'],
                                     grid_rates=r['grid_rates'], cont_rate=r['cont_rate'])
        out['meas'] = meas
        out['rate_tau01'] = rows[.1]['cont_rate'] if .1 in rows else None
        out['ok'] = True
    except Exception as e:
        out.update(ok=False, error=('wall limit' if isinstance(e, Alarm) else traceback.format_exc()[-800:]))
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    out['seconds'] = time.monotonic() - t0
    return out


# ----------------------------------------------------------------------------- measured side

def status_of(cells, n_alpha=25):
    """cells: list of (resolved, converged). W = a measured unstable cell, N = all 25 alphas resolved
    and converged, U = undetermined."""
    if any(r and not c for r, c in cells): return 'W'
    if len(cells) == n_alpha and all(r and c for r, c in cells): return 'N'
    return 'U'


def read_f1():
    import fsspec, pandas as pd
    fs = fsspec.filesystem('gs')
    hits = [h for h in fs.glob(STORE[5:] + 'r3279/**/final_cells.csv')]
    if not hits: raise RuntimeError('F1 final_cells.csv not found in r3279 store')
    raw = fetch('gs://' + hits[0]); df = pd.read_csv(io.BytesIO(raw))
    assert len(df) == 11250, len(df)
    df = df[np.isclose(df.start_size, 1e-3)]
    mats, cells = {}, defaultdict(list)
    for r in df.itertuples():
        mid = f'F1|n{int(r.n)}|c{r.c:g}'
        mats[mid] = dict(P=flow.balanced(int(r.n), float(r.c)), source='F1', family='F1', branch='n01b')
        conv = r.label == 'converged' and not bool(r.slow); unst = r.label in ('limit cycle', 'diverged') and not bool(r.slow)
        cells[(mid, float(r.lam), float(r.tau))].append((conv or unst, conv, float(r.alpha), float(r.max_real_eigenvalue)))
    return dict(panel='F1', taus=COARSE_TAUS, mats=mats, cells=cells, receipt=dict(file='gs://' + hits[0], sha256=hashlib.sha256(raw).hexdigest()))


def read_f4():
    import pandas as pd
    uri = STORE + 'r24304/keep/run/shared/results/block3/final_cells_r24304.csv.gz'
    raw = fetch(uri)
    use = ['source_run', 'draw', 'lam', 'alpha', 'start_size', 'kind', 'kappa_target', 'strength', 'tau', 'label', 'slow',
           'c5_neutral', 'c5_growth_confirmed', 'max_real_eigenvalue']
    df = pd.read_csv(io.BytesIO(gzip.decompress(raw)), usecols=lambda c: c in use)
    df = df[np.isclose(df.start_size, 1e-3)]
    runs = sorted(df.source_run.unique())
    def load(run):
        return run, json.loads(fetch(STORE + run + f'/shared/results/block3/matrices_{run}.json'))
    mats, hashes, by_run = {}, defaultdict(set), {}
    with ThreadPoolExecutor(32) as pool:
        for run, m in pool.map(load, runs): by_run[run] = m
    ident = {}
    for run, m in by_run.items():
        cfg = m['configuration']
        for mat in m['matrices']:
            kappa = cfg.get('kappa'); kind = cfg.get('kind')
            mid = f"F4|{kind}|k{kappa}|s{cfg.get('strength')}|d{mat['draw']}"
            P = np.asarray(mat['P'], float); hashes[mid].add(phash(P)); ident[(run, int(mat['draw']))] = mid
            fam = 'F5' if str(kind).upper() in ('BT', 'PROBIT') else 'F4'
            mats[mid] = dict(P=P, source=fam, family=fam, kind=kind, kappa_target=kappa, strength=cfg.get('strength'),
                             branch='n03b' if fam == 'F5' else None)
    tau_dependent = sorted(k for k, v in hashes.items() if len(v) > 1)
    cells = defaultdict(list)
    def truth(v):
        return str(v).strip().lower() in ('true', '1', '1.0')
    for r in df.itertuples():
        mid = ident[(r.source_run, int(r.draw))]
        if mid in tau_dependent: mid = f'{mid}|t{r.tau:g}'
        ok = not truth(r.c5_neutral) and not truth(r.slow)
        unst = ok and (r.label in ('limit cycle', 'diverged') or truth(r.c5_growth_confirmed))
        conv = ok and r.label == 'converged' and not unst
        cells[(mid, float(r.lam), float(r.tau))].append((conv or unst, conv, float(r.alpha), float(r.max_real_eigenvalue)))
    for mid in tau_dependent:  # keep per-tau copies; no tau edge is defined for these
        base = mats.pop(mid)
        for t in COARSE_TAUS: mats[f'{mid}|t{t:g}'] = dict(base, tau_dependent=True)
    return dict(panel='F4', taus=COARSE_TAUS, mats=mats, cells=cells,
                receipt=dict(file=uri, sha256=hashlib.sha256(raw).hexdigest(), source_runs=len(runs), tau_dependent_matrices=len(tau_dependent)))


def read_n23():
    man = json.loads(Path('sim/n23/fate_sources_j0705.json').read_text())
    with gzip.open('sim/n23/data/production.json.gz', 'rt') as f: matrices = json.load(f)['matrices']
    def read(s):
        raw = fetch(s['store'].rstrip('/') + '/keep/run/cells.jsonl'); keep = []
        for line in raw.splitlines():
            if not line.strip(): continue
            r = json.loads(line); ck = r.get('cell_key', '')
            parts = ck.split('|')
            if len(parts) != 5 or parts[3] != 'small' or parts[4] != 'flow': continue
            keep.append((r['matrix'], ck, bool(r.get('resolved')), r.get('label') == 'converged', r.get('max_real_eigenvalue')))
        return s['run'], hashlib.sha256(raw).hexdigest(), keep
    cells_by_key, receipts = {}, {}
    for group in ('originals', 'extensions'):
        with ThreadPoolExecutor(48) as pool:
            for i, (run, sha, rows) in enumerate(pool.map(read, man[group])):
                receipts[run] = sha
                for m, ck, res, conv, mre in rows:
                    key = (m, ck)
                    if group == 'originals' and key in cells_by_key: raise RuntimeError(f'duplicate n23 cell {key}')
                    if group == 'extensions' and key not in cells_by_key: raise RuntimeError(f'extension without parent {key}')
                    cells_by_key[key] = (res, conv, mre)
                if i % 500 == 0: progress(.05 + (.25 if group == 'originals' else .05) * i / len(man[group]), n23_read=i, group=group)
    expected = len(matrices) * 3 * 5 * 25
    if len(cells_by_key) != expected: raise RuntimeError(f'n23 small flow cells {len(cells_by_key)} != {expected}')
    mats = {}
    for i, rec in enumerate(matrices):
        P = np.asarray(json.loads(rec['P']) if isinstance(rec['P'], str) else rec['P'], float)
        src = rec['sources'][0]
        fam = {'n16b': 'judge', 'n16c': 'judge-pooled', 'n16g': 'judge', 'n11': 'Arena', 'n17b': 'R6', 'n19': 'Rapidata'}[src]
        mats[f'n23|{i}'] = dict(P=P, source=src, family=fam, identity=rec.get('identity'), branch='n11b' if src == 'n11' else None)
    cells = defaultdict(list)
    for (m, ck), (res, conv, mre) in cells_by_key.items():
        ti, lam, ai, _, _ = ck.split('|')
        cells[(f'n23|{m}', float(lam), COARSE_TAUS[int(ti)])].append((res, conv, float(ALPHAS[int(ai)]), mre))
    return dict(panel='n23', taus=COARSE_TAUS, mats=mats, cells=cells,
                receipt=dict(originals=len(man['originals']), extensions=len(man['extensions']), cells=len(cells_by_key),
                             sha256_of_receipts=hashlib.sha256(json.dumps(receipts, sort_keys=True).encode()).hexdigest()))


def read_n16b():
    uri = STORE + 'r6572/keep/run/joined-cells.jsonl.gz'; raw = fetch(uri)
    records = json.loads(Path('sim/n16b/data/sources.json').read_text())
    cells, mats = defaultdict(list), {}
    for line in gzip.decompress(raw).decode().splitlines():
        if not line.strip(): continue
        r = json.loads(line)
        if r.get('kind') != 'flow' or r.get('start') != 'small' or not r.get('score_eligible', True): continue
        m = int(r['matrix']); mid = f'n16b|{m}'
        if mid not in mats:
            mats[mid] = dict(P=np.asarray(records[m]['matrices']['logit_average'], float), source='n16b-fine', family='judge',
                             identity=f"{records[m].get('judge')}|{records[m].get('id')}", branch=None)
        tau = FINE_TAUS[int(r['tau_index'])]
        cells[(mid, float(r['lam']), tau)].append((bool(r.get('resolved')), r.get('label') == 'converged', float(r['alpha']), r.get('max_real_eigenvalue')))
    return dict(panel='n16b', taus=FINE_TAUS, mats=mats, cells=cells, receipt=dict(file=uri, sha256=hashlib.sha256(raw).hexdigest()))


# ----------------------------------------------------------------------------- comparison

def measured_edge(statuses):
    """statuses ascending in tau. Returns (edge index k = largest W or -1, determined, window_observed, monotone)."""
    W = [i for i, s in enumerate(statuses) if s == 'W']
    if not W:
        return -1, all(s == 'N' for s in statuses), False, True
    k = W[-1]
    determined = k == len(statuses) - 1 or statuses[k + 1] == 'N'
    monotone = all(s != 'N' for s in statuses[:k])
    return k, determined, True, monotone


def bracket(taus, k):
    lo = taus[k] if k >= 0 else 0.
    hi = taus[k + 1] if k + 1 < len(taus) else math.inf
    return lo, hi


def fit_ols(x, y):
    X = np.c_[np.ones_like(x), x]; coef = np.linalg.lstsq(X, y, rcond=None)[0]; return float(coef[0]), float(coef[1])


def fit_interval(x, lo, hi, sigma_floor=.01):
    """Interval-censored Gaussian ML of log10 tau_meas = a + b log10 tau_pred (brackets in log10, +-inf allowed)."""
    def nll(th):
        a, b, ls = th; s = max(math.exp(ls), sigma_floor); m = a + b * x
        p = norm.cdf((hi - m) / s) - norm.cdf((lo - m) / s)
        return -np.sum(np.log(np.maximum(p, 1e-300)))
    mid = np.where(np.isfinite(lo) & np.isfinite(hi), .5 * (lo + hi), np.where(np.isfinite(lo), lo + .1, hi - .1))
    a0, b0 = fit_ols(x, mid) if len(x) > 1 and np.ptp(x) > 0 else (float(np.mean(mid - x)), 1.)
    best = None
    for start in ([a0, b0, math.log(.1)], [0., 1., math.log(.1)]):
        r = minimize(nll, start, method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-9, maxiter=4000))
        if best is None or r.fun < best.fun: best = r
    return float(best.x[0]), float(best.x[1]), max(math.exp(best.x[2]), sigma_floor)


def slope_range(x, lo, hi):
    """Range of slopes b for which some a puts a + b x inside every bracket (LP); None if infeasible."""
    A, ub = [], []
    for xi, l, h in zip(x, lo, hi):
        if np.isfinite(h): A.append([1., xi]); ub.append(h)
        if np.isfinite(l): A.append([-1., -xi]); ub.append(-l)
    out = []
    for sgn in (1., -1.):
        r = linprog([0., sgn], A_ub=A, b_ub=ub, bounds=[(None, None), (-50, 50)], method='highs')
        if not r.success: return None
        out.append(float(r.x[1]))
    return out


def regress(units, pred_key, rng, B_ols=1000, B_ml=200):
    """units: rows with 'mid', pred_key (>0), measured lo/hi (log10). Cluster bootstrap over matrices."""
    rows = [u for u in units if u.get(pred_key) and u[pred_key] > 0 and np.isfinite(u[pred_key])]
    if len(rows) < 3: return dict(units=len(rows))
    x = np.log10([u[pred_key] for u in rows]); lo = np.array([u['log_lo'] for u in rows]); hi = np.array([u['log_hi'] for u in rows])
    closed = np.isfinite(lo) & np.isfinite(hi)
    mids = sorted({u['mid'] for u in rows}); index = defaultdict(list)
    for i, u in enumerate(rows): index[u['mid']].append(i)
    res = dict(units=len(rows), matrices=len(mids), closed=int(closed.sum()),
               prediction_inside_bracket=float(np.mean((x > lo) & (x < hi))), predictor_spread_log10=float(np.ptp(x)))
    if closed.sum() >= 3 and np.ptp(x[closed]) > 1e-9:
        mid = .5 * (lo + hi); a, b = fit_ols(x[closed], mid[closed]); boots = []
        for _ in range(B_ols):
            take = np.concatenate([index[mids[j]] for j in rng.integers(0, len(mids), len(mids))])
            take = take[closed[take]]
            if len(take) >= 3 and np.ptp(x[take]) > 1e-9: boots.append(fit_ols(x[take], mid[take]))
        bo = np.array(boots)
        res['ols_midpoint'] = dict(intercept=a, slope=b, intercept_ci=np.percentile(bo[:, 0], [2.5, 97.5]).tolist() if len(bo) else None,
                                   slope_ci=np.percentile(bo[:, 1], [2.5, 97.5]).tolist() if len(bo) else None,
                                   residual_median=float(np.median(mid[closed] - x[closed])))
    if np.ptp(x) > 1e-9:
        a, b, s = fit_interval(x, lo, hi); boots = []
        for _ in range(B_ml):
            take = np.concatenate([index[mids[j]] for j in rng.integers(0, len(mids), len(mids))])
            if np.ptp(x[take]) > 1e-9: boots.append(fit_interval(x[take], lo[take], hi[take])[:2])
        bo = np.array(boots)
        res['interval_ml'] = dict(intercept=a, slope=b, sigma_log10=s,
                                  intercept_ci=np.percentile(bo[:, 0], [2.5, 97.5]).tolist() if len(bo) else None,
                                  slope_ci=np.percentile(bo[:, 1], [2.5, 97.5]).tolist() if len(bo) else None)
        res['feasible_slope_range'] = slope_range(x, lo, hi)
    return res


WORKERS = [62]


def regress_job(rows, pred, seed):
    return regress(rows, pred, np.random.default_rng(seed), B_ols=1000, B_ml=100)


def figure(units, theory_rows, out):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    colors = {'F1': '#257de0', 'F4': '#f47230', 'judge': '#00b894', 'judge-pooled': '#f2a600', 'R6': '#ee7fac',
              'Rapidata': '#008a17', 'Arena': '#6a4ce2', 'F5': '#ec4647'}
    marks = {'F1': 'o', 'F4': 's', 'judge': '^', 'judge-pooled': 'v', 'R6': 'D', 'Rapidata': 'P', 'Arena': 'X', 'F5': '*'}
    panels = ['F1', 'F4', 'n23', 'n16b']; titles = {'F1': 'F1 balanced (n = 3, 5, 9)', 'F4': 'F4 random (n = 10)',
                                                     'n23': 'Real panel, tau grid .05/.1/.3', 'n16b': 'Judges, 13-point tau grid'}
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharex=True, sharey=True)
    for ax, pan in zip(axes, panels):
        rows = [u for u in units if u['panel'] == pan and u['lam'] == 1. and u['window_observed'] and u['determined'] and u.get('tau_jac', 0) > 0]
        for fam in colors:
            rr = [u for u in rows if u['family'] == fam]
            if not rr: continue
            x = np.array([u['tau_jac'] for u in rr]); lo = np.array([u['lo'] for u in rr]); hi = np.array([min(u['hi'], 3.) for u in rr])
            y = np.sqrt(np.maximum(lo, 1e-3) * hi)
            ax.errorbar(x, y, yerr=[y - np.maximum(lo, 1e-3), hi - y], fmt=marks[fam], ms=4, color=colors[fam], ecolor=colors[fam],
                        elinewidth=.6, alpha=.6, label=f'{fam} ({len(rr)})')
            for u in rr:
                if u.get('branch') and pan == 'n23': ax.annotate(f"{u['branch']} n={u['n']}", (u['tau_jac'], np.sqrt(max(u['lo'], 1e-3) * min(u['hi'], 3.))), fontsize=6)
        ax.plot([1e-3, 3], [1e-3, 3], color='#444', lw=1); ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_title(titles[pan], fontsize=9); ax.set_xlabel('Jacobian edge tau_crit (continuum alpha)')
        if rows: ax.legend(fontsize=6, frameon=False, loc='upper left')
    axes[0].set_ylabel('Measured edge bracket (tau grid), lambda = 1')
    fig.tight_layout(); fig.savefig(out / 'n103-measured-vs-jacobian.png', dpi=200); fig.savefig(out / 'n103-measured-vs-jacobian.pdf'); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    tr = [t for t in theory_rows if t['lam'] == 1. and t.get('tau_jac', 0) > 0 and t.get('tau_jac_censor') is None]
    for fam in colors:
        rr = [t for t in tr if t['family'] == fam]
        if not rr: continue
        ratio = np.array([t['tau_bal'] / t['tau_jac'] for t in rr])
        axes[0].scatter([t['kappa'] for t in rr], ratio, s=8, marker=marks[fam], color=colors[fam], alpha=.6, label=f'{fam} ({len(rr)})')
        jitter = np.exp(np.random.default_rng(0).normal(0, .03, len(rr)))
        axes[1].scatter(np.array([t['n'] for t in rr]) * jitter, ratio, s=8, marker=marks[fam], color=colors[fam], alpha=.6)
    for ax in axes: ax.axhline(1, color='#444', lw=1); ax.set_yscale('log')
    axes[0].set_xlabel('Cyclic share kappa of logit(P)'); axes[1].set_xlabel('Matrix size n'); axes[1].set_xscale('log')
    axes[0].set_ylabel('Balanced formula / Jacobian edge, lambda = 1'); axes[0].legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(out / 'n103-balanced-formula-error.png', dpi=200); fig.savefig(out / 'n103-balanced-formula-error.pdf'); plt.close(fig)


def analyse(panels, theory, out):
    rng = np.random.default_rng(0); units = []; xcheck = []
    for pd_ in panels:
        taus = list(pd_['taus'])
        for mid, meta in pd_['mats'].items():
            for lam in LAMS:
                th = theory.get((meta['hash'], lam))
                if th is None or not th.get('ok'):
                    units.append(dict(panel=pd_['panel'], mid=mid, lam=lam, theory_ok=False, determined=False, window_observed=False,
                                      family=meta['family'], source=meta['source'], n=len(meta['P']), branch=meta.get('branch'))); continue
                tau_dep = meta.get('tau_dependent')
                tt = [t for t in taus if not tau_dep or mid.endswith(f'|t{t:g}')]
                st = []; jac = []
                for t in tt:
                    cells = pd_['cells'].get((mid, lam, t), [])
                    st.append(status_of([(c[0], c[1]) for c in cells]))
                    m = th['meas'].get(repr(t))
                    jac.append('W' if m and m['grid_window'] else ('N' if m else 'missing'))
                    if m:
                        for c in cells:
                            if c[3] is None or not np.isfinite(c[3]): continue
                            k = int(np.argmin(abs(np.log(ALPHAS / c[2]))))
                            mine = m['grid_rates'][k]; xcheck.append((pd_['panel'], mid, abs(mine - c[3]) / max(1e-12, abs(c[3]), abs(mine))))
                k, det, obs, mono = measured_edge(st)
                kj = max([i for i, s in enumerate(jac) if s == 'W'], default=-1)
                lo, hi = bracket(tt, k)
                u = dict(panel=pd_['panel'], mid=mid, lam=lam, theory_ok=True, family=meta['family'], source=meta['source'], n=len(meta['P']),
                         branch=meta.get('branch'), identity=meta.get('identity'), hash=meta['hash'], tau_dependent=bool(tau_dep),
                         measured=''.join(st), jacobian_grid=''.join(s[0] for s in jac), edge_index_measured=k, edge_index_jacobian=kj,
                         determined=det and not tau_dep and 'missing' not in jac, window_observed=obs, monotone=mono,
                         lo=lo, hi=hi, log_lo=math.log10(lo) if lo > 0 else -math.inf, log_hi=math.log10(hi) if np.isfinite(hi) else math.inf,
                         agree=det and k == kj and 'missing' not in jac, full_vector_agree=all(s != 'U' for s in st) and ''.join(st) == ''.join(s[0] for s in jac),
                         jacobian_neutral_any=any(th['meas'].get(repr(t), {}).get('grid_neutral') for t in tt))
                for key in ('tau_jac', 'tau_jac_censor', 'tau_jac_grid', 'tau_jac_grid_censor', 'tau_bal', 'tau_bal_grid', 'beta_max', 'kappa',
                            'borda_spread', 'p_l1_uniform_edge', 'u_star_edge', 'tau_jac_sign_changes', 'fp_failures'):
                    u[key] = th.get(key)
                u['cont_inside'] = bool(u['tau_jac'] and lo < u['tau_jac'] < hi)
                units.append(u)
    # ---- agreement
    def share(rows, key='agree'):
        return dict(units=len(rows), agree=sum(bool(r[key]) for r in rows), share=(sum(bool(r[key]) for r in rows) / len(rows)) if rows else None)
    agreement = {}
    for lam in LAMS:
        allu = [u for u in units if u['lam'] == lam]
        prim = [u for u in allu if u['determined'] and u['window_observed']]
        agreement[f'lam={lam}'] = dict(
            primary_window_observed=share(prim), strict_all_units=share(allu),
            no_window_observed=share([u for u in allu if u['determined'] and not u['window_observed']]),
            undetermined=sum(not u['determined'] for u in allu), theory_failures=sum(not u['theory_ok'] for u in allu),
            continuum_edge_inside_bracket=share(prim, 'cont_inside'), full_vector=share(allu, 'full_vector_agree'),
            non_monotone_measured=sum(u['theory_ok'] and not u['monotone'] for u in allu),
            by_panel={p: share([u for u in prim if u['panel'] == p]) for p in ('F1', 'F4', 'n23', 'n16b')},
            by_family={f: share([u for u in prim if u['family'] == f]) for f in sorted({u['family'] for u in prim})},
            by_n={str(n): share([u for u in prim if u['n'] == n]) for n in sorted({u['n'] for u in prim})})
    # ---- regressions (lambda = 1 primary; all lambda secondary)
    regs = {}; jobs = []
    keep = ('mid', 'tau_jac', 'tau_jac_grid', 'tau_bal', 'tau_bal_grid', 'log_lo', 'log_hi')
    base = lambda lam: [{k: u[k] for k in keep} | dict(n=u['n'], family=u['family'], panel=u['panel'])
                        for u in units if (lam is None or u['lam'] == lam) and u['determined'] and u['window_observed']]
    for lab, lam, preds in (('lam=1', 1., ('tau_jac', 'tau_jac_grid', 'tau_bal', 'tau_bal_grid')), ('all_lam', None, ('tau_jac', 'tau_bal'))):
        rows = base(lam)
        for pred in preds:
            jobs.append((lab, pred, 'pooled', None, rows))
            for n in sorted({u['n'] for u in rows}): jobs.append((lab, pred, 'by_n', str(n), [u for u in rows if u['n'] == n]))
            for f in sorted({u['family'] for u in rows}): jobs.append((lab, pred, 'by_family', f, [u for u in rows if u['family'] == f]))
            for p in ('F1', 'F4', 'n23', 'n16b'): jobs.append((lab, pred, 'by_panel', p, [u for u in rows if u['panel'] == p]))
    with ProcessPoolExecutor(WORKERS[0]) as pool:
        futs = [(j[:4], pool.submit(regress_job, j[4], j[1], i)) for i, j in enumerate(jobs)]
        for (lab, pred, grp, key), f in futs:
            r = f.result(); slot = regs.setdefault(lab, {}).setdefault(pred, {})
            if grp == 'pooled': slot['pooled'] = r
            else: slot.setdefault(grp, {})[key] = r
    # ---- balanced formula against the Jacobian edge (unique matrices)
    uniq = {}
    for u in units:
        if u['theory_ok'] and (u['hash'], u['lam']) not in uniq: uniq[(u['hash'], u['lam'])] = u
    formula = {}
    for lam in LAMS:
        tr = [u for u in uniq.values() if u['lam'] == lam]
        has = [u for u in tr if u['tau_jac'] and u['tau_jac'] > 0 and u['tau_jac_censor'] is None]
        rel = np.array([abs(u['tau_bal'] - u['tau_jac']) / u['tau_jac'] for u in has])
        none = [u for u in tr if u['tau_jac_censor'] == 'below_scan']
        def med(rows):
            v = [abs(u['tau_bal'] - u['tau_jac']) / u['tau_jac'] for u in rows]; return dict(matrices=len(v), median_rel_error=float(np.median(v)) if v else None)
        corr = {}
        if len(has) > 3:
            from scipy.stats import spearmanr
            lr = np.log10(np.maximum(rel, 1e-16))
            for key in ('kappa', 'borda_spread', 'p_l1_uniform_edge', 'n'):
                v = np.array([u[key] if u.get(key) is not None else np.nan for u in has], float); ok = np.isfinite(v)
                corr[key] = float(spearmanr(v[ok], lr[ok]).correlation) if ok.sum() > 3 else None
        formula[f'lam={lam}'] = dict(matrices_with_edge=len(has), median_rel_error=float(np.median(rel)) if len(rel) else None,
                                     quantiles_rel_error=np.percentile(rel, [10, 25, 50, 75, 90]).tolist() if len(rel) else None,
                                     median_signed_log10_ratio=float(np.median(np.log10([u['tau_bal'] / u['tau_jac'] for u in has]))) if has else None,
                                     share_within_10pct=float(np.mean(rel <= .1)) if len(rel) else None,
                                     no_window_matrices=len(none), false_window_share=float(np.mean([u['tau_bal'] > 1e-3 for u in none])) if none else None,
                                     above_scan=sum(u['tau_jac_censor'] == 'above_scan' for u in tr),
                                     spearman_log_rel_error=corr,
                                     by_family={f: med([u for u in has if u['family'] == f]) for f in sorted({u['family'] for u in has})},
                                     by_n={str(n): med([u for u in has if u['n'] == n]) for n in sorted({u['n'] for u in has})})
    # D1 check: tau_jac(lam)/tau_jac(1) against lam
    d1 = []
    for (h, lam), u in uniq.items():
        one = uniq.get((h, 1.))
        if lam < 1 and one and u['tau_jac'] and one['tau_jac'] and u['tau_jac_censor'] is None and one['tau_jac_censor'] is None:
            d1.append(u['tau_jac'] / one['tau_jac'] / lam)
    xc = np.array([x[2] for x in xcheck])
    return units, dict(agreement=agreement, regressions=regs, balanced_formula=formula,
                       d1_ratio_over_lambda=dict(count=len(d1), median=float(np.median(d1)) if d1 else None,
                                                 q05_q95=np.percentile(d1, [5, 95]).tolist() if d1 else None),
                       rate_crosscheck=dict(cells=len(xc), median_rel_diff=float(np.median(xc)) if len(xc) else None,
                                            share_rel_diff_below_1e_6=float(np.mean(xc < 1e-6)) if len(xc) else None,
                                            by_panel={p: float(np.median([x[2] for x in xcheck if x[0] == p])) for p in {x[0] for x in xcheck}},
                                            worst_matrices=sorted({(x[0], x[1]) for x in xcheck if x[2] > 1e-3})[:50],
                                            matrices_with_mismatch=len({(x[0], x[1]) for x in xcheck if x[2] > 1e-3})))


def run_theory(tasks, workers, label):
    done = []
    with ProcessPoolExecutor(workers) as pool:
        futs = [pool.submit(theory_unit, t) for t in tasks]
        for i, f in enumerate(as_completed(futs)):
            done.append(f.result())
            if i % 200 == 0: progress(.4 + .45 * i / len(futs), theory_units=i, of=len(futs), stage=label)
    return done


def main_read(args):
    t0 = time.monotonic(); out = out_dir(); progress(0, stage='start'); WORKERS[0] = args.workers
    readers = dict(F1=read_f1, F4=read_f4, n23=read_n23, n16b=read_n16b)
    panels, failures = [], {}
    with ThreadPoolExecutor(4) as pool:
        futs = {pool.submit(readers[k]): k for k in args.panels}
        for f in as_completed(futs):
            try: panels.append(f.result())
            except Exception: failures[futs[f]] = traceback.format_exc()[-1500:]
    if failures: (out / 'reader-failures.json').write_text(json.dumps(failures, indent=1))
    if not panels: raise RuntimeError(f'no panel could be read: {failures}')
    progress(.35, panels_read=[p['panel'] for p in panels], failed=list(failures))
    if args.max_matrices:   # smoke only: keep the first K matrices of each panel (sorted by size, largest first kept too)
        for p in panels:
            keys = sorted(p['mats'], key=lambda k: len(p['mats'][k]['P']))
            pick = set(keys[:args.max_matrices]) | set(keys[-2:])
            p['mats'] = {k: v for k, v in p['mats'].items() if k in pick}
    tasks, seen = [], set()
    for p in panels:
        for mid, meta in p['mats'].items():
            meta['hash'] = phash(meta['P'])
            for lam in LAMS:
                if (meta['hash'], lam) in seen: continue
                seen.add((meta['hash'], lam)); tasks.append(dict(mid=meta['hash'], P=meta['P'], lam=lam, wall=args.unit_wall))
    tasks.sort(key=lambda t: (-len(t['P']), t['mid'], t['lam']))   # big Arena matrices first; deterministic for sharding
    if args.shard is not None:   # theory shard: units shard, shard+of, ... -> exchange prefix, no analysis
        mine = tasks[args.shard::args.of]
        trows = run_theory(mine, args.workers, f'theory shard {args.shard}/{args.of}')
        import fsspec
        body = gzip.compress('\n'.join(json.dumps(t, default=lambda o: o.tolist()) for t in trows).encode())
        with fsspec.open(f'{args.exchange.rstrip("/")}/theory-{args.shard}-of-{args.of}.jsonl.gz', 'wb') as f: f.write(body)
        failed = sum(not t.get('ok') for t in trows)
        metrics = dict(shard_units=len(trows), shard_failed_units=failed, total_units=len(tasks),
                       label_agreement=None, jacobian_edge_agreement_share=None, balanced_formula_median_rel_error=None)
        (out / 'result.json').write_text(json.dumps(d.clean(dict(metrics=metrics, state={k: None for k in STATE},
            cost=args.chips * (time.monotonic() - t0) / 3600, tracking_url='')), indent=1))
        progress(1., **metrics)
        if not trows or failed == len(trows): raise SystemExit('shard produced no theory units')
        return
    if args.exchange:            # final read: wait for every shard, then merge
        import fsspec
        fs, root = fsspec.core.url_to_fs(args.exchange.rstrip('/'))
        names = [f'{root}/theory-{i}-of-{args.of}.jsonl.gz' for i in range(args.of)]
        deadline = time.monotonic() + args.wait_h * 3600
        while True:
            have = [n for n in names if fs.exists(n)]
            if len(have) == len(names): break
            if time.monotonic() > deadline: raise SystemExit(f'shards missing after {args.wait_h} h: {sorted(set(names) - set(have))}')
            progress(.36, shards_present=len(have), of=len(names)); time.sleep(60)
        trows = []
        for n in names:
            with fs.open(n, 'rb') as f: trows += [json.loads(l) for l in gzip.decompress(f.read()).decode().splitlines() if l.strip()]
        need = {(t['mid'], t['lam']) for t in tasks}; got = {(t['mid'], t['lam']) for t in trows}
        if need - got: raise SystemExit(f'{len(need - got)} theory units missing from shards, e.g. {sorted(need - got)[:3]}')
        trows = [t for t in trows if (t['mid'], t['lam']) in need]
    else:
        trows = run_theory(tasks, args.workers, 'theory')
    theory = {(t['mid'], t['lam']): t for t in trows}
    units, summary = analyse(panels, theory, out)
    fam_of = {}
    for p in panels:
        for mid, meta in p['mats'].items(): fam_of.setdefault(meta['hash'], meta['family'])
    trows_slim = []
    for t in trows:
        t = {k: v for k, v in t.items() if k != 'meas'}; t['family'] = fam_of.get(t['mid']); t['tau_jac'] = t.get('tau_jac'); trows_slim.append(t)
    figure(units, [dict(t, kappa=t.get('kappa'), tau_bal=t.get('tau_bal')) for t in trows_slim if t.get('ok')], out)
    # ---- tables
    import csv
    cols = ['panel', 'mid', 'identity', 'family', 'source', 'n', 'lam', 'branch', 'hash', 'theory_ok', 'measured', 'jacobian_grid', 'determined',
            'window_observed', 'monotone', 'edge_index_measured', 'edge_index_jacobian', 'agree', 'full_vector_agree', 'lo', 'hi', 'tau_jac', 'tau_jac_censor',
            'tau_jac_grid', 'tau_jac_grid_censor', 'cont_inside', 'tau_bal', 'tau_bal_grid', 'beta_max', 'kappa', 'borda_spread', 'p_l1_uniform_edge',
            'u_star_edge', 'tau_jac_sign_changes', 'jacobian_neutral_any', 'tau_dependent']
    with (out / 'n103-edges.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, cols, extrasaction='ignore'); w.writeheader()
        for u in units: w.writerow({k: u.get(k) for k in cols})
    with gzip.open(out / 'n103-theory-units.jsonl.gz', 'wt') as f:
        for t in trows: f.write(json.dumps(d.clean({k: v for k, v in t.items()})) + '\n')
    named = {}
    for br in ('n01b', 'n02b', 'n03b', 'n05b', 'n06d', 'n11b'):
        rows = [u for u in units if u.get('branch') == br and u['lam'] == 1.]
        named[br] = dict(units=len(rows), agree=sum(bool(u['agree']) for u in rows), determined=sum(bool(u['determined']) for u in rows),
                         rows=[{k: u.get(k) for k in ('panel', 'mid', 'identity', 'n', 'measured', 'jacobian_grid', 'tau_jac', 'tau_bal', 'agree')} for u in rows][:40])
    named['n02b']['note'] = 'F2/F3 have no saved per-cell tau-grid table in shared results; not in this panel'
    named['n05b']['note'] = 'fixed-point bias question; no window edge exists to compare'
    named['n06d']['note'] = 'averaged-flow question (no on-policy window); not applicable'
    summary['named_branches'] = named
    summary['readers'] = {p['panel']: p['receipt'] for p in panels}; summary['reader_failures'] = list(failures)
    summary['theory'] = dict(units=len(trows), failed=sum(not t.get('ok') for t in trows),
                             failed_examples=[(t['mid'], t['lam'], t.get('error', '')[-300:]) for t in trows if not t.get('ok')][:10],
                             fp_failure_units=sum(bool(t.get('fp_failures')) for t in trows),
                             seconds_median=float(np.median([t['seconds'] for t in trows])), seconds_max=float(max(t['seconds'] for t in trows)))
    (out / 'n103-summary.json').write_text(json.dumps(d.clean(summary), indent=1))
    a1 = summary['agreement']['lam=1.0']; f1 = summary['balanced_formula']['lam=1.0']
    metrics = dict(jacobian_edge_agreement_share=a1['primary_window_observed']['share'],
                   balanced_formula_median_rel_error=f1['median_rel_error'],
                   label_agreement=a1['strict_all_units']['share'],
                   edge_units_primary=a1['primary_window_observed']['units'], edge_units_agree=a1['primary_window_observed']['agree'],
                   strict_units=a1['strict_all_units']['units'], undetermined_units=a1['undetermined'],
                   no_window_units=a1['no_window_observed']['units'], no_window_agree_share=a1['no_window_observed']['share'],
                   continuum_edge_inside_bracket_share=a1['continuum_edge_inside_bracket']['share'],
                   balanced_formula_share_within_10pct=f1['share_within_10pct'], balanced_formula_false_window_share=f1['false_window_share'],
                   balanced_formula_matrices=f1['matrices_with_edge'],
                   slope_jacobian_interval_ml=summary['regressions']['lam=1']['tau_jac']['pooled'].get('interval_ml', {}).get('slope'),
                   slope_balanced_interval_ml=summary['regressions']['lam=1']['tau_bal']['pooled'].get('interval_ml', {}).get('slope'),
                   rate_crosscheck_median_rel_diff=summary['rate_crosscheck']['median_rel_diff'],
                   theory_failed_units=summary['theory']['failed'], panels_failed=len(failures))
    ok = [t for t in trows if t.get('ok')]
    state = dict(exploitability_E0=None, regularized_gap_Etau=None, oscillation_amplitude=None,
                 max_real_eigenvalue=float(np.median([t['rate_tau01'] for t in ok if t['lam'] == 1. and t.get('rate_tau01') is not None])),
                 cyclic_share_kappa=float(np.median([t['kappa'] for t in ok if t['lam'] == 1.])),
                 scope='saved trajectory labels only; no new trajectories')
    cost = args.chips * (time.monotonic() - t0) / 3600
    (out / 'result.json').write_text(json.dumps(d.clean(dict(metrics=metrics, state=state, cost=cost, tracking_url='')), indent=1))
    progress(1., **metrics)
    if failures and args.require_all: raise SystemExit(f'panel reader failures: {list(failures)}')


# ----------------------------------------------------------------------------- control

def main_check(args):
    """Known results: (a) T4(c) edges for F1 n = 3, 5, 9 (sim/check.py cases) from the Jacobian code path equal 2 lam beta/n;
    (b) frozen-grid alpha edges equal the closed form; (c) a BT matrix has no window at any tau (T4a)."""
    t0 = time.monotonic(); out = out_dir(); checks = []
    for n, c in ((3, .3), (5, .2), (9, .1), (9, .45)):
        P = flow.balanced(n, c)
        for lam in (1., .5):
            th = theory_unit(dict(mid=f'F1-{n}-{c}', P=P, lam=lam, wall=600.))
            beta, bal, balg = balanced_edges(P, lam)
            checks.append(dict(case=f'F1 n={n} c={c} lam={lam}', alpha_star_edge=th.get('alpha_star_edge'), alpha_star_theory=4 * n, tau_jac=th.get('tau_jac'), tau_bal=bal, rel_err=abs(th.get('tau_jac', 0) - bal) / bal,
                               tau_jac_grid=th.get('tau_jac_grid'), tau_bal_grid=balg, rel_err_grid=abs(th.get('tau_jac_grid', 0) - balg) / balg,
                               pass_=bool(th.get('ok')) and abs(th['tau_jac'] - bal) / bal < 1e-3 and abs(th['tau_jac_grid'] - balg) / balg < 1e-3))
    s = np.random.default_rng(0).normal(0, 1., 6); P = 1 / (1 + np.exp(-(s[:, None] - s[None, :])))
    th = theory_unit(dict(mid='BT6', P=P, lam=1., wall=600.))
    checks.append(dict(case='BT n=6 (T4a: no window)', tau_jac=th.get('tau_jac'), censor=th.get('tau_jac_censor'),
                       tau_bal=balanced_edges(P, 1.)[1], pass_=bool(th.get('ok')) and th.get('tau_jac_censor') == 'below_scan'))
    passed = all(c['pass_'] for c in checks)
    (out / 'control.json').write_text(json.dumps(d.clean(checks), indent=1)); print(json.dumps(d.clean(checks), indent=1))
    worst = max(c.get('rel_err', 0) for c in checks)
    (out / 'result.json').write_text(json.dumps(d.clean(dict(metrics=dict(control_pass=int(passed), max_rel_err_f1_edge=worst, label_agreement=float(passed)),
        state=dict(exploitability_E0=None, regularized_gap_Etau=None, max_real_eigenvalue=None, oscillation_amplitude=None, cyclic_share_kappa=1.),
        cost=(time.monotonic() - t0) / 3600, tracking_url='')), indent=1))
    progress(1., control_pass=int(passed))
    if not passed: raise SystemExit('control failed')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['check', 'read'])
    ap.add_argument('--panels', nargs='+', default=['F1', 'F4', 'n23', 'n16b']); ap.add_argument('--workers', type=int, default=62)
    ap.add_argument('--chips', type=int, default=8); ap.add_argument('--unit-wall', type=float, default=300.)
    ap.add_argument('--require-all', action='store_true'); ap.add_argument('--max-matrices', type=int, default=0)
    ap.add_argument('--shard', type=int, default=None); ap.add_argument('--of', type=int, default=1)
    ap.add_argument('--exchange', default=''); ap.add_argument('--wait-h', type=float, default=3.)
    a = ap.parse_args()
    (main_check if a.mode == 'check' else main_read)(a)


if __name__ == '__main__':
    main()
