"""n10b: latent voter groups in Arena votes.

Two levels of latent mixture of Bradley-Terry (BT) models, fitted by direct
optimization of the mixture log-likelihood (L-BFGS, then a trust-region Newton
polish with finite-difference Hessian-vector products), never by EM alone.

* unit = one Arena voter (140k: evaluation_session_id, 100k: judge_hash).
  All votes of a voter share one latent component. This is the "latent voter
  group" model. Cluster assignment of a voter uses one half of its votes and the
  cyclic share is measured on the other half (cross-fitting), so the clusters
  cannot select the outcomes they are scored on.
* unit = one vote (the r0990 / q0026 model on the r0790 merged pool). Every vote
  draws its component independently, so this only asks whether a BT mixture
  represents the pooled P better than BT; it carries no voter identity.

Parameters: softmax weights (last logit fixed at 0) and centered utilities
r_k = B z_k, B an orthonormal basis of the sum-zero subspace. A fit converges
when ||grad||_2 < 1e-6 (mean per-vote loss) and the relative loss change of the
last accepted step is < 1e-10.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, log_softmax
from scipy.sparse.csgraph import connected_components
from .experiment import write_json as _write_json, progress, WINNER_OUTCOMES, clean
from .core import fit_bt
from .graph import Graph, graph_summary, contrast

def finite(x):
    if isinstance(x, dict): return {k: finite(v) for k, v in x.items()}
    if isinstance(x, list): return [finite(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x): return None
    return x


def write_json(path, obj):
    _write_json(path, finite(clean(obj)))


GTOL = 1e-6
RTOL = 1e-10
THRESHOLD = 0.9
THRESHOLD_NOW = [THRESHOLD]


def sum_zero_basis(d):
    q, _ = np.linalg.qr(np.eye(d)[:, :-1] - 1.0 / d)
    return q[:, :d - 1]


class Mixture:
    """Rows (unit, i, j, y, wt); unit multiplicity mult. y in {0,1}."""

    def __init__(self, unit, i, j, y, wt, mult, d):
        self.unit = np.asarray(unit, np.int64); self.i = np.asarray(i, np.int64)
        self.j = np.asarray(j, np.int64); self.y = np.asarray(y, float)
        self.wt = np.asarray(wt, float); self.mult = np.asarray(mult, float)
        self.U = len(self.mult); self.d = d
        self.rowmult = self.mult[self.unit] * self.wt
        self.N = float(self.rowmult.sum()); self.M = float(self.mult.sum())
        self.B = sum_zero_basis(d)

    def size(self, k):
        return k - 1 + k * (self.d - 1)

    def unpack(self, x, k):
        alpha = np.append(x[:k - 1], 0.0)
        z = x[k - 1:].reshape(k, self.d - 1)
        return alpha, z @ self.B.T

    def pack(self, alpha, r):
        alpha = np.asarray(alpha, float); r = np.asarray(r, float)
        r = r - r.mean(axis=1, keepdims=True)
        return np.concatenate([alpha[:-1] - alpha[-1], (r @ self.B).ravel()])

    def unit_loglik(self, r):
        s = r[:, self.i] - r[:, self.j]
        lp = -np.logaddexp(0.0, -(2 * self.y - 1) * s)
        ell = np.stack([np.bincount(self.unit, self.wt * lp[c], minlength=self.U) for c in range(len(r))])
        return ell, s

    def posterior(self, alpha, r):
        ell, _ = self.unit_loglik(r)
        m = log_softmax(alpha)[:, None] + ell
        return np.exp(m - logsumexp(m, axis=0))

    def loss(self, x, k):
        alpha, r = self.unpack(x, k)
        ell, _ = self.unit_loglik(r)
        lse = logsumexp(log_softmax(alpha)[:, None] + ell, axis=0)
        return float(-(self.mult @ lse) / self.N)

    def value_and_grad(self, x, k):
        alpha, r = self.unpack(x, k)
        ell, s = self.unit_loglik(r)
        m = log_softmax(alpha)[:, None] + ell
        lse = logsumexp(m, axis=0)
        gamma = np.exp(m - lse)
        loss = float(-(self.mult @ lse) / self.N)
        pi = np.exp(log_softmax(alpha))
        dalpha = -(gamma @ self.mult - pi * self.M) / self.N
        coef = -(self.rowmult * gamma[:, self.unit] * (self.y - expit(s))) / self.N
        gr = np.stack([np.bincount(self.i, coef[c], minlength=self.d) - np.bincount(self.j, coef[c], minlength=self.d)
                       for c in range(k)])
        return loss, np.concatenate([dalpha[:k - 1], (gr @ self.B).ravel()])

    def weighted_counts(self, weights):
        """Per-component BT counts W (wins of i over j) and N for EM."""
        d = self.d; rw = weights[self.unit] * self.rowmult
        a = self.i * d + self.j; b = self.j * d + self.i
        W = (np.bincount(a, rw * self.y, d * d) + np.bincount(b, rw * (1 - self.y), d * d)).reshape(d, d)
        N = (np.bincount(a, rw, d * d) + np.bincount(b, rw, d * d)).reshape(d, d)
        return W, N


def em(model, alpha, r, iters):
    """Plain EM, used only to produce starting points."""
    r = np.array(r, float); k = len(r)
    for _ in range(iters):
        gamma = model.posterior(alpha, r)
        pi = np.clip(gamma @ model.mult / model.M, 1e-12, None)
        alpha = np.log(pi)
        for c in range(k):
            W, N = model.weighted_counts(gamma[c])
            try:
                r[c] = fit_bt(W, N, initial=r[c])['r']
            except RuntimeError:
                sub = Mixture(model.unit, model.i, model.j, model.y, model.wt * gamma[c][model.unit],
                              model.mult, model.d)
                res = minimize(sub.value_and_grad, sub.pack([0.], r[c:c + 1]), args=(1,), jac=True,
                               method='L-BFGS-B', options={'maxiter': 200})
                r[c] = sub.unpack(res.x, 1)[1][0]
    return alpha, r


def hessp_fd(model, k):
    def hessp(x, v):
        nv = np.linalg.norm(v)
        if nv == 0: return np.zeros_like(v)
        h = 1e-5 / nv
        return (model.value_and_grad(x + h * v, k)[1] - model.value_and_grad(x - h * v, k)[1]) / (2 * h)
    return hessp


def optimize(model, k, x0, maxiter=20000, polish_iter=300, deadline=None):
    """Direct L-BFGS on the mixture likelihood, then trust-krylov polish if needed."""
    trace = []
    cache = {}

    def f(x):
        key = x.tobytes()
        if key not in cache:
            if len(cache) > 8: cache.clear()
            cache[key] = model.value_and_grad(x, k)
        return cache[key]

    def record(xk, *a):
        trace.append(f(np.asarray(xk))[0])
        if deadline and time.time() > deadline: raise StopIteration

    trace.append(f(x0)[0])
    x = x0; phases = []
    try:
        res = minimize(f, x0, jac=True, method='L-BFGS-B', callback=record,
                       options={'maxiter': maxiter, 'maxfun': 3 * maxiter, 'maxcor': 30,
                                'gtol': 1e-12, 'ftol': 1e-16, 'maxls': 50})
        x = res.x; phases.append({'method': 'L-BFGS-B', 'iterations': int(res.nit), 'message': str(res.message)})
    except StopIteration:
        phases.append({'method': 'L-BFGS-B', 'message': 'deadline'})
    def status(x):
        loss, g = f(x)
        rel = abs(trace[-2] - trace[-1]) / abs(trace[-1]) if len(trace) >= 2 else 1.0
        return loss, float(np.linalg.norm(g)), float(rel)
    loss, gnorm, rel = status(x)
    if not (gnorm < GTOL and rel < RTOL) and not (deadline and time.time() > deadline):
        try:
            res = minimize(lambda z: f(z)[0], x, jac=lambda z: f(z)[1], hessp=hessp_fd(model, k),
                           method='trust-krylov', callback=record,
                           options={'gtol': 1e-9, 'maxiter': polish_iter})
            if res.fun <= loss: x = res.x
            phases.append({'method': 'trust-krylov', 'iterations': int(res.nit), 'message': str(res.message)})
        except StopIteration:
            phases.append({'method': 'trust-krylov', 'message': 'deadline'})
        except Exception as error:  # polish failure is reported, never hidden
            phases.append({'method': 'trust-krylov', 'message': f'error: {error!r}'})
        loss, gnorm, rel = status(x)
    alpha, r = model.unpack(x, k)
    return {'x': x, 'loss': loss, 'gradient_norm': gnorm, 'relative_change': rel,
            'converged': bool(gnorm < GTOL and rel < RTOL), 'phases': phases,
            'weights': np.exp(log_softmax(alpha)), 'utility_range': float(np.ptp(r, axis=1).max()),
            'trace_tail': trace[-5:]}


# ----------------------------------------------------------------------------- data

class Data:
    """Votes: columns unit, i, j, outcome (0 win of i, 1 tie, 2 win of j), with i<j."""

    def __init__(self, votes, models, level):
        self.votes = votes.reset_index(drop=True); self.models = list(models); self.level = level
        self.d = len(self.models)

    def model(self, mask=None):
        v = self.votes if mask is None else self.votes[mask]
        if self.level == 'vote':
            e = v.i.to_numpy() * self.d + v.j.to_numpy()
            score = np.where(v.outcome.to_numpy() == 0, 1., np.where(v.outcome.to_numpy() == 1, .5, 0.))
            key, inv = np.unique(e, return_inverse=True)
            wins = np.bincount(inv, score); n = np.bincount(inv).astype(float)
            i, j = key // self.d, key % self.d
            units = np.arange(2 * len(key))
            return Mixture(units, np.r_[i, i], np.r_[j, j], np.r_[np.ones(len(key)), np.zeros(len(key))],
                           np.ones(2 * len(key)), np.r_[wins, n - wins], self.d)
        o = v.outcome.to_numpy(); u = v.unit.to_numpy(); i = v.i.to_numpy(); j = v.j.to_numpy()
        tie = o == 1
        rows = pd.DataFrame({'unit': np.r_[u, u[tie]], 'i': np.r_[i, i[tie]], 'j': np.r_[j, j[tie]],
                             'y': np.r_[np.where(o == 2, 0., 1.), np.zeros(tie.sum())],
                             'wt': np.r_[np.where(tie, .5, 1.), np.full(tie.sum(), .5)]})
        rows = rows.groupby(['unit', 'i', 'j', 'y'], as_index=False).wt.sum()
        uniq, code = np.unique(rows.unit.to_numpy(), return_inverse=True)
        m = Mixture(code, rows.i, rows.j, rows.y, rows.wt, np.ones(len(uniq)), self.d)
        m.unit_ids = uniq
        return m


def restrict_pooled_graph(votes, models, minimum=50):
    """Pooled edges with >= minimum votes, largest connected component."""
    d = len(models)
    n = np.zeros((d, d)); np.add.at(n, (votes.i.to_numpy(), votes.j.to_numpy()), 1)
    keep = (n + n.T) >= minimum
    _, labels = connected_components(keep, directed=False)
    sizes = np.bincount(labels); big = np.flatnonzero(labels == np.argmax(sizes))
    big = big[keep[np.ix_(big, big)].any(axis=1)]
    remap = -np.ones(d, int); remap[big] = np.arange(len(big))
    ok = keep[votes.i, votes.j] & (remap[votes.i] >= 0) & (remap[votes.j] >= 0)
    v = votes[ok].copy(); v['i'] = remap[v.i]; v['j'] = remap[v.j]
    return v, [models[k] for k in big]


def load_voter_votes(out, releases=('140k', '100k')):
    """140k (evaluation_session_id) and 100k (judge_hash), pinned revisions."""
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq
    from .graph_data import RELEASES
    spec = {'140k': ('evaluation_session_id', 'id'), '100k': ('judge_hash', 'question_id')}
    spec = {k: v for k, v in spec.items() if k in releases}
    frames = []; audit = {}
    for name, (voter_col, id_col) in spec.items():
        repo, revision = RELEASES[name]
        info = HfApi(token=False).dataset_info(repo, revision=revision)
        if info.gated: raise RuntimeError(f'Gated release {repo}; no acceptance allowed')
        paths = sorted(x.rfilename for x in info.siblings if x.rfilename.endswith('.parquet'))
        parts = []
        for path in paths:
            local = hf_hub_download(repo, path, revision=revision, repo_type='dataset', token=False)
            names = pq.ParquetFile(local).schema_arrow.names
            cols = [c for c in ['model_a', 'model_b', 'winner', voter_col, id_col, 'anony'] if c in names]
            if voter_col not in cols: raise RuntimeError(f'{repo}:{path} has no {voter_col}')
            parts.append(pq.read_table(local, columns=cols).to_pandas())
        df = pd.concat(parts, ignore_index=True); raw = len(df)
        if 'anony' in df: df = df[df.anony.astype(bool)]
        df = df[df.model_a != df.model_b]
        df = df.drop_duplicates(subset=[id_col]) if id_col in df else df
        w = df.winner.astype(str).str.lower()
        unknown = sorted(set(w) - set(WINNER_OUTCOMES))
        if unknown: raise ValueError(f'Unknown winners in {name}: {unknown}')
        missing = df[voter_col].isna() | (df[voter_col].astype(str).str.len() == 0)
        audit[name] = {'repo': repo, 'revision': revision, 'files': paths, 'raw_rows': raw,
                       'anonymous_distinct_rows': len(df), 'missing_voter_id': int(missing.sum())}
        df = df[~missing]
        a = df.model_a.astype(str).to_numpy(); b = df.model_b.astype(str).to_numpy()
        o = w[~missing].map(WINNER_OUTCOMES).to_numpy()
        rev = a > b
        frames.append(pd.DataFrame({'model_a': np.where(rev, b, a), 'model_b': np.where(rev, a, b),
                                    'outcome': np.where(rev, 2 - o, o),
                                    'voter': name + ':' + df[voter_col].astype(str).to_numpy()}))
    df = pd.concat(frames, ignore_index=True)
    models = sorted(set(df.model_a) | set(df.model_b)); index = {m: k for k, m in enumerate(models)}
    df['i'] = df.model_a.map(index); df['j'] = df.model_b.map(index)
    return df, models, audit


def homogeneous_resample(votes, d, rng):
    """Replace each outcome by a draw from its edge's pooled outcome frequencies."""
    e = votes.i.to_numpy() * d + votes.j.to_numpy()
    out = votes.outcome.to_numpy().copy()
    order = np.argsort(e, kind='stable'); es = e[order]
    starts = np.r_[0, np.flatnonzero(np.diff(es)) + 1, len(es)]
    for a, b in zip(starts[:-1], starts[1:]):
        idx = order[a:b]
        out[idx] = rng.choice(out[idx], size=b - a, replace=True)
    v = votes.copy(); v['outcome'] = out
    return v


def planted_votes(rng, homogeneous=False, d=12, voters=6000, weights=(.6, .4), mean_votes=10):
    u = rng.normal(0, 1.2, (len(weights), d))
    z = rng.choice(len(weights), size=voters, p=weights)
    if homogeneous: z[:] = 0; u[0] = 0  # one component, ties of quality removed below
    rows = []
    counts = 2 + rng.poisson(mean_votes - 2, voters)
    for v in range(voters):
        for _ in range(counts[v]):
            i, j = sorted(rng.choice(d, 2, replace=False))
            p = expit(u[z[v], i] - u[z[v], j]) if not homogeneous else expit(.3 * (i - j))
            rows.append((v, i, j, 0 if rng.random() < p else 2))
    df = pd.DataFrame(rows, columns=['voter', 'i', 'j', 'outcome'])
    return df, [f'm{k}' for k in range(d)], z, u


# ----------------------------------------------------------------------------- fitting

WORKER = None


def init_worker(data, folds, seed):
    global WORKER
    WORKER = {'data': data, 'folds': folds, 'seed': seed, 'models': {}}


def worker_model(fold):
    w = WORKER
    if fold not in w['models']:
        mask = None if fold < 0 else (w['folds'] != fold)
        w['models'][fold] = w['data'].model(mask)
    return w['models'][fold]


def fit_job(job):
    fold, k, start, kind, seed, em_iters, budget = job
    model = worker_model(fold); rng = np.random.default_rng(seed)
    started = time.time()
    if k == 1:
        x0 = np.zeros(model.size(1))
    else:
        W, N = model.weighted_counts(np.ones(model.U))
        base = fit_bt(W, N)['r']
        r = base[None, :] + rng.normal(0, 1.5, (k, model.d)); alpha = np.zeros(k)
        if kind == 'em':
            alpha, r = em(model, alpha, r, em_iters)
        elif kind == 'given':
            alpha, r = start
        x0 = model.pack(alpha, r)
    fit = optimize(model, k, x0, deadline=started + budget)
    fit.update({'fold': fold, 'k': k, 'start_kind': kind, 'seed': seed, 'seconds': time.time() - started})
    return fit


def run_fits(data, ks, restarts, folds, nfolds, seed, workers, em_iters, budget, extra_starts=None, out=None,
             tag='', gate=True):
    """Every fit for every k; returns rows (all restarts) and best fits."""
    rows = []; best = {}; gate_info = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(data, folds, seed)) as ex:
        for k in ks:
            if gate and k >= 4:
                ok = all(best.get((kk, -1), {}).get('converged') for kk in [2, 3])
                gate_info[k] = bool(ok)
                if not ok: continue
            jobs = []
            for fold in [-1] + list(range(nfolds)):
                n = 1 if k == 1 else restarts
                for s in range(n):
                    kind = 'random' if k == 1 or s >= n // 2 else 'em'
                    sd = int(np.random.SeedSequence([seed, k, fold + 1, s]).generate_state(1)[0])
                    jobs.append((fold, k, None, kind, sd, em_iters, budget))
                if k > 1 and fold == -1 and extra_starts and k in extra_starts:
                    for st in extra_starts[k]:
                        jobs.append((fold, k, st, 'given', seed, 0, budget))
            for fit in ex.map(fit_job, jobs):
                rows.append(fit)
            for fold in [-1] + list(range(nfolds)):
                cand = [f for f in rows if f['k'] == k and f['fold'] == fold]
                conv = [f for f in cand if f['converged']]
                b = min(cand, key=lambda f: f['loss'])
                b = dict(b); b['best_overall_converged'] = b['converged']
                b['best_converged'] = min(conv, key=lambda f: f['loss']) if conv else None
                best[(k, fold)] = b
            if out is not None:
                progress(out, .1 + .5 * (ks.index(k) + 1) / len(ks),
                         {f'{tag}k{k}_converged_restarts': int(sum(f['converged'] for f in rows if f['k'] == k)),
                          f'{tag}k{k}_restarts': int(sum(1 for f in rows if f['k'] == k))})
    return rows, best, gate_info


def heldout(data, best, ks, folds, nfolds):
    """Mean held-out per-vote loss over folds; only converged fits are compared."""
    table = {}
    tests = {f: data.model(folds == f) for f in range(nfolds)}
    for k in ks:
        losses = {}
        for f in range(nfolds):
            b = best.get((k, f))
            if not b or not b['best_converged']: continue
            m = tests[f]; losses[f] = (m.loss(b['best_converged']['x'], k), m.N)
        table[k] = losses
    res = {}
    for k in ks:
        if k == 1 or k not in table: continue
        common = sorted(set(table[k]) & set(table.get(1, {})))
        if not common: res[k] = {'heldout_gain': None, 'folds_compared': 0}; continue
        n = np.array([table[k][f][1] for f in common])
        mk = np.array([table[k][f][0] for f in common]); m1 = np.array([table[1][f][0] for f in common])
        res[k] = {'heldout_gain': float(np.average(m1 - mk, weights=n)), 'folds_compared': len(common),
                  'heldout_loss': float(np.average(mk, weights=n)), 'heldout_loss_k1': float(np.average(m1, weights=n)),
                  'per_fold_gain': (m1 - mk).tolist()}
    return res


def fold_labels(data, nfolds, rng):
    if data.level == 'voter':
        uv = np.unique(data.votes.unit)
        lab = dict(zip(uv, rng.integers(0, nfolds, len(uv))))
        return data.votes.unit.map(lab).to_numpy()
    return rng.integers(0, nfolds, len(data.votes))


# ----------------------------------------------------------------------------- cyclic share

def edge_counts(votes, d):
    c = np.zeros((d, d, 3), np.int64)
    np.add.at(c, (votes.i.to_numpy(), votes.j.to_numpy(), votes.outcome.to_numpy()), 1)
    return c


def group_kappa(votes, models, rng, null, minimum=50):
    d = len(models); c = edge_counts(votes, d)
    edges = np.argwhere(c.sum(axis=2) >= minimum)
    nodes = sorted(set(edges.ravel().tolist()))
    if len(nodes) < 3: return None
    remap = {n: k for k, n in enumerate(nodes)}
    local = np.array([[remap[i], remap[j]] for i, j in edges], int)
    counts = c[edges[:, 0], edges[:, 1]]
    g = Graph.build([models[k] for k in nodes], local, counts.sum(axis=1))
    if len(g.triangles) == 0: return None
    s = graph_summary(g, counts, rng, null=null)
    s.update({'models': len(nodes), 'edges': len(edges), 'triangles': len(g.triangles)})
    return s, g, counts, edges


def weighted_excess(votes, groups, models, rng, null):
    """groups: list of voter-id arrays. Vote-weighted kappa_excess over supported groups."""
    vals = []; wts = []; rows = []
    for members in groups:
        sub = votes[votes.unit.isin(members)]
        res = group_kappa(sub, models, rng, null)
        if res is None: rows.append(None); continue
        s = res[0]; vals.append(s['kappa_excess']); wts.append(s['votes'])
        rows.append({k: s[k] for k in ['kappa', 'kappa_null_mean', 'kappa_excess', 'votes', 'models', 'edges',
                                       'triangles', 'bt_loss_excess']})
    if not vals: return None, rows
    return float(np.average(vals, weights=wts)), rows


KAPPA_CTX = None


def kappa_init(ctx):
    global KAPPA_CTX
    KAPPA_CTX = ctx


def random_split_job(seed):
    votes, members, sizes, models, null = KAPPA_CTX['votes'], KAPPA_CTX['members'], KAPPA_CTX['sizes'], \
        KAPPA_CTX['models'], KAPPA_CTX['null']
    rng = np.random.default_rng(seed)
    perm = rng.permutation(members)
    groups = np.split(perm, np.cumsum(sizes)[:-1])
    value, rows = weighted_excess(votes, groups, models, rng, null)
    return value


def bootstrap_job(seed):
    """Resample assigned voters with replacement, keep labels; gain = random - cluster."""
    votes, labels, models, null = KAPPA_CTX['votes'], KAPPA_CTX['labels'], KAPPA_CTX['models'], KAPPA_CTX['null']
    rng = np.random.default_rng(seed)
    order, start, cnt, uniq = KAPPA_CTX['index']
    pos = rng.integers(0, len(uniq), len(uniq))
    # Duplicate voters get fresh ids so their votes count twice.
    n = cnt[pos]; total = int(n.sum())
    rows = order[np.repeat(start[pos] - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(total)]
    vb = votes.iloc[rows].copy(); vb['unit'] = np.repeat(np.arange(len(pos)), n)
    lab = np.array([labels[u] for u in uniq[pos]])
    k = max(lab) + 1
    clusters = [np.flatnonzero(lab == c) for c in range(k)]
    cv, _ = weighted_excess(vb, clusters, models, rng, null)
    sizes = [len(c) for c in clusters]
    perm = rng.permutation(len(pos)); groups = np.split(perm, np.cumsum(sizes)[:-1])
    rv, _ = weighted_excess(vb, groups, models, rng, null)
    if cv is None or rv is None: return None
    return rv - cv


def cluster_analysis(votes, models, labels, rng, workers, splits, boots, null):
    """labels: dict voter -> cluster for assigned voters. votes: the scoring half."""
    k = max(labels.values()) + 1 if labels else 0
    v = votes[votes.unit.isin(list(labels.keys()))]
    clusters = [np.array([u for u, c in labels.items() if c == a]) for a in range(k)]
    clusters = [c for c in clusters if len(c)]
    cvalue, crows = weighted_excess(v, clusters, models, rng, null)
    out = {'clusters': [{'voters': int(len(c)), 'votes': int(v.unit.isin(c).sum()), 'kappa': r}
                        for c, r in zip(clusters, crows)],
           'cluster_kappa_excess': cvalue}
    if cvalue is None: return out
    members = np.concatenate(clusters); sizes = [len(c) for c in clusters]
    order = np.argsort(v.unit.to_numpy(), kind='stable')
    uniq, start, cnt = np.unique(v.unit.to_numpy()[order], return_index=True, return_counts=True)
    ctx = {'votes': v, 'members': members, 'sizes': sizes, 'models': models, 'null': null,
           'labels': {u: a for a, c in enumerate(clusters) for u in c}, 'index': (order, start, cnt, uniq)}
    seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(int(rng.integers(2**31))).spawn(splits + boots)]
    with ProcessPoolExecutor(max_workers=workers, initializer=kappa_init, initargs=(ctx,)) as ex:
        rand = [x for x in ex.map(random_split_job, seeds[:splits]) if x is not None]
        boot = [x for x in ex.map(bootstrap_job, seeds[splits:]) if x is not None]
    # Pooled-matched contrast (n10 estimator) on each supported cluster's own graph.
    pooled = []
    for c in clusters:
        res = group_kappa(v[v.unit.isin(c)], models, rng, null)
        if res is None: continue
        s, g, counts, edges = res
        pc = edge_counts(v, len(models))[edges[:, 0], edges[:, 1]]
        con = contrast(g, counts, pc, rng, null=null, matched=32)
        pooled.append((con['heterogeneity_gain'], s['votes']))
    rand = np.array(rand)
    out.update({'random_split_kappa_excess_mean': float(rand.mean()) if len(rand) else None,
                'random_split_kappa_excess_sd': float(rand.std(ddof=1)) if len(rand) > 1 else None,
                'random_splits': int(len(rand)),
                'heterogeneity_gain': float(rand.mean() - cvalue) if len(rand) else None,
                'share_random_splits_below_clusters': float(np.mean(rand <= cvalue)) if len(rand) else None,
                'bootstrap_gain_sd': float(np.std(boot, ddof=1)) if len(boot) > 1 else None,
                'bootstrap_gain_mean': float(np.mean(boot)) if boot else None, 'bootstraps': len(boot),
                'pooled_matched_gain': float(np.average([p[0] for p in pooled], weights=[p[1] for p in pooled]))
                if pooled else None})
    return out


def split_halves(votes, rng):
    """Per voter, a random half of its votes is A and the rest B; 1-vote voters drop."""
    counts = votes.groupby('unit').unit.transform('size').to_numpy()
    key = rng.random(len(votes))
    rank = pd.Series(key).groupby(votes.unit.to_numpy()).rank(method='first').to_numpy()
    multi = counts >= 2
    a = multi & (rank <= counts // 2); b = multi & ~a
    return votes[a], votes[b]


def assign(data, votes, fit, k):
    """Hard assignment by posterior > THRESHOLD computed from `votes` only."""
    sub = Data(votes, data.models, 'voter')
    m = sub.model()
    alpha, r = m.unpack(fit['x'], k)
    gamma = m.posterior(alpha, r)
    top = gamma.max(axis=0); arg = gamma.argmax(axis=0)
    ok = top > THRESHOLD_NOW[0]
    return dict(zip(m.unit_ids[ok], arg[ok])), float(ok.mean()), gamma


def voter_kappa_block(data, best, ks, rng, args, out):
    """Cross-fitted and in-sample cluster kappa against random voter splits."""
    rows = {}
    for k in ks:
        if k == 1 or (k, -1) not in best: continue
        b = best[(k, -1)]; fit = b['best_converged'] or b
        res = {'fit_converged': bool(b['best_converged'] is not None)}
        hA, hB = split_halves(data.votes, rng)
        cross = []
        for score, select in [(hB, hA), (hA, hB)]:
            labels, share, _ = assign(data, select, fit, k)
            r = cluster_analysis(score, data.models, labels, rng, args.workers, args.splits, args.boots, args.null)
            r['assigned_voter_share'] = share; cross.append(r)
        res['crossfit'] = cross
        gains = [c['heterogeneity_gain'] for c in cross if c.get('heterogeneity_gain') is not None]
        res['heterogeneity_gain'] = float(np.mean(gains)) if gains else None
        sds = [c['bootstrap_gain_sd'] for c in cross if c.get('bootstrap_gain_sd') is not None]
        res['gain_sd'] = float(np.sqrt(np.mean(np.square(sds)) / max(len(sds), 1))) if sds else None
        labels, share, _ = assign(data, data.votes, fit, k)
        ins = cluster_analysis(data.votes, data.models, labels, rng, args.workers, args.splits, 0, args.null)
        ins['assigned_voter_share'] = share
        res['insample'] = ins; res['heterogeneity_gain_insample'] = ins.get('heterogeneity_gain')
        rows[k] = res
        progress(out, .6 + .3 * k / max(ks), {f'heterogeneity_gain_k{k}': res['heterogeneity_gain']})
    return rows


# ----------------------------------------------------------------------------- modes

def strip(fit):
    return {k: v for k, v in fit.items() if k not in ('x', 'best_converged')}


def fit_table(rows):
    return pd.DataFrame([{k: (json.dumps(v) if isinstance(v, (list, dict)) else v)
                          for k, v in strip(f).items() if k not in ('weights', 'trace_tail')} |
                         {'weights': json.dumps(np.round(f['weights'], 6).tolist())} for f in rows])


def summarize_fits(rows, best, ks, hold, gate_info):
    m = {}
    for k in ks:
        fs = [f for f in rows if f['k'] == k]
        if not fs: continue
        m[f'k{k}_restarts'] = len(fs)
        m[f'k{k}_converged_fraction'] = float(np.mean([f['converged'] for f in fs]))
        b = best.get((k, -1))
        if b:
            m[f'k{k}_full_best_converged'] = int(b['best_overall_converged'])
            m[f'k{k}_full_loss'] = b['loss']; m[f'k{k}_full_gradient_norm'] = b['gradient_norm']
            m[f'k{k}_full_any_converged'] = int(b['best_converged'] is not None)
        if k in hold and hold[k].get('heldout_gain') is not None:
            m[f'mixture{k}_heldout_gain'] = hold[k]['heldout_gain']
            m[f'mixture{k}_folds_compared'] = hold[k]['folds_compared']
    for k, ok in gate_info.items(): m[f'k{k}_gate_passed'] = int(ok)
    return m


def run_level(data, args, out, ks, tag, extra=None):
    rng = np.random.default_rng(args.seed)
    folds = fold_labels(data, args.folds, rng)
    rows, best, gate_info = run_fits(data, ks, args.restarts, folds, args.folds, args.seed, args.workers,
                                     args.em_iters, args.fit_budget, extra, out, tag)
    hold = heldout(data, best, ks, folds, args.folds)
    return rows, best, gate_info, hold


def pooled_kappa(votes, models, rng, null):
    res = group_kappa(votes, models, rng, null)
    return None if res is None else res[0]


def mode_voter(out, args, planted=None):
    t0 = time.time()
    if planted is None:
        df, models, audit = load_voter_votes(out, tuple(args.releases))
        if args.mode == 'voternull':
            rngn = np.random.default_rng(np.random.SeedSequence([args.seed, 777]))
            df = homogeneous_resample(df, len(models), rngn)
    else:
        df, models, audit = planted
    v, models = restrict_pooled_graph(df.rename(columns={'voter': 'unit'}), models)
    per = v.groupby('unit').size()
    support = {'votes': int(len(v)), 'voters': int(len(per)), 'models': len(models),
               'voters_with_2plus': int((per >= 2).sum()), 'votes_from_2plus': int(per[per >= 2].sum()),
               'votes_per_voter_quantiles': per.quantile([.5, .9, .99, 1]).tolist(),
               'voters_with_10plus': int((per >= 10).sum())}
    write_json(out / 'results/10b/voter_support.json', {'support': support, 'audit': audit, 'models': models})
    progress(out, .05, support)
    if getattr(args, 'support_only', False):
        return {k: v for k, v in support.items() if not isinstance(v, list)} | {'heterogeneity_gain': None}, \
            {'support': support, 'audit': audit}
    if support['votes_from_2plus'] < 1000:
        raise RuntimeError(f'Too few votes from multi-vote voters for latent voter groups: {support}')
    codes, uniq = pd.factorize(v.unit)
    v = v.assign(unit=codes)
    data = Data(v[['unit', 'i', 'j', 'outcome']], models, 'voter')
    ks = args.ks
    rows, best, gate_info, hold = run_level(data, args, out, ks, '')
    fit_table(rows).to_csv(out / 'results/10b/voter_fits.csv', index=False)
    rng = np.random.default_rng(np.random.SeedSequence([args.seed, 4242]))
    pk = pooled_kappa(data.votes, models, rng, args.null)
    kap = voter_kappa_block(data, best, [k for k in ks if (k, -1) in best], rng, args, out)
    metrics = summarize_fits(rows, best, ks, hold, gate_info)
    for k, r in kap.items():
        metrics[f'heterogeneity_gain_k{k}'] = r['heterogeneity_gain']
        metrics[f'heterogeneity_gain_insample_k{k}'] = r['heterogeneity_gain_insample']
        metrics[f'gain_sd_k{k}'] = r['gain_sd']
        metrics[f'assigned_voter_share_k{k}'] = float(np.mean([c['assigned_voter_share'] for c in r['crossfit']]))
        pm = [c.get('pooled_matched_gain') for c in r['crossfit'] if c.get('pooled_matched_gain') is not None]
        metrics[f'pooled_matched_gain_k{k}'] = float(np.mean(pm)) if pm else None
    # Primary k: best held-out among converged k >= 2; else k = 2.
    cands = [(hold[k]['heldout_gain'], k) for k in ks if k > 1 and k in hold and hold[k].get('heldout_gain') is not None]
    ksel = max(cands)[1] if cands else 2
    metrics['selected_k'] = ksel
    rule = 'best 5-fold held-out among converged k>=2' if cands else 'k=2 (no converged held-out comparison)'
    metrics['heterogeneity_gain'] = kap.get(ksel, {}).get('heterogeneity_gain')
    if kap.get(ksel, {}).get('gain_sd'):
        g, sd = metrics['heterogeneity_gain'], kap[ksel]['gain_sd']
        from scipy.special import ndtr
        prior = .02; pv = 1 / (1 / prior**2 + 1 / sd**2); pm = pv * g / sd**2
        metrics['posterior_positive_normal_approx'] = float(ndtr(pm / np.sqrt(pv)))
    metrics['cyclic_share_kappa'] = pk['kappa'] if pk else None
    metrics['pooled_kappa_excess'] = pk['kappa_excess'] if pk else None
    metrics['wall_seconds'] = time.time() - t0
    # Collapse: the best fit's components coincide, so posteriors equal the weights and
    # no voter can be assigned. That is a measured outcome (the mixture MLE is BT), not missing data.
    for k in ks:
        if k > 1 and (k, -1) in best:
            b = best[(k, -1)]; fb = b['best_converged'] or b
            z = np.asarray(fb['x'][k - 1:]).reshape(k, -1)
            metrics[f'component_distance_k{k}'] = float(max(np.linalg.norm(z[a] - z[c]) for a in range(k)
                                                            for c in range(a + 1, k)))
    collapsed = all(metrics.get(f'component_distance_k{k}', 0) < 1e-3 for k in ks if k > 1)
    metrics['mixture_collapsed_to_bt'] = int(collapsed)
    detail = {'support': support, 'heldout': {str(k): h for k, h in hold.items()}, 'kappa': kap,
              'gate': gate_info, 'best_fits': {f'{k},{f}': strip(b) | {'x': (b['best_converged'] or b)['x']}
                                               for (k, f), b in best.items() if f == -1}, 'metrics': metrics}
    if metrics['heterogeneity_gain'] is None and not any(m is not None for k, m in metrics.items()
                                                         if k.startswith('heterogeneity_gain_k')):
        write_json(out / 'results/10b/voter_kappa.json', detail)
        if not collapsed:
            raise RuntimeError('No latent cluster had a supported graph (>=3 models, >=1 triangle at >=50 votes/edge)')
        print('Every k>=2 mixture collapsed onto one BT component: no voter can be assigned; heterogeneity_gain undefined',
              flush=True)
        return metrics, {'support': support, 'gate': gate_info, 'selected_k_rule': rule,
                         'outcome': 'mixture MLE equals BT at every k; no latent voter groups to score'}
    detail = {'support': support, 'heldout': {str(k): h for k, h in hold.items()}, 'kappa': kap,
              'gate': gate_info, 'best_fits': {f'{k},{f}': strip(b) | {'x': (b['best_converged'] or b)['x']}
                                               for (k, f), b in best.items() if f == -1}}
    write_json(out / 'results/10b/voter_kappa.json', detail)
    return metrics, {'support': support, 'gate': gate_info, 'selected_k_rule': rule}


def mode_vote(out, args):
    from .graph_experiment import load_data
    t0 = time.time()
    df, models, provenance = load_data(out, args)
    v = df[['i', 'j', 'outcome']].copy(); v['unit'] = np.arange(len(v))
    v, models = restrict_pooled_graph(v, models)
    data = Data(v, models, 'vote')
    extra = {}
    try:  # r0911/r0990 stored EM end points for the full-data fit
        from .graph_experiment import restore
        if restore(out, 'results/10/graph_mixtures.json', args.em_prefix):
            saved = json.loads((out / 'results/10/graph_mixtures.json').read_text())
            index = {m: a for a, m in enumerate(models)}
            for row in saved['rows']:
                k = row['components']
                if k < 2: continue
                old = saved['models']; r = np.zeros((k, len(models)))
                rr = np.array(row['fit']['r']); ok = True
                for a, m in enumerate(old):
                    if m in index: r[:, index[m]] = rr[:, a]
                missing = [m for m in models if m not in old]
                if missing: ok = False
                if ok: extra[k] = [(np.log(np.clip(row['fit']['weights'], 1e-12, None)), r)]
    except Exception as error:
        print('stored EM end points unavailable:', repr(error), flush=True)
    rows, best, gate_info, hold = run_level(data, args, out, args.ks, 'vote_', extra)
    fit_table(rows).to_csv(out / 'results/10b/vote_fits.csv', index=False)
    metrics = summarize_fits(rows, best, args.ks, hold, gate_info)
    metrics.update({'votes': int(len(v)), 'models': len(models), 'r0990_em_starts_used': int(bool(extra)),
                    'heterogeneity_gain': None, 'wall_seconds': time.time() - t0})
    write_json(out / 'results/10b/vote_mixtures.json',
               {'heldout': {str(k): h for k, h in hold.items()}, 'gate': gate_info, 'models': models,
                'best_fits': {f'{k}': strip(b) for (k, f), b in best.items() if f == -1},
                'note': 'vote-level mixture: no voter identity; heterogeneity_gain is not defined at this level'})
    return metrics, {'source_hash': provenance.get('data_hash')}


def mode_planted(out, args):
    rng = np.random.default_rng(args.seed)
    df, models, z, u = planted_votes(rng)
    metrics, state = mode_voter(out, args, planted=(df, models, {'planted': True}))
    detail = json.loads((out / 'results/10b/voter_kappa.json').read_text())
    b = detail['best_fits'].get('2,-1')
    if b:
        w = np.sort(np.array(b['weights']))[::-1]
        metrics['planted_weight_error'] = float(abs(w[0] - .6))
        m = Data(df.rename(columns={'voter': 'unit'}), models, 'voter').model()
        alpha, r = m.unpack(np.array(b['x']), 2)
        g = m.posterior(alpha, r); arg = g.argmax(axis=0); ok = g.max(axis=0) > THRESHOLD
        truth = z[m.unit_ids]
        acc = max(np.mean(arg[ok] == truth[ok]), np.mean(arg[ok] != truth[ok]))
        metrics['planted_assignment_accuracy'] = float(acc)
    (out / 'results/10b').rename(out / 'results/10b_planted')
    (out / 'results/10b').mkdir(parents=True)
    hom, models2, _, _ = planted_votes(np.random.default_rng(args.seed + 1), homogeneous=True)
    m2, _ = mode_voter(out, args, planted=(hom, models2, {'planted': 'homogeneous'}))
    metrics['planted_null_heterogeneity_gain'] = m2['heterogeneity_gain']
    metrics['planted_null_heterogeneity_gain_insample'] = m2.get('heterogeneity_gain_insample_k2')
    (out / 'results/10b').rename(out / 'results/10b_planted_null')
    return metrics, state


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['voter', 'voternull', 'vote', 'planted'], required=True)
    p.add_argument('--ks', type=int, nargs='+', default=[1, 2, 3, 4, 5])
    p.add_argument('--restarts', type=int, default=16); p.add_argument('--folds', type=int, default=5)
    p.add_argument('--em-iters', type=int, default=200); p.add_argument('--fit-budget', type=float, default=1800)
    p.add_argument('--workers', type=int, default=32); p.add_argument('--splits', type=int, default=32)
    p.add_argument('--boots', type=int, default=32); p.add_argument('--null', type=int, default=64)
    p.add_argument('--seed', type=int, default=0); p.add_argument('--support-only', action='store_true')
    p.add_argument('--threshold', type=float, default=THRESHOLD)
    p.add_argument('--releases', nargs='+', default=['140k', '100k'], choices=['140k', '100k'])
    p.add_argument('--cache-prefix', default='gs://marin-us-central1/kaiyuew/research-loop/rloop-73aae347-r0790')
    p.add_argument('--em-prefix', default='gs://marin-us-central1/kaiyuew/research-loop/rloop-73aae347-r0911')
    args = p.parse_args()
    THRESHOLD_NOW[0] = args.threshold
    out = Path(os.environ['LOOP_RUN_DIR']); (out / 'results/10b').mkdir(parents=True, exist_ok=True)
    progress(out, 0, {'mode': args.mode})
    t0 = time.time()
    if args.mode in ('voter', 'voternull'): metrics, state = mode_voter(out, args)
    elif args.mode == 'vote': metrics, state = mode_vote(out, args)
    else: metrics, state = mode_planted(out, args)
    state.update({'exploitability_E0': None, 'regularized_gap_Etau': None, 'max_real_eigenvalue': None,
                  'oscillation_amplitude': None, 'cyclic_share_kappa': metrics.get('cyclic_share_kappa'),
                  'not_applicable': 'R2 latent groups do not simulate policy dynamics', 'mode': args.mode,
                  'convergence_rule': f'||grad||_2<{GTOL} and relative loss change<{RTOL}',
                  'assignment_threshold': THRESHOLD_NOW[0], 'releases': args.releases})
    hours = (time.time() - t0) / 3600
    write_json(out / 'result.json', {'metrics': metrics, 'state': state, 'cost': 0.0, 'tracking_url': '',
                                     'wall_hours': hours})
    progress(out, 1, metrics)


if __name__ == '__main__':
    main()
