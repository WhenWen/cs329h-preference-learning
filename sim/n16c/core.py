"""n16c shared pieces: load the frozen judge snapshot, build single-order and judge-pooled matrices,
and cheap winner/cycle statistics. Numerical work runs on compute hosts only."""
import gzip
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.sparse.csgraph import connected_components

DATA = Path(__file__).parent / 'data'
TOL = 1e-8      # preregistered strict tolerance (as n16)
ROBUST = 1e-3   # tie-sensitivity tolerance (as n16b); bf16 judges produce exact ties
RULES = ('vote', 'vote_first', 'vote_reverse', 'prob', 'prob_first', 'prob_reverse', 'logit', 'logit_first', 'logit_reverse')
PAIRS = (('prob', 'logit'), ('prob_first', 'logit_first'), ('prob_reverse', 'logit_reverse'))   # same order view, two pooling spaces
LATER_JUDGES = {'Qwen/Qwen3.5-122B-A10B', 'Qwen/Qwen3.5-9B+think'}
GROUPS = ('qwen2.5', 'qwen3.5', 'other', 'all', 'family_balanced')


def family(judge):
    if judge.endswith('+think'): return 'thinking'   # thinking-on traces: within-judge only, never pooled with thinking-off
    if judge.startswith('Qwen/Qwen2.5'): return 'qwen2.5'
    if judge.startswith('Qwen/Qwen3.5') or judge.startswith('Qwen/Qwen3.8'): return 'qwen3.5'
    return 'other'


def load():
    path = DATA / 'judge_logits.jsonl.gz'
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    items = {}
    with gzip.open(path, 'rt') as f:
        for line in f:
            r = json.loads(line)
            n = len(r['models']); F = np.zeros((n, n)); R = np.zeros((n, n))
            for (i, j), d1, d2 in zip(r['ij'], r['d_first'], r['d_reverse']):
                F[i, j] = d1; F[j, i] = -d1      # first order: A = i
                R[i, j] = -d2; R[j, i] = d2      # reverse order: A = j
            r['F'] = F; r['R'] = R
            r['fp32'] = (r['pool'] == 'cpu' and r['dtype'] == 'float32')
            items.setdefault((r['dataset'], r['id']), {})[r['judge']] = r
    return items, sha


def judge_views(r):
    F, R = r['F'], r['R']; L = (F + R) / 2
    return {'first': (expit(F), F), 'reverse': (expit(R), R),
            'average': ((expit(F) + expit(R)) / 2, None), 'logit_average': (expit(L), L)}


def member_logits(m, rule):
    return {'logit': (m['F'] + m['R']) / 2, 'logit_first': m['F'], 'logit_reverse': m['R']}[rule]


def hodge(L):
    s = L.mean(1); G = s[:, None] - s[None, :]; return G, L - G


def curl_decomposition(members, judges, rule, w, L_pool):
    """Logit-space pooling: the pooled Hodge residual equals the weighted sum of the judges' own residuals."""
    _, R_pool = hodge(L_pool); Rs = [hodge(member_logits(m, rule))[1] for m in members]
    R_sum = sum(wi * Rj for wi, Rj in zip(w, Rs)); curl_pool = float(np.sum(R_pool ** 2))
    curl_members = float(sum(wi * np.sum(Rj ** 2) for wi, Rj in zip(w, Rs)))
    kap = [float(np.sum(Rj ** 2) / np.sum(member_logits(m, rule) ** 2)) if np.sum(member_logits(m, rule) ** 2) > 1e-24 else 0. for m, Rj in zip(members, Rs)]
    tot = float(np.sum(L_pool ** 2)); kp = curl_pool / tot if tot > 1e-24 else 0.
    contrib = {j: (float(wi * np.sum(Rj * R_pool) / curl_pool) if curl_pool > 1e-24 else None) for j, wi, Rj in zip(judges, w, Rs)}
    return dict(decomposition_error=float(np.max(np.abs(R_pool - R_sum))), curl_pool=curl_pool, curl_members=curl_members,
                curl_retention=(curl_pool / curl_members if curl_members > 1e-24 else None),
                kappa_members_max=max(kap), kappa_members_wmean=float(np.dot(w, kap)),
                kappa_above_all_members=int(kp > max(kap) + 1e-12), curl_contribution=contrib)


def hard(L, tol=TOL):
    V = np.where(L > tol, 1., np.where(L < -tol, 0., .5)); np.fill_diagonal(V, .5); return V


def pool(members, rule, w):
    """members: list of judge records; w: weights summing to one. Returns (P, exact logits or None)."""
    w = np.asarray(w, float)
    if rule.startswith('logit'):
        L = sum(wi * member_logits(m, rule) for wi, m in zip(w, members)); return expit(L), L
    src = {'vote': lambda m: hard((m['F'] + m['R']) / 2), 'vote_first': lambda m: hard(m['F']),
           'vote_reverse': lambda m: hard(m['R']), 'prob': lambda m: expit((m['F'] + m['R']) / 2),
           'prob_first': lambda m: expit(m['F']), 'prob_reverse': lambda m: expit(m['R'])}[rule]
    P = sum(wi * src(m) for wi, m in zip(w, members)); np.fill_diagonal(P, .5)
    return P, None


def group_members(judges, group):
    if group == 'all' or group == 'family_balanced': return sorted(j for j in judges if family(j) != 'thinking')
    return sorted(j for j in judges if family(j) == group)


def group_weights(members, group):
    if group != 'family_balanced': return np.ones(len(members)) / len(members)
    fams = [family(j) for j in members]; nf = len(set(fams))
    return np.array([1. / (nf * fams.count(f)) for f in fams])


_TRI = {}


def fast(P, L=None):
    """Winner / cycle / kappa statistics without the lottery LP, at both tolerances."""
    P = np.asarray(P, float); n = len(P); A = P - .5; off = ~np.eye(n, dtype=bool)
    if n not in _TRI: _TRI[n] = np.array(list(combinations(range(n), 3)))
    t = _TRI[n]; a, b, c = A[t[:, 0], t[:, 1]], A[t[:, 1], t[:, 2]], A[t[:, 2], t[:, 0]]
    out = {}
    for name, tol in (('', TOL), ('_robust', ROBUST)):
        Am = np.where(off, A, np.inf)
        strict = np.flatnonzero(np.all(Am > tol, axis=1)); weak = np.flatnonzero(np.all(Am >= -tol, axis=1))
        tri = int(np.sum(((a > tol) & (b > tol) & (c > tol)) | ((a < -tol) & (b < -tol) & (c < -tol))))
        out['no_condorcet' + name] = int(len(strict) == 0); out['no_weak_condorcet' + name] = int(len(weak) == 0)
        out['triads' + name] = tri; out['cycle' + name] = int(tri > 0)
        out['winner' + name] = 'strict' if len(strict) else ('weak' if len(weak) else 'none')
    if L is None:
        Q = np.clip(P, 1e-7, 1 - 1e-7); L = np.log(Q) - np.log1p(-Q); np.fill_diagonal(L, 0)
    s = L.mean(1); res = L - (s[:, None] - s[None, :]); tot = float(np.sum(L ** 2))
    out['cyclic_share_kappa'] = float(np.sum(res ** 2) / tot) if tot > 1e-24 else 0.
    out['ties_share'] = float(np.mean(np.abs(A[off]) <= TOL))
    return out


def transitive_with_winner(P):
    """Robust: a strict Condorcet winner by more than ROBUST and no robust intransitive triad."""
    f = fast(P); return f['winner_robust'] == 'strict' and not f['cycle_robust']


def interior(P):
    off = ~np.eye(len(P), dtype=bool); return bool(np.all((P[off] > 1e-12) & (P[off] < 1 - 1e-12)))


def candidates(items, mode='all'):
    """Deterministic dynamics candidates: equal-weight soft pools and fp32 single-order judge matrices."""
    pooled, single = [], []
    for (ds, iid), judges in sorted(items.items()):
        if mode in ('mt', 'q35') and ds != 'mt': continue
        if mode == 'all':   # first launch (commit 25be1cd): judges of that snapshot only, so ranks stay reproducible
            judges = {j: r for j, r in judges.items() if j not in LATER_JUDGES}
        for g in GROUPS:
            if mode == 'q35' and g != 'qwen3.5': continue
            mem = group_members(judges, g)
            if len(mem) < 2 or (g == 'family_balanced' and len({family(j) for j in mem}) < 2): continue
            recs = [judges[j] for j in mem]; w = group_weights(mem, g)
            pf, _ = pool(recs, 'prob_first', w); pr, _ = pool(recs, 'prob_reverse', w)
            for rule in ('prob', 'logit', 'prob_first', 'prob_reverse'):
                P, L = pool(recs, rule, w)
                if not interior(P): continue
                f = fast(P, L)
                pooled.append(dict(kind='pooled', dataset=ds, id=iid, group=g, rule=rule, judges=mem, models=recs[0]['models'],
                                   P=P, first=pf if rule != 'logit' else expit(sum(wi * m['F'] for wi, m in zip(w, recs))),
                                   reverse=pr if rule != 'logit' else expit(sum(wi * m['R'] for wi, m in zip(w, recs))),
                                   runs=[judges[j]['run'] for j in mem], **f))
        for j, r in sorted(judges.items()):
            if mode == 'q35':
                if family(j) not in ('qwen3.5', 'thinking'): continue
            elif not r['fp32']: continue
            for view in ('first', 'reverse'):
                P = expit(r['F'] if view == 'first' else r['R'])
                if not interior(P): continue
                f = fast(P, r['F'] if view == 'first' else r['R'])
                single.append(dict(kind='single_order', dataset=ds, id=iid, group=j, rule=view, judges=[j], models=r['models'],
                                   P=P, first=P, reverse=P, runs=[r['run']], **f))
    key = lambda c: (-c['no_weak_condorcet_robust'], -c['cycle_robust'], -c['triads_robust'], -c['cyclic_share_kappa'], c['dataset'], c['id'], c['group'], c['rule'])
    exclude = set()
    if mode == 'q35':   # never repeat a matrix the mt selection already runs
        exclude = {(c['dataset'], c['id'], c['group'], c['rule']) for c in candidates(items, 'mt')}
        pooled = [c for c in pooled if (c['dataset'], c['id'], c['group'], c['rule']) not in exclude]
        single = [c for c in single if (c['dataset'], c['id'], c['group'], c['rule']) not in exclude]
    chosen = []
    for lst, k in ((pooled, 12), (single, 12)) if mode == 'q35' else ((pooled, 24), (single, 24)):
        seen = set(); got = []
        for c in sorted(lst, key=key):
            if (c['dataset'], c['id']) in seen: continue
            seen.add((c['dataset'], c['id'])); got.append(c)
            if len(got) == k: break
        chosen += got
    return chosen
