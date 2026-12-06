"""n16i: compare judge copies (engine x dtype) pair by pair. Pure numpy/scipy; no model code.

A copy is {item_id: {'ij': [[i,j],...], 'd_first': [...], 'd_reverse': [...]}} where d = logit('A') - logit('B')
at the answer slot; first order shows (i as A, j as B), reverse shows (j as A, i as B).
Views, exactly as sim/n16/analysis.order_matrices / position_views:
  average        P_ij = (sigmoid(d_first) + 1 - sigmoid(d_reverse)) / 2   (the scoring unit: share_no_condorcet)
  logit_average  P_ij = sigmoid((d_first - d_reverse) / 2)
Winner status: strict (tol 1e-8, as matrix_stats) and the 1e-3 tie band (sim/n16/early_read.classify).
"""
import gzip, json
from pathlib import Path
import numpy as np
from scipy.special import expit

N = 6
TIE = 1e-3


def load_refs(path='sim/n16i/refs.jsonl.gz'):
    refs = {}
    with gzip.open(path, 'rt') as h:
        for line in h:
            r = json.loads(line)
            refs.setdefault((r['judge'], r['ref']), {})[r['id']] = {'ij': r['ij'], 'd_first': r['d_first'], 'd_reverse': r['d_reverse']}
    return refs


def matrix(rec, view='average', n=N):
    P = np.full((n, n), .5)
    for (i, j), a, b in zip(rec['ij'], rec['d_first'], rec['d_reverse']):
        if view == 'average':
            p = (expit(a) + 1 - expit(b)) / 2
        elif view == 'logit_average':
            p = expit((a - b) / 2)
        elif view == 'first':
            p = expit(a)
        else:
            p = 1 - expit(b)
        P[i, j] = p; P[j, i] = 1 - p
    return P


def flags(P):
    from sim.n16.early_read import classify
    A = P - .5; n = len(P); off = ~np.eye(n, dtype=bool)
    strict = [i for i in range(n) if np.all(A[i][off[i]] > 1e-8)]
    weak = [i for i in range(n) if np.all(A[i][off[i]] >= -1e-8)]
    c = classify(P, TIE)
    return {'no_condorcet': int(not strict), 'no_weak_condorcet': int(not weak), 'winner': strict[0] if strict else None,
            'status_band': c['winner_status'], 'no_condorcet_band': int(c['winner_status'] != 'strict'),
            'cycle_band': int(c['any_cycle']), 'exact_ties': int(np.sum(np.abs(A[np.triu_indices(n, 1)]) <= 1e-8))}


def prevalence(copy, ids=None, view='average'):
    ids = sorted(copy) if ids is None else ids
    f = [flags(matrix(copy[i], view)) for i in ids]
    if not f:
        return {}
    return {'items': len(f), 'share_no_condorcet': float(np.mean([x['no_condorcet'] for x in f])),
            'share_no_weak_condorcet': float(np.mean([x['no_weak_condorcet'] for x in f])),
            'share_no_condorcet_band': float(np.mean([x['no_condorcet_band'] for x in f])),
            'share_cycle_band': float(np.mean([x['cycle_band'] for x in f])),
            'exact_tie_pair_share': float(np.sum([x['exact_ties'] for x in f]) / (15 * len(f)))}


def compare(a, b):
    """Pairwise differences of copy a against reference b on their common items."""
    ids = sorted(set(a) & set(b))
    if not ids:
        return None
    dp_avg, dp_order, dd, flips = [], [], [], {'no_condorcet': 0, 'no_weak_condorcet': 0, 'winner': 0, 'status_band': 0, 'cycle_band': 0}
    for k in ids:
        ra, rb = a[k], b[k]
        ib = {tuple(x): t for t, x in enumerate(rb['ij'])}
        for t, x in enumerate(ra['ij']):
            u = ib[tuple(x)]
            for key in ('d_first', 'd_reverse'):
                dd.append(abs(ra[key][t] - rb[key][u])); dp_order.append(abs(expit(ra[key][t]) - expit(rb[key][u])))
        Pa, Pb = matrix(ra), matrix(rb)
        dp_avg.extend(np.abs(Pa - Pb)[np.triu_indices(N, 1)].tolist())
        fa, fb = flags(Pa), flags(Pb)
        for key in flips:
            flips[key] += int(fa[key] != fb[key])
    pa, pb = prevalence(a, ids), prevalence(b, ids)
    out = {'items': len(ids), 'max_abs_dP_avg': float(np.max(dp_avg)), 'mean_abs_dP_avg': float(np.mean(dp_avg)),
           'max_abs_dP_order': float(np.max(dp_order)), 'mean_abs_dP_order': float(np.mean(dp_order)),
           'max_abs_dlogit': float(np.max(dd)), 'mean_abs_dlogit': float(np.mean(dd)),
           'share_pairs_abs_dP_avg_ge_1e-3': float(np.mean(np.array(dp_avg) >= 1e-3)),
           'matches_within_1e-3': int(float(np.max(dp_avg)) < 1e-3)}
    out.update({f'flips_{k}': v for k, v in flips.items()})
    for k in ('share_no_condorcet', 'share_no_weak_condorcet', 'share_no_condorcet_band', 'share_cycle_band', 'exact_tie_pair_share'):
        out[f'{k}_this'] = pa[k]; out[f'{k}_ref'] = pb[k]
    out['prevalence_gap_this_minus_ref'] = pa['share_no_condorcet'] - pb['share_no_condorcet']
    return out


def self_test():
    rng = np.random.default_rng(0)
    ij = [[i, j] for i in range(N) for j in range(i + 1, N)]
    s = np.arange(N, dtype=float)
    bt = {'x': {'ij': ij, 'd_first': [s[i] - s[j] for i, j in ij], 'd_reverse': [s[j] - s[i] for i, j in ij]}}
    f = flags(matrix(bt['x'])); assert f['no_condorcet'] == 0 and f['winner'] == N - 1 and f['cycle_band'] == 0
    # Pure position bias with equal logit differences in both orders is an exact tie: no strict winner.
    tie = {'x': {'ij': ij, 'd_first': [0.125] * 15, 'd_reverse': [0.125] * 15}}
    f = flags(matrix(tie['x'])); assert f['no_condorcet'] == 1 and f['no_weak_condorcet'] == 0 and f['exact_ties'] == 15
    c = compare(bt, bt); assert c['max_abs_dP_avg'] == 0 and c['matches_within_1e-3'] == 1
    noisy = {'x': {'ij': ij, 'd_first': [v + 1e-6 * rng.standard_normal() for v in bt['x']['d_first']], 'd_reverse': bt['x']['d_reverse']}}
    c = compare(noisy, bt); assert 0 < c['max_abs_dP_avg'] < 1e-5 and c['flips_no_condorcet'] == 0
    return True
