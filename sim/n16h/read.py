"""n16h final read: pools every flow and games shard from the shared summary prefix. Compute hosts only.

Strict denominators are fixed in advance from n16c (sim/n16h/data/matrices.json): every (matrix, tau, alpha) cell that
n16c found definitely unstable on-policy (lam = 1, small start). A missing shard, a fixed-point failure or an unresolved
trajectory counts as a failure in the strict number; resolved-only numbers are reported beside it and never pass a node.
"""
import csv
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from sim.n16h import common as C

FATES = ('converged', 'lock_in', 'oscillating', 'slow', 'error')


def share(rows, expected, key='converged'):
    got = sum(bool(r.get(key)) for r in rows)
    res = [r for r in rows if r.get('resolved')]
    return dict(strict=got / expected if expected else None, numerator=got, denominator=expected, measured=len(rows),
                resolved=len(res), resolved_only=(sum(bool(r.get(key)) for r in res) / len(res)) if res else None)


def main():
    t0 = time.monotonic(); out = Path(os.environ['LOOP_RUN_DIR']); out.mkdir(parents=True, exist_ok=True)
    C.progress(out, 0., phase='listing')
    mats = {m['rank']: m for m in C.matrices()}
    flows = C.list_shared('flow'); games = C.list_shared('games')
    C.progress(out, .3, flow_shards=len(flows), game_shards=len(games))
    expected_shards = C.flow_shards()
    names = {f"r{r:02d}-t{'_'.join(map(str, t))}.json": (r, t) for r, t in expected_shards}
    missing = sorted(set(names) - set(flows))
    if not flows: raise SystemExit('no flow shard summaries found in the shared prefix')
    rows = [row for k, s in flows.items() if k in names for row in s['rows']]
    upper = {r for r, m in mats.items() if m['tau_critical_index'] >= 9}  # tau_critical >= 0.178
    unstable = {(r, t, j) for r, m in mats.items() for (t, a) in m['n16c_unstable_small']['1.0']
                for j in [int(np.argmin(abs(C.ALPHAS - a)))]}
    by = defaultdict(list)
    for r in rows: by[(r['variant'], r.get('lam'), r.get('eta'), r['start'])].append(r)
    def cells(variant, lam=None, eta=None, start='small', subset=None):
        rr = [r for r in by[(variant, lam, eta, start)] if (r['rank'], r['tau_index'], r['alpha_index']) in unstable
              and (subset is None or r['rank'] in subset)]
        exp = sum(1 for (rk, t, j) in unstable if subset is None or rk in subset)
        return rr, exp
    metrics = {}; tables = []
    variants = [('on', l, None) for l in C.LAMS] + [('ema', 1., e) for e in C.ETAS] + [('avg', 1., None)]
    for v, lam, eta in variants:
        for start in ('small', 'large'):
            for sub_name, sub in (('all', None), ('tau_crit_ge_0.18', upper)):
                rr, exp = cells(v, lam, eta, start, sub)
                fc = Counter(r['fate'] for r in rr)
                esc = [r['t_escape'] for r in rr if r.get('t_escape') is not None]
                lock_t = [r['t_end'] for r in rr if r['fate'] == 'lock_in']
                tc = [r['t_l1_1e6'] for r in rr if r.get('t_l1_1e6') is not None]
                s = share(rr, exp)
                tables.append(dict(variant=v, lam=lam, eta=eta, start=start, subset=sub_name, expected=exp, measured=len(rr),
                                   converged_strict=s['strict'], converged_resolved_only=s['resolved_only'], resolved=s['resolved'],
                                   **{f'n_{f}': fc.get(f, 0) for f in FATES},
                                   median_escape_time=float(np.median(esc)) if esc else None, n_escaped=len(esc),
                                   median_lock_in_persist_t=float(np.median(lock_t)) if lock_t else None,
                                   median_time_l1_1e6=float(np.median(tc)) if tc else None,
                                   median_oscillation_amplitude=float(np.median([r['oscillation_amplitude'] for r in rr if r['fate'] == 'oscillating'])) if fc.get('oscillating') else None,
                                   limit_nearest=dict(Counter(r['limit_nearest'] for r in rr if r.get('limit_nearest')))))
    def pick(v, lam, eta, start, sub='all'):
        return next(t for t in tables if (t['variant'], t['lam'], t['eta'], t['start'], t['subset']) == (v, lam, eta, start, sub))
    # Pre-declared primaries (prereg-amendments.md, n16h entry).
    metrics['floor_restores_convergence_share'] = pick('on', .5, None, 'small')['converged_strict']
    for lam in (.99, .9, .5):
        for start in ('small', 'large'):
            metrics[f'floor_converged_share_lam{lam:g}_{start}'] = pick('on', lam, None, start)['converged_strict']
    small_avg, exp_avg = cells('avg', 1., None, 'small'); large_avg, _ = cells('avg', 1., None, 'large')
    metrics['averaging_converges_share'] = (sum(r['converged'] for r in small_avg + large_avg) / (2 * exp_avg)) if exp_avg else None
    # Amendment (2026-11-28 ~23:00 PST, after the early read, original kept above): the pre-declared certificate (>= 100x
    # fall over t = 1e5..1e7) is a knife-edge for an exact 1/t law (slope 1 gives exactly 100x). Amended: also converged if
    # the l1 decay slope over 1e5..1e7 is >= 0.5 with a quiet tail (fate 'slow', amplitude < 1e-3).
    amended = [r['converged'] or (r['fate'] == 'slow' and (r.get('powerlaw_slope') or 0) >= .5) for r in small_avg + large_avg]
    metrics['averaging_converges_share_amended_slope05'] = sum(amended) / (2 * exp_avg) if exp_avg else None
    metrics['averaging_converges_share_resolved_only'] = share(small_avg + large_avg, 2 * exp_avg)['resolved_only']
    # Non-converged 1/t runs, by their l1 decay slope over t = 1e5..1e7 (reported, not counted as converged):
    # converging_powerlaw (slope >= .3, quiet or decaying), stuck (slope < .1). Oscillating stuck runs are T5(c) leads.
    nc = [r for r in small_avg + large_avg if not r['converged']]
    metrics['averaging_nonconverged_powerlaw_ge_0.3'] = sum(1 for r in nc if (r.get('powerlaw_slope') or 0) >= .3)
    metrics['averaging_nonconverged_stuck_slope_lt_0.1'] = sum(1 for r in nc if r.get('powerlaw_slope') is not None and r['powerlaw_slope'] < .1)
    metrics['averaging_nonconverged_by_fate'] = dict(Counter(r['fate'] for r in nc))
    metrics['averaging_nonconverged_by_tau_index'] = dict(Counter(str(r['tau_index']) for r in nc))
    t5c = [{k: r.get(k) for k in ('rank', 'tau_index', 'alpha_index', 'start', 'fate', 'oscillation_amplitude', 'powerlaw_slope', 'l1_end')}
           for r in nc if r['fate'] == 'oscillating' and r.get('powerlaw_slope') is not None and r['powerlaw_slope'] < .1]
    metrics['t5c_leads_oscillating_stuck'] = len(t5c)
    for e in C.ETAS:
        metrics[f'ema_converged_share_eta{e:g}_small'] = pick('ema', 1., e, 'small')['converged_strict']
    metrics['onpolicy_lam1_converged_share_small'] = pick('on', 1., None, 'small')['converged_strict']
    for f in ('lock_in', 'oscillating', 'slow'):
        t = pick('on', 1., None, 'small'); metrics[f'onpolicy_lam1_{f}_share_small'] = t[f'n_{f}'] / t['expected']
    # Matrix level: averaging converges on every n16c-unstable cell of the matrix (both starts).
    per = defaultdict(list)
    for r in small_avg + large_avg: per[r['rank']].append(r['converged'])
    exp_per = Counter(rk for (rk, t, j) in unstable)
    metrics['averaging_matrices_all_cells'] = sum(1 for rk in mats if len(per[rk]) == 2 * exp_per[rk] and all(per[rk])) / len(mats)
    # Local-law agreement (on-policy and EMA small starts, every cell run): strict, resolved-only and stable-slow.
    law = [r for r in rows if r['variant'] in ('on', 'ema') and r['start'] == 'small']
    stable_slow = [r for r in law if r['theory'] == 'stable' and r.get('slow_horizon') and not r['resolved']]
    slow_ids = {id(r) for r in stable_slow}
    elig = [r for r in law if id(r) not in slow_ids]
    metrics['label_agreement'] = sum(r['agree'] for r in elig) / len(elig) if elig else None
    res = [r for r in elig if r['resolved']]
    metrics.update(label_agreement_resolved=sum(r['agree'] for r in res) / len(res) if res else None,
                   n_law_cells=len(elig), n_law_unresolved=len(elig) - len(res), n_stable_slow=len(stable_slow))
    # G1' coexistence: size-3 starts above the upper edge where the fixed point is locally stable.
    xl = [r for r in rows if r['start'] == 'xl']
    co = [r for r in xl if r['theory'] == 'stable' and r['fate'] == 'oscillating']
    metrics.update(coexistence_probe_cells=len(xl), coexisting_cycle_candidates=len(co),
                   coexisting_cycle_matrices=len({r['rank'] for r in co}))
    metrics.update(flow_shards_found=len(set(names) & set(flows)), flow_shards_expected=len(names), flow_shards_missing=len(missing),
                   game_shards_found=len(games), game_shards_expected=len(mats))
    # Games: matched oracle-call comparison.
    gsum = [s for g in games.values() for s in g['summary']]
    gtab = []
    for nm in ('nashmd', 'nashmd_decay', 'omwu', 'avg_const', 'avg_harm', 'avg_pow'):
        for sig in ('ipo', 'dpo'):
            ss = [s for s in gsum if s['method'] == nm and s['signal'] == sig]
            q = [s['best_sustained_queries'] for s in ss if s['best_sustained_queries'] is not None]
            near = Counter(min(s['best_limit_l1'], key=s['best_limit_l1'].get) for s in ss if s.get('best_limit_l1'))
            gtab.append(dict(method=nm, signal=sig, blocks=len(ss), reach_share=sum(s['reached'] for s in ss) / len(ss) if ss else None,
                             median_best_queries=float(np.median(q)) if q else None, limit_nearest=dict(near)))
            if sig == 'ipo': metrics[f'game_reach_share_ipo_{nm}'] = gtab[-1]['reach_share']
    # Head-to-head: in each (rank, tau) IPO block, which method reaches E_tau < 1e-6 in the fewest calls.
    wins = Counter()
    blocks = defaultdict(dict)
    for s in gsum:
        if s['signal'] == 'ipo' and s['best_sustained_queries'] is not None: blocks[(s['rank'], s['tau_index'])][s['method']] = s['best_sustained_queries']
    for b, d in blocks.items(): wins[min(d, key=d.get)] += 1
    metrics['game_fastest_counts_ipo'] = dict(wins)
    write_csv(out / 'n16h_flow_remedies.csv', tables); write_csv(out / 'n16h_games.csv', gtab)
    C.write(out / 'n16h_summary.json', dict(metrics=metrics, tables=tables, games=gtab, missing_flow_shards=missing, t5c_leads=t5c,
                                             coexistence=[{k: r.get(k) for k in ('rank', 'tau_index', 'alpha_index', 'lam', 'oscillation_amplitude', 'max_real_eigenvalue')} for r in co]))
    figure(out, tables)
    small_on = pick('on', 1., None, 'small')
    state = dict(exploitability_E0=med(rows, 'exploitability_E0'), regularized_gap_Etau=med(rows, 'regularized_gap_Etau'),
                 max_real_eigenvalue=max((r['max_real_eigenvalue'] for r in rows if r.get('max_real_eigenvalue') is not None), default=None),
                 oscillation_amplitude=small_on['median_oscillation_amplitude'],
                 cyclic_share_kappa=None, wall_seconds=time.monotonic() - t0,
                 scope='Selected most-cyclic n16c matrices (24 pooled-judge, 24 single-order, AlpacaEval), not prevalence')
    C.write(out / 'result.json', dict(metrics=metrics, state=state, cost=0., tracking_url=None))
    C.progress(out, 1., **{k: v for k, v in metrics.items() if not isinstance(v, dict)})
    print(json.dumps(C.clean(metrics), indent=1), flush=True)


def med(rows, k):
    v = [r[k] for r in rows if r.get(k) is not None]
    return float(np.median(v)) if v else None


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows: w.writerow({k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()})


def figure(out, tables):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = [t for t in tables if t['subset'] == 'all']
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    colors = dict(converged='#0072B2', lock_in='#E69F00', oscillating='#D55E00', slow='#999999', error='#000000')
    for ax, start in zip(axs, ('small', 'large')):
        rr = [t for t in rows if t['start'] == start]
        labels = [(f"on λ={t['lam']:g}" if t['variant'] == 'on' else (f"EMA η={t['eta']:g}" if t['variant'] == 'ema' else '1/t avg')) for t in rr]
        bottom = np.zeros(len(rr))
        for f in FATES:
            vals = np.array([t[f'n_{f}'] / t['expected'] if t['expected'] else 0 for t in rr])
            ax.bar(range(len(rr)), vals, bottom=bottom, color=colors[f], label=f.replace('_', '-')); bottom += vals
        ax.bar(range(len(rr)), 1 - bottom, bottom=bottom, color='white', edgecolor='#999999', hatch='//', label='not run')
        ax.set_xticks(range(len(rr))); ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
        ax.set_title(f'{start} start ({"1e-3" if start == "small" else "1"})', fontsize=9)
    axs[0].set_ylabel('Share of on-policy-unstable cells')
    axs[1].legend(fontsize=7, loc='upper left', bbox_to_anchor=(1, 1))
    fig.suptitle('Real pooled-judge matrices (n16c): fate of BT reward learning and remedies', fontsize=10)
    fig.tight_layout()
    for ext in ('png', 'pdf'): fig.savefig(out / f'n16h_fates.{ext}', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
