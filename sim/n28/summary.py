"""n28 summaries, shared by the shard arms and the final read.

Unit of the prediction p28a (prereg-amendments.md, 2026-11-29): a cell is (real cyclic matrix, tau in the 13-point grid,
start in {small, large}), exact oracle. For each published NLHF method (nashmd, nashema, egpo, omwu, comal):
  paper share  = share of cells whose last iterate converged at the paper's step (nashema has none: tuned only);
  tuned share  = per tau, the single grid config with the most converged cells at that tau (one config per tau for all
                 matrices and starts, n15's protocol), then the share of all cells converged under it.
best_nlhf_last_iterate_converged_share = max over the five methods of max(paper share, tuned share).
"""
from collections import defaultdict

import numpy as np

NLHF = ('nashmd', 'nashema', 'egpo', 'omwu', 'comal')
ALL = NLHF + ('omwu_reg', 'plain', 'fpavg')


def _med(x):
    x = [v for v in x if v is not None]
    return float(np.median(x)) if x else None


def _share(rows, key='converged'):
    return (sum(bool(r[key]) for r in rows) / len(rows)) if rows else None


def method_shares(rows, cyc):
    """rows: exact-oracle NLHF rows on cyclic matrices, starts small/large."""
    out = {}
    by = defaultdict(list)
    for r in rows: by[r['method']].append(r)
    for meth, rr in by.items():
        paper = [r for r in rr if r['paper']]
        cells = defaultdict(list)
        for r in rr: cells[(r['tau_index'], r['cfg'])].append(r)
        best = {}
        for (ti, k), v in cells.items():
            s = _share(v)
            if ti not in best or s > best[ti][0]: best[ti] = (s, k)
        tuned = [r for r in rr if r['tau_index'] in best and r['cfg'] == best[r['tau_index']][1]]
        o = dict(paper_share=_share(paper), paper_n=len(paper), tuned_share=_share(tuned), tuned_n=len(tuned),
                 tuned_cfg_by_tau={int(t): int(b[1]) for t, b in sorted(best.items())})
        for name, sel in (('paper', paper), ('tuned', tuned)):
            for w in (True, False):
                s = [r for r in sel if r['window'] is w]
                o[f'{name}_share_{"window" if w else "outside"}'] = _share(s); o[f'{name}_n_{"window" if w else "outside"}'] = len(s)
            conv = [r for r in sel if r['converged']]
            o[f'{name}_fates'] = {f: sum(r['fate'] == f for r in sel) for f in sorted({r['fate'] for r in sel})}
            o[f'{name}_median_d_ml_set'] = _med([r['d_ml_set'] for r in conv])
            o[f'{name}_median_d_ptau'] = _med([r['d_ptau'] for r in conv])
            o[f'{name}_median_d_bt'] = _med([r['d_bt'] for r in conv])
            o[f'{name}_median_Etau'] = _med([r['regularized_gap_Etau'] for r in conv])
            o[f'{name}_median_E0'] = _med([r['exploitability_E0'] for r in conv])
            o[f'{name}_median_oracle_calls_to_1e6'] = _med([r['oracle_calls_to_1e6'] for r in sel])
            o[f'{name}_share_hit_target_1e6'] = _share(sel, 'oracle_calls_to_1e6') if sel else None
            o[f'{name}_by_source'] = {src: _share([r for r in sel if r['source'] == src]) for src in sorted({r['source'] for r in sel})}
        out[meth] = o
    return out


def summarize(tables):
    if isinstance(tables, dict): tables = [tables]
    mats = {}; rows = []
    for t in tables:
        for m in t['matrices']: mats[m['id']] = m
        rows.extend(t['rows'])
    cyc = {i for i, m in mats.items() if m['cyclic']}
    ex = [r for r in rows if r.get('method') in ALL and not r.get('sampled') and r['id'] in cyc and r['start'] in ('small', 'large')]
    ref = [r for r in rows if r.get('method') in ALL and not r.get('sampled') and r['id'] in cyc and r['start'] == 'ref']
    sam = [r for r in rows if r.get('method') in ALL and r.get('sampled') and r['id'] in cyc]
    fl = [r for r in rows if str(r.get('method', '')).startswith('flow_') and r['id'] in cyc]
    ms = method_shares(ex, cyc); ms_ref = method_shares(ref, cyc)
    metrics = {}
    for meth, o in ms.items():
        for k in ('paper_share', 'tuned_share', 'paper_share_window', 'tuned_share_window', 'paper_share_outside', 'tuned_share_outside',
                  'paper_median_d_ml_set', 'paper_median_d_ptau', 'paper_median_Etau', 'tuned_median_d_ml_set', 'tuned_median_d_ptau',
                  'tuned_median_Etau', 'paper_median_oracle_calls_to_1e6', 'tuned_median_oracle_calls_to_1e6'):
            metrics[f'{meth}_{k}'] = o.get(k)
        metrics[f'{meth}_cells'] = o['paper_n'] or o['tuned_n']
    for meth, o in ms_ref.items():
        metrics[f'{meth}_ref_start_tuned_share'] = o.get('tuned_share'); metrics[f'{meth}_ref_start_paper_share'] = o.get('paper_share')
    cand = [max(v for v in (ms[m].get('paper_share'), ms[m].get('tuned_share')) if v is not None) for m in NLHF if m in ms]
    metrics['best_nlhf_last_iterate_converged_share'] = max(cand) if cand else None
    metrics['best_nlhf_method'] = max((m for m in NLHF if m in ms), key=lambda m: max(v for v in (ms[m].get('paper_share'), ms[m].get('tuned_share')) if v is not None), default=None)
    # sampled oracle: share 'near' (l1 to target < .05 at the end of the matched query budget), best config per method
    for meth in ALL:
        s = [r for r in sam if r['method'] == meth]
        if not s: continue
        byc = defaultdict(list)
        for r in s: byc[(r['tau_index'], r['cfg'])].append(r)
        best = {}
        for (ti, k), v in byc.items():
            sh = _share(v, 'near_flag') if False else sum(r['fate'] == 'near' for r in v) / len(v)
            if ti not in best or sh > best[ti][0]: best[ti] = (sh, k)
        tuned = [r for r in s if r['cfg'] == best[r['tau_index']][1]]
        paper = [r for r in s if r['paper']]
        metrics[f'sampled_{meth}_tuned_near_share'] = sum(r['fate'] == 'near' for r in tuned) / len(tuned)
        metrics[f'sampled_{meth}_paper_near_share'] = (sum(r['fate'] == 'near' for r in paper) / len(paper)) if paper else None
        metrics[f'sampled_{meth}_tuned_median_d_target'] = _med([r['d_target'] for r in tuned])
    # our remedies on the two-timescale flow (n16h model, horizon and fate rules)
    for meth in sorted({r['method'] for r in fl}):
        s = [r for r in fl if r['method'] == meth]
        metrics[f'{meth}_converged_share'] = _share(s); metrics[f'{meth}_n'] = len(s)
        w = [r for r in s if r['window']]
        metrics[f'{meth}_converged_share_window'] = _share(w); metrics[f'{meth}_n_window'] = len(w)
        metrics[f'{meth}_unresolved'] = sum(not r.get('resolved') for r in s)
        if meth == 'flow_avg':
            c = [r for r in s if r['converged']]
            metrics['flow_avg_median_m_d_bt'] = _med([r.get('m_d_bt') for r in c])
            metrics['flow_avg_median_m_d_ptau'] = _med([r.get('m_d_ptau') for r in c])
            metrics['flow_avg_median_m_Etau'] = _med([r.get('m_Etau') for r in c])
    on = [r for r in fl if r['method'] == 'flow_on' and r['start'] == 'small']
    metrics['label_agreement'] = _share(on, 'agree') if on else None
    metrics['label_agreement_n'] = len(on)
    metrics['cyclic_matrices'] = len(cyc); metrics['matrices_total'] = len(mats)
    metrics['cells_per_method'] = max([o['paper_n'] or o['tuned_n'] for o in ms.values()], default=0)
    by_src = defaultdict(int)
    for i in cyc: by_src[mats[i]['source']] += 1
    metrics['cyclic_matrices_by_source'] = dict(by_src)
    best = metrics['best_nlhf_method']
    conv_best = [r for r in ex if r['method'] == best and r['converged']] if best else []
    state = dict(
        exploitability_E0=_med([r['exploitability_E0'] for r in conv_best]),
        regularized_gap_Etau=_med([r['regularized_gap_Etau'] for r in conv_best]),
        max_real_eigenvalue=max([t.get('max_real_eigenvalue') for m in mats.values() for t in m['taus'] if t.get('max_real_eigenvalue') is not None], default=None),
        oscillation_amplitude=_med([r['oscillation_amplitude'] for r in ex if r['method'] == 'plain']),
        cyclic_share_kappa=_med([mats[i]['kappa'] for i in cyc]),
        window_tau_cells=sum(bool(t.get('window')) for i in cyc for t in mats[i]['taus']),
        tau_cells=sum(1 for i in cyc for t in mats[i]['taus']),
        methods=ms)
    return metrics, state


# ----------------------------------------------------------------------------- strict rescoring (q0075, 2026-11-29)
# Replaces the OR rule of nlhf.fates (e9d8bed, sim/n28/nlhf.py:181: stationary OR endpoint OR power-law, before the
# starvation check). Order: error; lock_in (a target-supported response starved below 1e-6 in the tail, checked first, C5);
# oscillating (tail amplitude > 1e-3); converged only if the tail amplitude is below AMP_TOL AND the endpoint is within
# l1 1e-3 of the method's own target; a quiet tail elsewhere is 'stalled_wrong_target'; anything else is 'slow'
# (unresolved), and a power-law decay only adds the sensitivity label 'slow_powerlaw', never a success.
# Targets: maximal-lottery SET distance for omwu and comal, p_tau* for the regularized NLHF methods and for fpavg;
# flow_avg is scored by m against d_BT (primary, the dynamics' own fixed point) and against p_tau* (Nash, reported);
# flow_on / floor by p against their own fixed point (d_BT, p_lambda) and against p_tau* (reported).
AMP_TOL = 1e-6
END_TOL = 1e-3
ML_METHODS = ('omwu', 'comal')


def strict_fate(r):
    m = str(r.get('method', ''))
    if r.get('fate') == 'error': return 'error', None
    if m.startswith('flow_'):
        if r.get('fate') in ('lock_in', 'oscillating'): return r['fate'], None
        if m == 'flow_avg':
            e = r.get('m_d_bt')
        else:
            e = r.get('l1_end')
        if e is None: return 'slow', None
        amp = r.get('oscillation_amplitude') or 0.
        # n16h's event certificate (deviation < 1e-9 from the fixed point, no power-law branch) counts as a quiet tail.
        event = r.get('fate') == 'converged' and r.get('powerlaw_slope') is None
        if e < END_TOL and (m == 'flow_avg' or amp < AMP_TOL or event): return 'converged', e
        if r.get('fate') == 'converged' and r.get('powerlaw_slope') is not None: return 'slow_powerlaw', e
        return ('stalled_wrong_target' if amp < AMP_TOL and r.get('fate') != 'slow' else 'slow'), e
    if r.get('sampled'): return r['fate'], r.get('d_target')
    if r.get('min_supported_tail') is not None and r['min_supported_tail'] < 1e-6: return 'lock_in', None
    amp = r['oscillation_amplitude']
    if amp > 1e-3: return 'oscillating', None
    e = r.get('d_ml_set') if m in ML_METHODS else r.get('d_ptau')
    if e is None: e = r.get('d_target')
    if amp < AMP_TOL:
        return ('converged' if e < END_TOL else 'stalled_wrong_target'), e
    return ('slow_powerlaw' if r.get('powerlaw_cert') else 'slow'), e


def strict_relabel(rows):
    for r in rows:
        r['fate_orrule'] = r.get('fate'); r['converged_orrule'] = r.get('converged')
        f, e = strict_fate(r)
        r['fate'] = f; r['converged'] = f == 'converged'; r['strict_target_error'] = e
        if str(r.get('method', '')) == 'flow_avg' and r.get('m_d_ptau') is not None:
            r['nash_attained'] = bool(f == 'converged' and r['m_d_ptau'] < END_TOL and (r.get('m_Etau') or 0.) <= .01)
        elif str(r.get('method', '')).startswith('flow_'):
            lp = (r.get('limit_l1') or {}).get('p_tau_ipo')
            r['nash_attained'] = bool(f == 'converged' and lp is not None and lp < END_TOL)
        else:
            r['nash_attained'] = bool(f == 'converged' and r.get('d_ptau') is not None and r['d_ptau'] < END_TOL)
            r['ml_attained'] = bool(f == 'converged' and r.get('d_ml_set') is not None and r['d_ml_set'] < END_TOL)
    return rows
