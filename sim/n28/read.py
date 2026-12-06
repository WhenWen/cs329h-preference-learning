"""n28 final read: pools every shard table from the shared prefix, scores p28a at its preregistered unit (cells), and
writes tables and the figure. Usage: bash sim/n28/run.sh sim.n28.read --manifest sim/n28/manifest.json --wait-minutes 200"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np

from sim.n28 import run as R
import copy

from sim.n28.summary import ALL, NLHF, strict_relabel, summarize


def list_tables(sub='shards'):
    from google.cloud import storage
    prefix = R.shared_prefix()
    b, base = prefix[5:].split('/', 1)
    bucket = storage.Client().bucket(b)
    return {bl.name.rsplit('/', 1)[1]: bl for bl in bucket.client.list_blobs(bucket, prefix=f'{base}/{sub}/')}


def figure(out, metrics, state):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9})
    ms = state['methods']
    meths = [m for m in ALL if m in ms]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    x = np.arange(len(meths)); w = .2
    cols = ['#0072B2', '#56B4E9', '#D55E00', '#E69F00']
    for k, (key, lab) in enumerate((('paper_share_window', 'paper step, in window'), ('paper_share_outside', 'paper step, outside'),
                                    ('tuned_share_window', 'tuned, in window'), ('tuned_share_outside', 'tuned, outside'))):
        ax[0].bar(x + (k - 1.5) * w, [ms[m].get(key) or 0 for m in meths], w, label=lab, color=cols[k])
    ax[0].set_xticks(x, meths, rotation=40, ha='right'); ax[0].set_ylabel('last-iterate converged share'); ax[0].set_ylim(0, 1.05)
    ax[0].axhline(.9, color='k', lw=.6, ls=':'); ax[0].legend(fontsize=7, loc='lower left'); ax[0].set_title('exact oracle, real cyclic cells')
    for k, (key, lab) in enumerate((('tuned_median_d_ptau', r'$\ell_1$ to $p_\tau^*$'), ('tuned_median_d_ml_set', r'$\ell_1$ to max. lottery set'),
                                    ('tuned_median_d_bt', r'$\ell_1$ to $d_{BT}$'))):
        ax[1].bar(x + (k - 1) * .27, [max(ms[m].get(key) or 1e-16, 1e-16) for m in meths], .27, label=lab, color=cols[k])
    ax[1].set_yscale('log'); ax[1].set_xticks(x, meths, rotation=40, ha='right'); ax[1].legend(fontsize=7); ax[1].set_title('limit point (converged cells, median)')
    fl = [k[:-len('_converged_share')] for k in metrics if k.startswith('flow_') and k.endswith('_converged_share')]
    names = meths + fl
    vals = [ms[m].get('tuned_share_window') or 0 for m in meths] + [metrics.get(f'{f}_converged_share_window') or 0 for f in fl]
    ax[2].bar(np.arange(len(names)), vals, color=['#0072B2'] * len(meths) + ['#009E73'] * len(fl))
    ax[2].set_xticks(np.arange(len(names)), names, rotation=50, ha='right', fontsize=7); ax[2].set_ylim(0, 1.05)
    ax[2].set_title('in-window cells: NLHF (tuned) vs our remedies'); ax[2].set_ylabel('converged share')
    fig.tight_layout()
    for ext in ('png', 'pdf'): fig.savefig(out / f'n28_nlhf_real.{ext}', dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', default='sim/n28/manifest.json'); ap.add_argument('--wait-minutes', type=float, default=0)
    a = ap.parse_args(); t0 = time.monotonic()
    out = Path(os.environ.get('LOOP_RUN_DIR', 'out_n28_read')); out.mkdir(parents=True, exist_ok=True)
    expected = set(json.loads(Path(a.manifest).read_text())['shards'])
    while True:
        blobs = list_tables()
        missing = sorted(expected - set(blobs))
        if not missing or time.monotonic() - t0 > a.wait_minutes * 60: break
        R.progress(out, .5 * len(expected & set(blobs)) / len(expected), shards_present=len(expected & set(blobs)), shards_expected=len(expected))
        time.sleep(60)
    tables = [json.loads(blobs[k].download_as_bytes()) for k in sorted(expected & set(blobs))]
    if not tables: raise SystemExit('no shard tables found')
    # Superseded OR-rule scores (e9d8bed), kept for the record; then the strict rescoring (q0075) on the same saved rows.
    old_m, _ = summarize(copy.deepcopy(tables))
    for t in tables: strict_relabel(t['rows'])
    metrics, state = summarize(tables)
    metrics.update({f'superseded_orrule_{k}': v for k, v in old_m.items() if isinstance(v, (int, float)) or v is None})
    rows_all = [r for t in tables for r in t['rows'] if not r.get('sampled')]
    from collections import Counter
    metrics['strict_fate_counts'] = {m: dict(Counter(r['fate'] for r in rows_all if r.get('method') == m)) for m in sorted({r.get('method') for r in rows_all})}
    metrics['strict_nash_attained_share'] = {m: (sum(r['nash_attained'] for r in rows_all if r.get('method') == m) / max(1, sum(1 for r in rows_all if r.get('method') == m)))
                                             for m in sorted({r.get('method') for r in rows_all})}
    metrics['strict_ml_attained_share'] = {m: (sum(r.get('ml_attained', False) for r in rows_all if r.get('method') == m) / max(1, sum(1 for r in rows_all if r.get('method') == m)))
                                           for m in sorted({r.get('method') for r in rows_all}) if not str(m).startswith('flow_')}
    metrics['scoring_rule'] = 'strict q0075: lock-in first, then amplitude < 1e-6 AND endpoint l1 < 1e-3 to the method target; power-law never a success'
    metrics.update(shards_present=len(tables), shards_expected=len(expected), shards_missing=len(missing))
    state.update(missing_shards=missing, sources_missing=['RewardBench2 (n27): no matrices had landed at launch'])
    # tables
    rows = [r for t in tables for r in t['rows']]
    keys = ['id', 'source', 'method', 'sampled', 'tau_index', 'tau', 'window', 'start', 'cfg', 'paper', 'fate', 'converged',
            'oscillation_amplitude', 'd_target', 'd_ml_set', 'd_ptau', 'd_bt', 'exploitability_E0', 'regularized_gap_Etau',
            'oracle_calls_to_1e6', 'oracle_calls_total', 'fate_orrule', 'strict_target_error', 'nash_attained', 'ml_attained', 'm_d_bt', 'm_d_ptau', 'm_Etau', 'resolved', 'agree', 'alpha']
    with (out / 'n28_cells.csv').open('w', newline='') as fh:
        wr = csv.DictWriter(fh, keys, extrasaction='ignore'); wr.writeheader()
        for r in rows: wr.writerow({k: (json.dumps(r[k]) if isinstance(r.get(k), (dict, list)) else r.get(k)) for k in keys})
    mats = [m for t in tables for m in t['matrices']]
    with (out / 'n28_matrices.csv').open('w', newline='') as fh:
        wr = csv.writer(fh); wr.writerow(['id', 'source', 'n', 'cyclic', 'kappa', 'set', 'window_taus'])
        for m in mats: wr.writerow([m['id'], m['source'], m['n'], m['cyclic'], m['kappa'], m['set'],
                                    ';'.join(str(t['tau_index']) for t in m['taus'] if t.get('window'))])
    (out / 'n28_methods.json').write_text(json.dumps(R.clean(state['methods']), indent=1))
    try: figure(out, metrics, state)
    except Exception as e: state['figure_error'] = repr(e)
    errs = sum(len(t['errors']) + len(t['prep_errors']) for t in tables)
    metrics['errors'] = errs
    (out / 'result.json').write_text(json.dumps(R.clean(dict(metrics=metrics, state={k: v for k, v in state.items() if k != 'methods'},
                                                             cost=(os.cpu_count() or 8) / 8 * (time.monotonic() - t0) / 3600, tracking_url='')), allow_nan=False))
    R.progress(out, 1., best=metrics['best_nlhf_last_iterate_converged_share'])
    print(json.dumps(R.clean(metrics), indent=1)[:6000])
    if metrics['best_nlhf_last_iterate_converged_share'] is None: raise SystemExit('no exact NLHF cells')


if __name__ == '__main__':
    main()
