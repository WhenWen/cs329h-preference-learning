"""n16h remedies at matched oracle-call cost (L8) on one unstable real judge matrix (n16c rank).

Reuses n15b's implementations unchanged (sim/n15b/run.py, commit b1b76f6): Nash-MD (constant and decreasing step),
OMWU with cached auxiliary signal, constant-step averaging (EMA of best responses), 1/t (harmonic) and power averaging,
each on n15's frozen step grids, with the IPO signal (A p, preference oracle) and the DPO signal (BT best response).
Cost = update signal calls; speed = calls to sustained E_tau < 1e-6; the limit point is compared with the Borda winner,
the maximal lottery and p_tau*. tau: the window points among indices {2, 4, 6, 8, 10}. Compute hosts only.
"""
import argparse
import json
import os
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from sim.n15 import compare as old
from sim.n15b import run as nb
from sim.n16b import driver as drv
from sim.n16h import common as C

METHODS = ('nashmd', 'nashmd_decay', 'omwu', 'avg_const', 'avg_harm', 'avg_pow')


def safe(task):
    try:
        row = nb.task_run(task)
        row['ok'] = True
    except Exception:
        row = {k: task[k] for k in ('cell', 'tau', 'signal', 'method', 'step')}
        row.update(ok=False, error=traceback.format_exc()[-1500:])
    row['tau_index'] = task['tau_index']; row['rank'] = task['rank']
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rank', type=int, required=True); ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--cap', type=int, default=100000); ap.add_argument('--budget-s', type=float, default=100.)
    ap.add_argument('--tau-indices', type=int, nargs='*'); ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--no-upload', action='store_true')
    a = ap.parse_args(); start = time.monotonic()
    out = Path(os.environ['LOOP_RUN_DIR']); out.mkdir(parents=True, exist_ok=True)
    C.progress(out, 0., phase='start')
    m = next(x for x in C.matrices() if x['rank'] == a.rank)
    P = np.array(m['P']); n = len(P); info = drv.matrix_info(P)
    borda = np.zeros(n); borda[info['borda_winners']] = 1. / len(info['borda_winners'])
    taus = a.tau_indices or C.game_taus(m)
    tasks = []; failures = []
    for ti in taus:
        tau = float(C.TAUS[ti])
        try: xi = nb.equilibrium(P, 'ipo', tau)
        except Exception as e: failures.append(dict(tau_index=ti, signal='ipo', error=str(e))); continue
        for signal in ('ipo', 'dpo'):
            try: xs = xi if signal == 'ipo' else nb.equilibrium(P, 'dpo', tau)
            except Exception as e: failures.append(dict(tau_index=ti, signal=signal, error=str(e))); continue
            meta = dict(cell=f"n16c_r{a.rank}", family='n16c', P=P.tolist(), tau=tau, tau_index=ti, rank=a.rank, signal=signal,
                        xsig=xs.tolist(), p_tau=old.sm(xi).tolist(), kappa=info['cyclic_share_kappa'])
            for nm in METHODS:
                grid = [(0., True)] if nm == 'nashmd_decay' else old.step_grid(nm, tau, P, a.cap, n)
                if a.smoke: grid = grid[-1:]
                for step, paper in grid:
                    tasks.append(dict(meta, method=nm, step=step, paper=paper, cap=a.cap if not a.smoke else 2000,
                                      budget_s=a.budget_s if not a.smoke else 20.))
    if not tasks: raise SystemExit(f'no game tasks: {failures}')
    rows = []
    with Pool(a.workers) as pool, (out / 'game-rows.jsonl').open('w') as fp:
        for k, row in enumerate(pool.imap_unordered(safe, tasks)):
            ref = dict(borda=borda, maximal_lottery=np.array(info['maximal_lottery']))
            if row.get('ok'):
                ref['p_tau_ipo'] = np.array(row['nash_fixed_point'])
                for size in ('small', 'large'):
                    fp_ = np.array(row[size]['final_policy'])
                    row[size]['limit_l1'] = {kk: float(np.abs(fp_ - v).sum()) for kk, v in ref.items()}
                    row[size].pop('trace', None) if size == 'small' else None
            rows.append(row); fp.write(json.dumps(C.clean(row), allow_nan=False) + '\n')
            if k % 20 == 0: C.progress(out, (k + 1) / len(tasks), done=k + 1, total=len(tasks))
    ok = [r for r in rows if r.get('ok')]
    if len(ok) < .9 * len(rows): raise SystemExit(f'only {len(ok)} of {len(rows)} game tasks succeeded')
    # Per (tau, signal, method): best sustained calls to E_tau < 1e-6 from the size-1 start, and whether any step reaches it.
    summary = []
    for ti in taus:
        for signal in ('ipo', 'dpo'):
            for nm in METHODS:
                rr = [r for r in ok if r['tau_index'] == ti and r['signal'] == signal and r['method'] == nm]
                if not rr: continue
                q = [r['large']['sustained_queries_to_Etau'] for r in rr if r['large']['sustained_queries_to_Etau'] is not None]
                best = min(rr, key=lambda r: r['large']['regularized_gap_Etau'])
                summary.append(dict(rank=a.rank, tau_index=ti, signal=signal, method=nm, settings=len(rr), reached=bool(q),
                                    best_sustained_queries=min(q) if q else None, best_final_gap=best['large']['regularized_gap_Etau'],
                                    best_step=best['step'], best_limit_l1=best['large']['limit_l1'],
                                    best_oscillation_amplitude=best['large']['oscillation_amplitude'],
                                    any_converged_small=any(r['obs'] == 'converged' for r in rr),
                                    label_agreement=sum(r['agrees'] for r in rr) / len(rr)))
    metrics = dict(rows=len(rows), ok_rows=len(ok), tau_signal_blocks=len({(s['tau_index'], s['signal']) for s in summary}),
                   label_agreement=sum(r['agrees'] for r in ok) / len(ok))
    for nm in METHODS:
        ss = [s for s in summary if s['method'] == nm and s['signal'] == 'ipo']
        metrics[f'reach_share_ipo_{nm}'] = sum(s['reached'] for s in ss) / len(ss) if ss else None
    state = dict(exploitability_E0=float(np.median([r['large']['exploitability_E0'] for r in ok])),
                 regularized_gap_Etau=float(np.median([r['large']['regularized_gap_Etau'] for r in ok])),
                 oscillation_amplitude=float(np.median([r['large']['oscillation_amplitude'] for r in ok if r['large']['oscillation_amplitude'] is not None] or [np.nan])),
                 max_real_eigenvalue=max((r['max_real_eigenvalue'] for r in ok if r.get('max_real_eigenvalue') is not None), default=None),
                 cyclic_share_kappa=info['cyclic_share_kappa'], rank=a.rank, tau_indices=taus, failures=failures,
                 wall_seconds=time.monotonic() - start, n16c_run=m['n16c_run'])
    compact = dict(rank=a.rank, tau_indices=taus, expected=len(tasks), failures=failures, metrics=metrics, summary=summary)
    C.write(out / 'games.json', compact)
    if not a.no_upload and not a.smoke:
        state['shared_summary'] = C.upload(f'games/r{a.rank:02d}.json', compact)
    C.write(out / 'result.json', dict(metrics=metrics, state=state, cost=0., tracking_url=None,
                                      cpu_chip_hours=a.workers / 8 * state['wall_seconds'] / 3600))
    C.progress(out, 1., **{k: v for k, v in metrics.items() if v is not None})
    print(json.dumps(C.clean(metrics)), flush=True)


if __name__ == '__main__':
    main()
