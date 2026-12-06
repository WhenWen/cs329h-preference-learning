"""j0460: under 1/t past-policy averaging, does the AVERAGE policy m (the mixture of past policies, T5's object and the
quantity fictitious play guarantees) converge where the current policy p keeps oscillating (n16h 'oscillating' fate)?

Same flow and starts as sim/n16h/flow.py; integrates on log-spaced windows to t = 1e7 with a per-cell wall cap and records,
at t = 1e5, 1e6, 1e7: l1(p, p*), l1(m, p*), E_tau(p), E_tau(m), and the tail policy amplitude.
Variants: avg (mu = m) and avgfl0.5 (mu = .5/n + .5 m; its own floor fixed point).
Usage: bash sim/n16h/run.sh sim.n16h.mixture_readout --ranks 0 1 2 3 --every 24
"""
import argparse, json, math, os, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import softmax

from sim.n02 import block2 as flow
from sim.n16h import common as C
from sim.n16h import flow as F
from sim.n16h.avgfloor import AugFloor

CHECK = (1e3, 1e4, 1e5, 1e6, 1e7)


def run(task):
    t0 = time.monotonic()
    P = np.array(task['P']); n = len(P); tau = task['tau']; alpha = task['alpha']
    xs = np.array(task['x_star']); ps = softmax(xs)
    a = F.Aug(P, tau, 'avg', None) if task['remedy'] == 'avg' else AugFloor(P, tau, 'avg', dict(lam=.5))
    d = F.direction(n, task['start']); z = np.r_[tau * xs, xs] + task['size'] * d
    z = np.r_[z, softmax(z[n:])]
    M1 = flow.Model(P, tau, 1.)
    out = {k: task[k] for k in ('rank', 'tau', 'tau_index', 'alpha_index', 'start', 'remedy')}
    bounds = [0.] + [10. * math.sqrt(10.) ** k for k in range(40) if 10. * math.sqrt(10.) ** k < 1e7 * .9999] + [1e7]
    t_end = 0.; wall = False; tail_amp = None
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        if time.monotonic() - t0 > task['cell_seconds']: wall = True; break
        te = np.linspace(lo, hi, 201)[1:]
        def rhs(t, y):
            if time.monotonic() - t0 > task['cell_seconds']: raise F.Wall()
            return a.rhs(t, y, alpha)
        try:
            sol = solve_ivp(rhs, (lo, hi), z, method='LSODA', jac=lambda t, y: a.jac(t, y, alpha),
                            rtol=1e-9, atol=1e-12, t_eval=te)
        except F.Wall:
            wall = True; break
        except Exception as e:
            out['error'] = repr(e)[:300]; break
        if not sol.success: out['error'] = sol.message; break
        z = sol.y[:, -1]; t_end = hi
        pp = softmax(sol.y[n:2 * n], axis=0).T
        tail_amp = float(np.ptp(pp, axis=0).max())
        for c in CHECK:
            if abs(hi - c) / c < 1e-6 or (lo < c <= hi and abs(hi - c) / c < .5):
                p = softmax(z[n:2 * n]); m = z[2 * n:]
                out[f'l1p_{c:.0e}'] = float(np.abs(p - ps).sum()); out[f'l1m_{c:.0e}'] = float(np.abs(m - ps).sum())
                out[f'Etp_{c:.0e}'] = float(M1.Etau(p)); out[f'Etm_{c:.0e}'] = float(M1.Etau(m))
                out[f'amp_{c:.0e}'] = tail_amp
                if 'p_nash' in task:  # n16l instrumentation; integrator and legacy fields unchanged
                    pn = np.asarray(task['p_nash'])
                    out[f'l1np_{c:.0e}'] = float(np.abs(p - pn).sum())
                    out[f'l1nm_{c:.0e}'] = float(np.abs(m - pn).sum())
                    out[f'E0p_{c:.0e}'] = float(M1.E0(p)); out[f'E0m_{c:.0e}'] = float(M1.E0(m))
                    out[f'p_{c:.0e}'] = p.tolist(); out[f'm_{c:.0e}'] = m.tolist()
                    out[f't_{c:.0e}'] = float(hi)
    out.update(t_end=t_end, wall=wall, seconds=time.monotonic() - t0)
    if 'p_nash' in task:
        out.update(p_end=softmax(z[n:2*n]).tolist(), m_end=z[2*n:].tolist(),
                   r_end=z[:n].tolist(), x_end=z[n:2*n].tolist())
    return C.clean(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ranks', type=int, nargs='+', required=True); ap.add_argument('--every', type=int, default=24)
    ap.add_argument('--cell-seconds', type=float, default=120.)
    a = ap.parse_args(); t0 = time.monotonic()
    out = Path(os.environ.get('LOOP_RUN_DIR', 'out_mix')); out.mkdir(parents=True, exist_ok=True)
    tasks = []
    for m in C.matrices():
        if m['rank'] not in a.ranks: continue
        bt, _, _ = F.build(m, m['window_tau_indices'], a.cell_seconds)
        fp = {(t['tau_index'], t['lam']): t['x_star'] for t in bt if t['variant'] == 'on'}
        base = [t for t in bt if t['variant'] == 'avg' and t['n16c_unstable']]
        cells = set(sorted({(t['tau_index'], t['alpha_index']) for t in base})[::a.every])
        for t in base:
            if (t['tau_index'], t['alpha_index']) not in cells: continue
            for name, lam in (('avg', 1.), ('avgfl0.5', .5)):
                if (t['tau_index'], lam) in fp:
                    tasks.append(dict(t, remedy=name, x_star=fp[(t['tau_index'], lam)], cell_seconds=a.cell_seconds))
    print('tasks', len(tasks), flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        for k, fu in enumerate(as_completed([pool.submit(run, t) for t in tasks])):
            rows.append(fu.result())
            if k % 50 == 0: print('done', k + 1, round(time.monotonic() - t0), 's', flush=True)
    with (out / 'mixture_cells.jsonl').open('w') as fh:
        for r in rows: fh.write(json.dumps(r) + '\n')
    metrics = {}
    for name in ('avg', 'avgfl0.5'):
        rr = [r for r in rows if r['remedy'] == name and r.get('l1m_1e+07') is not None]
        metrics[f'{name}_reached_1e7'] = len(rr); metrics[f'{name}_n'] = sum(r['remedy'] == name for r in rows)
        if not rr: continue
        metrics[f'{name}_p_l1_lt_1e-3'] = float(np.mean([r['l1p_1e+07'] < 1e-3 for r in rr]))
        metrics[f'{name}_m_l1_lt_1e-3'] = float(np.mean([r['l1m_1e+07'] < 1e-3 for r in rr]))
        metrics[f'{name}_m_l1_lt_1e-2'] = float(np.mean([r['l1m_1e+07'] < 1e-2 for r in rr]))
        metrics[f'{name}_p_amp_gt_1e-3'] = float(np.mean([(r.get('amp_1e+07') or 0) > 1e-3 for r in rr]))
        both = [r for r in rr if r.get('l1m_1e+05') is not None]
        metrics[f'{name}_m_median_decade_slope'] = float(np.median([math.log10(max(r['l1m_1e+05'], 1e-300) / max(r['l1m_1e+07'], 1e-300)) / 2 for r in both])) if both else None
        metrics[f'{name}_Etau_m_median_1e7'] = float(np.median([r['Etm_1e+07'] for r in rr]))
        metrics[f'{name}_Etau_p_median_1e7'] = float(np.median([r['Etp_1e+07'] for r in rr]))
        osc = [r for r in rr if (r.get('amp_1e+07') or 0) > 1e-3]
        metrics[f'{name}_oscillating_p_but_m_l1_lt_1e-2'] = float(np.mean([r['l1m_1e+07'] < 1e-2 for r in osc])) if osc else None
    C.write(out / 'result.json', dict(metrics=metrics, ranks=a.ranks, seconds=time.monotonic() - t0))
    print('METRICS', json.dumps(C.clean(metrics)), flush=True)


if __name__ == '__main__':
    main()
