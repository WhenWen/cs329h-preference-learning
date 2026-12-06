"""j0460 (literature proposer): past-policy averaging COMBINED with an off-policy sampling floor, on n16h's unstable real
judge matrices. Same model, starts, horizon (1e7), fate rules and convergence certificate as sim/n16h/flow.py 'avg'.

Mechanism tested: under plain 1/t averaging the averaged sampling distribution m starves responses (m_j ~ 1/t near a face),
so the reward of a starved response learns at rate ~ alpha*m_j, no faster than the averaging itself, and at small tau
p = softmax(r/tau) amplifies its errors. A floor keeps every response sampled (GLIE: persistent exploration), so reward
learning stays fast relative to the averaging, while the averaging removes the on-policy window (T5, D6 with eta -> 0).
Variants (all with m' = (p - m)/(1 + t)):
  avg        mu = m                                   (n16h baseline, recomputed on the same cells)
  avgfl0.9   mu = 0.1/n + 0.9 m      (constant floor; fixed point = the lambda = .9 floor fixed point)
  avgfl0.5   mu = 0.5/n + 0.5 m      (constant floor; fixed point = the lambda = .5 floor fixed point)
  avgglie    mu = eps_t/n + (1 - eps_t) m, eps_t = min(0.5, 1/sqrt(1 + t))  (decaying floor; target = on-policy p*_DPO)
Usage: bash sim/n16h/run.sh sim.n16h.avgfloor --ranks 0 1 2 3 --every 12
"""
import argparse, json, os, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.special import softmax

from sim.n16h import common as C
from sim.n16h import flow as F


class AugFloor(F.Aug):
    def __init__(self, P, tau, mode, eta):
        super().__init__(P, tau, mode, None)
        self.cfg = eta  # dict(lam=..., glie=bool)

    def mix(self, t):
        if self.cfg.get('glie'):
            e = min(0.5, 1. / np.sqrt(1. + t)); return 1. - e
        return self.cfg['lam']

    def mu(self, t, m):
        lam = self.mix(t); return (1. - lam) / self.n + lam * m, lam

    def rhs(self, t, z, alpha):
        n = self.n; r, x, m = z[:n], z[n:2 * n], z[2 * n:]
        mu, _ = self.mu(t, m)
        rt = r / self.tau
        return np.concatenate([-alpha * self.M.grad(r, mu), rt - rt.mean() - x, self.rate(t) * (softmax(x) - m)])

    def jac(self, t, z, alpha):
        n = self.n; r, x, m = z[:n], z[n:2 * n], z[2 * n:]
        mu, lam = self.mu(t, m)
        p = softmax(x); e = self.rate(t); I = np.eye(n)
        J = np.zeros((3 * n, 3 * n))
        J[:n, :n] = -alpha * self.M.H(r, mu)
        J[:n, 2 * n:] = -alpha * lam * self.M.Dmu_g(r, mu)
        J[n:2 * n, :n] = (I - 1. / n) / self.tau
        J[n:2 * n, n:2 * n] = -I
        J[2 * n:, n:2 * n] = e * (np.diag(p) - np.outer(p, p))
        J[2 * n:, 2 * n:] = -e * I
        return J


def run(task):
    # F.trajectory builds Aug(P, tau, kind, task['eta']); swap in the floor version for the remedy variants.
    if task['remedy'] != 'avg':
        F.Aug = AugFloor
    else:
        F.Aug = AugFloor.__mro__[1]
    r = F.safe(task)
    r['remedy'] = task['remedy']
    return r


REMEDIES = [('avg', None, 1.), ('avgfl0.9', dict(lam=.9), .9), ('avgfl0.5', dict(lam=.5), .5), ('avgglie', dict(glie=True), 1.)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ranks', type=int, nargs='+', required=True); ap.add_argument('--every', type=int, default=12)
    ap.add_argument('--cell-seconds', type=float, default=40.); ap.add_argument('--smoke', type=int, default=0)
    a = ap.parse_args(); t0 = time.monotonic()
    out = Path(os.environ.get('LOOP_RUN_DIR', 'out_avgfloor')); out.mkdir(parents=True, exist_ok=True)
    tasks = []; fails = []
    for m in C.matrices():
        if m['rank'] not in a.ranks: continue
        bt, bf, _ = F.build(m, m['window_tau_indices'], a.cell_seconds)
        fails += bf
        base = [t for t in bt if t['variant'] == 'avg' and t['n16c_unstable']]
        base.sort(key=lambda t: (t['tau_index'], t['alpha_index'], t['start']))
        cells = sorted({(t['tau_index'], t['alpha_index']) for t in base})[::a.every]
        cells = set(cells)
        # floor fixed points per tau from the 'on' tasks of the same build
        fp = {(t['tau_index'], t['lam']): t['x_star'] for t in bt if t['variant'] == 'on'}
        for t in base:
            if (t['tau_index'], t['alpha_index']) not in cells: continue
            for name, cfg, lam in REMEDIES:
                key = (t['tau_index'], lam)
                if key not in fp: continue
                tt = dict(t, remedy=name, eta=cfg, x_star=fp[key])
                tt['refs'] = dict(t['refs'], p_variant=softmax(np.array(fp[key])))
                tasks.append(tt)
    if a.smoke: tasks = tasks[:a.smoke]
    print('tasks', len(tasks), 'fixed-point failures', len(fails), flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        futs = [pool.submit(run, t) for t in tasks]
        for k, fu in enumerate(as_completed(futs)):
            rows.append(fu.result())
            if k % 100 == 0: print('done', k + 1, 'of', len(tasks), round(time.monotonic() - t0), 's', flush=True)
    keep = ('rank', 'tau', 'tau_index', 'alpha_index', 'remedy', 'start', 'fate', 'resolved', 'converged', 'oscillation_amplitude',
            'min_supported_p_end', 't_end', 'wall_capped', 'l1_end', 'powerlaw_slope', 'limit_nearest', 'regularized_gap_Etau', 'seconds')
    with (out / 'avgfloor_cells.jsonl').open('w') as fh:
        for r in rows: fh.write(json.dumps(C.clean({k: r.get(k) for k in keep})) + '\n')
    metrics = {}
    for name, _, _ in REMEDIES:
        rr = [r for r in rows if r['remedy'] == name]
        if not rr: continue
        metrics[f'{name}_converged_share'] = sum(r['converged'] for r in rr) / len(rr)
        metrics[f'{name}_n'] = len(rr)
        for fate in ('oscillating', 'lock_in', 'slow', 'error'):
            metrics[f'{name}_{fate}'] = sum(r['fate'] == fate for r in rr)
        metrics[f'{name}_wall_capped'] = sum(bool(r.get('wall_capped')) for r in rr)
    # matched: cells where plain averaging failed
    idx = {}
    for r in rows: idx[(r['rank'], r['tau_index'], r['alpha_index'], r['start'], r['remedy'])] = r['converged']
    failed = [k[:4] for k, v in idx.items() if k[4] == 'avg' and not v]
    for name, _, _ in REMEDIES[1:]:
        got = [idx.get(k + (name,)) for k in failed]; got = [g for g in got if g is not None]
        metrics[f'{name}_rescues_avg_failures'] = sum(got) / len(got) if got else None
    metrics['avg_failures'] = len(failed); metrics['fixed_point_failures'] = len(fails)
    C.write(out / 'result.json', dict(metrics=metrics, ranks=a.ranks, every=a.every, seconds=time.monotonic() - t0))
    print('METRICS', json.dumps(C.clean(metrics)), flush=True)


if __name__ == '__main__':
    main()
