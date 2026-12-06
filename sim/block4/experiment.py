"""Frozen F1 discrete grid. Execute exclusively on Iris CPU hosts."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import math
import importlib.metadata
import os
from pathlib import Path
import time
import numpy as np
from scipy.special import logsumexp, xlogy
import maps


def horizon(eigenvalues):
    rates = np.abs(np.log(np.maximum(np.abs(eigenvalues), 1e-300)))
    slow = float(rates.min())
    needed = 1_000_001 if slow < 1e-12 else math.ceil(30/slow)
    return max(1000, min(1_000_000, needed)), needed, slow


def simulate(cfg, scale, steps):
    n, tau = cfg['n'], cfg['tau']
    A = maps.circ(n, cfg['c'])
    # A centered coordinate impulse excites every nonconstant Fourier mode.
    direction = maps.centered(np.eye(n)[0])
    direction /= np.linalg.norm(direction)
    x = scale*direction
    warm = None
    tail_start = int(.8*steps)
    tail_min, tail_max = np.ones(n), np.zeros(n)
    tail_sum = np.zeros(n)
    half_sum = [np.zeros(n), np.zeros(n)]
    half_count = [0, 0]
    count = 0
    max_tail_dist = 0.
    max_distance = 0.
    max_residual = 0.
    max_x = float(np.max(np.abs(x)))
    samples = []
    sample_stride = max(1, steps//100)
    status = None
    p = maps.sm(x)
    initial_distance = float(np.abs(p-1/n).sum())
    for t in range(1, steps+1):
        x, warm, residual = maps.update(x, cfg, A, warm)
        max_residual = max(max_residual, residual)
        if not np.all(np.isfinite(x)) or np.max(np.abs(x)) > 1e6:
            status = 'diverged'
            break
        p = maps.sm(x)
        distance = float(np.abs(p-1/n).sum())
        max_distance = max(max_distance, distance)
        max_x = max(max_x, float(np.max(np.abs(x))))
        if np.min(p) == 0:
            status = 'numerically_saturated'
            break
        if t >= tail_start:
            tail_min = np.minimum(tail_min, p)
            tail_max = np.maximum(tail_max, p)
            tail_sum += p
            count += 1
            half = int(t >= int(.9*steps))
            half_sum[half] += p
            half_count[half] += 1
            max_tail_dist = max(max_tail_dist, distance)
        if t % sample_stride == 0 or t == 1 or t == steps:
            samples.append({'step': t, 'p': p.tolist(), 'l1_uniform': distance})
    # On divergence, p retains the last valid iterate; do not invent a uniform policy.
    amplitude = float((tail_max-tail_min).sum()) if count else None
    tail_drift = (float(np.abs(half_sum[0]/half_count[0]-half_sum[1]/half_count[1]).sum())
                  if min(half_count) else None)
    if status is None:
        if max_tail_dist < 1e-7:
            status = 'converged'
        elif amplitude < 1e-7:
            status = 'other_fixed_point'
        else:
            status = 'persistent_oscillation' if tail_drift < max(1e-6, .05*amplitude) else 'unresolved_transient'
    Ap = A@p
    gap = tau*(logsumexp(Ap/tau)-np.log(n)+np.sum(xlogy(p, n*p)))
    return dict(start_size=scale, steps_completed=t, label=status,
                final_p=p.tolist(), tail_mean=(tail_sum/count).tolist() if count else None,
                l1_distance_to_fixed_point=float(np.abs(p-1/n).sum()),
                max_tail_distance=max_tail_dist if count else None,
                oscillation_amplitude=amplitude, tail_mean_drift=tail_drift,
                exploitability_E0=float(Ap.max()), regularized_gap_Etau=float(gap),
                max_solver_residual=max_residual, max_abs_logit=max_x,
                initial_distance=initial_distance, max_distance=max_distance,
                perturbation_growth=max_distance/initial_distance,
                trajectory=samples)


def cell(cfg):
    before = time.monotonic()
    cfg = cfg.copy()
    target, eta = maps.prediction(cfg)
    if eta is not None:
        cfg['eta'] = eta
    eig = np.linalg.eigvals(target)
    expected_radius = float(np.max(np.abs(eig)))
    numeric = maps.jacobian(cfg, 1e-5)
    refined = maps.jacobian(cfg, 5e-6)
    numeric_eig = np.linalg.eigvals(refined)
    radius = float(np.max(np.abs(numeric_eig)))
    steps, required, slow = horizon(eig)
    label = 'stable' if expected_radius < 1-1e-10 else ('unstable' if expected_radius > 1+1e-10 else 'marginal')
    trajectories = [simulate(cfg, s, steps) for s in (1e-3, 1.)]
    for tr in trajectories:
        if label == 'stable':
            tr['agrees'] = tr['label'] == 'converged'
        elif label == 'unstable':
            # Require observed departure; a nonconverged tail alone is insufficient.
            tr['agrees'] = (tr['label'] in ('persistent_oscillation', 'other_fixed_point', 'diverged')
                            and (tr['start_size'] == 1. or tr['perturbation_growth'] > 2))
        else:
            tr['agrees'] = None
    return dict(**cfg, effective_damping=maps.calibration(cfg)[0],
                spectral_radius=radius, predicted_radius=expected_radius,
                max_modulus_error=abs(radius-expected_radius),
                jacobian_entry_error=float(np.max(np.abs(refined-target))),
                jacobian_refinement_error=float(np.max(np.abs(numeric-refined))),
                max_real_eigenvalue=float(numeric_eig.real.max()),
                max_log_modulus=float(np.log(radius)), predicted_label=label,
                planned_steps=steps, required_steps=required, horizon_capped=required>steps,
                slowest_absolute_log_modulus=slow, cyclic_share_kappa=1.,
                trajectories=trajectories, cpu_wall_seconds=time.monotonic()-before)


def aggregate(rows):
    strict = [r for r in rows if r['predicted_label'] != 'marginal']
    def agreement(start):
        return sum(r['trajectories'][start]['agrees'] for r in strict)/len(strict) if strict else 0.
    finite = [r for r in strict if r['mode'] == 'finite']
    metrics = dict(label_agreement=agreement(0),
                   label_agreement_finite_k=(sum(r['trajectories'][0]['agrees'] for r in finite)/len(finite)
                                             if finite else agreement(0)),
                   large_start_agreement=agreement(1),
                   label_agreement_all_cells=sum(r['trajectories'][0]['agrees'] is True for r in rows)/len(rows),
                   max_modulus_error=max(r['max_modulus_error'] for r in rows),
                   max_jacobian_entry_error=max(r['jacobian_entry_error'] for r in rows),
                   max_jacobian_refinement_error=max(r['jacobian_refinement_error'] for r in rows),
                   cells=len(rows), strict_cells=len(strict), marginal_cells=len(rows)-len(strict),
                   capped_cells=sum(r['horizon_capped'] for r in rows),
                   unresolved_trajectories=sum(t['label'] in ('unresolved_transient', 'numerically_saturated')
                                              for r in rows for t in r['trajectories']))
    for k in (1, 10):
        sub = [r for r in finite if r['k'] == k]
        if sub:
            metrics[f'label_agreement_k{k}'] = sum(r['trajectories'][0]['agrees'] for r in sub)/len(sub)
    trajectories = [t for r in rows for t in r['trajectories']]
    state = dict(exploitability_E0=max(t['exploitability_E0'] for t in trajectories),
                 regularized_gap_Etau=max(t['regularized_gap_Etau'] for t in trajectories),
                 max_real_eigenvalue=max(r['max_real_eigenvalue'] for r in rows),
                 oscillation_amplitude=max((t['oscillation_amplitude'] or 0) for t in trajectories),
                 cyclic_share_kappa=1.,
                 max_solver_residual=max(t['max_solver_residual'] for t in trajectories),
                 note='State scalars are maxima over cells and starts; use rows for joint values.')
    return metrics, state


class Store:
    def __init__(self):
        self.prefix = os.environ.get('LOOP_GCS_DIR', '')
        self.bucket = None
        if self.prefix.startswith('gs://'):
            from google.cloud import storage
            bucket, _, key = self.prefix[5:].partition('/')
            self.bucket = storage.Client().bucket(bucket)
            self.key = key.rstrip('/')+'/block4/'
        elif self.prefix:
            raise RuntimeError('Block 4 requires the specified CPU GCS pool')

    def read(self, name):
        if self.bucket:
            blob = self.bucket.blob(self.key+name)
            if blob.exists():
                return blob.download_as_text()
        return None

    def write(self, name, text):
        if self.bucket:
            self.bucket.blob(self.key+name).upload_from_string(text, content_type='application/json')


def identifier(cfg):
    return tuple(cfg[k] for k in ('algorithm', 'mode', 'n', 'c', 'tau', 'lam', 'b', 'k'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--algorithm', choices=['IPO', 'DPO'], default='IPO')
    parser.add_argument('--mode', choices=['exact', 'finite'], default='exact')
    parser.add_argument('--n', type=int, default=3)
    parser.add_argument('--tau', type=float, default=.1)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--control', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--reuse-checkpoint', help='GCS checkpoint of completed cells; no recomputation')
    args = parser.parse_args()
    out = Path(os.environ['LOOP_RUN_DIR'])
    out.mkdir(parents=True, exist_ok=True)
    store = Store()
    if args.control:
        from check import checks
        check_error = checks()
        configs = [dict(algorithm=alg, mode='exact', n=3, c=.37, tau=.07, lam=0., b=.1, k=0)
                   for alg in ('IPO', 'DPO')]
    elif args.smoke:
        from check import checks
        check_error = checks()
        configs = [dict(algorithm=alg, mode=mode, n=n, c=.37, tau=.07, lam=lam, b=.5, k=k)
                   for alg in ('IPO', 'DPO') for mode, k in [('exact', 0), ('finite', 1), ('finite', 10)]
                   for n in (3, 9) for lam in (0., 1.)]
    else:
        configs = [dict(algorithm=args.algorithm, mode=args.mode, n=args.n, c=c, tau=args.tau,
                        lam=lam, b=b, k=k)
                   for c in (.05, .1, .2, .3, .45) for lam in (0., .25, .5, .75, 1.)
                   for b in (.01, .1, .5) for k in ((0,) if args.mode=='exact' else (1, 10))]
    with (out/'progress.jsonl').open('a') as f:
        f.write(json.dumps({'fraction': 0., 'metrics': {}})+'\n')
    previous = store.read('checkpoint.json')
    if previous is None and args.reuse_checkpoint:
        from google.cloud import storage
        if not args.reuse_checkpoint.startswith('gs://'):
            raise ValueError('Reuse checkpoint must be a gs:// URI')
        bucket, key = args.reuse_checkpoint[5:].split('/', 1)
        previous = storage.Client().bucket(bucket).blob(key).download_as_text()
    rows = json.loads(previous) if previous else []
    valid = {identifier(c) for c in configs}
    assert all(identifier(r) in valid for r in rows), 'Checkpoint/config mismatch'
    done = {identifier(r) for r in rows}
    pending = [c for c in configs if identifier(c) not in done]
    failures = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(cell, cfg): cfg for cfg in pending}
        for future in as_completed(futures):
            try:
                row = future.result()
            except Exception as error:
                failure = {'config': futures[future], 'error': repr(error)}
                failures.append(failure)
                print(json.dumps({'cell_failed': failure}), flush=True)
                continue
            rows.append(row)
            payload = json.dumps(rows, allow_nan=False)
            (out/'checkpoint.json').write_text(payload)
            if len(rows) % 5 == 0 or len(rows) == len(configs):
                store.write('checkpoint.json', payload)
            progress = dict(fraction=len(rows)/len(configs), metrics=aggregate(rows)[0])
            with (out/'progress.jsonl').open('a') as f:
                f.write(json.dumps(progress)+'\n')
            print(json.dumps({'completed': len(rows), 'total': len(configs),
                              'cell': identifier(row), 'predicted': row['predicted_label'],
                              'labels': [t['label'] for t in row['trajectories']]}), flush=True)
    if failures:
        store.write('checkpoint.json', json.dumps(rows, allow_nan=False))
        store.write('failures.json', json.dumps(failures))
        (out/'failures.json').write_text(json.dumps(failures))
        raise RuntimeError(f'{len(failures)} cells failed; successful cells checkpointed for recovery')
    assert len(rows) == len(configs) > 0
    store.write('checkpoint.json', json.dumps(rows, allow_nan=False))
    rows.sort(key=identifier)
    metrics, state = aggregate(rows)
    if args.control or args.smoke:
        metrics['qualification_error'] = check_error
        if args.control:
            assert metrics['label_agreement'] == 1.
            assert metrics['large_start_agreement'] == 1.
            metrics['control_agreement'] = 1.
    flat = []
    for r in rows:
        for tr in r['trajectories']:
            flat.append({**{k: v for k, v in r.items() if k != 'trajectories'},
                         **{k: v for k, v in tr.items() if k not in ('trajectory', 'final_p', 'tail_mean')}})
    with (out/'cells.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=sorted({key for row in flat for key in row}))
        writer.writeheader()
        writer.writerows(flat)
    store.write('cells.csv', (out/'cells.csv').read_text())
    result = dict(metrics=metrics, state=state, cost=0., tracking_url='',
                  rows=[{**r, 'trajectories': [{k: v for k, v in t.items() if k != 'trajectory'}
                                              for t in r['trajectories']]} for r in rows],
                  artifacts={'checkpoint': store.prefix+'/block4/checkpoint.json',
                             'cells': store.prefix+'/block4/cells.csv'},
                  run_id=os.environ.get('LOOP_RUN_ID'),
                  reused_checkpoint=args.reuse_checkpoint,
                  package_versions={name: importlib.metadata.version(name)
                                    for name in ('numpy', 'scipy', 'google-cloud-storage')},
                  note='Measured deterministic population trajectories. CPU only; zero accelerator-hours. '
                       'Primary agreement uses small start and strict T3 cells. Finite maps use matched damping. '
                       'Persistent oscillation is an observational label, not a proved limit cycle. '
                       'max_real_eigenvalue is Re(eigenvalue of discrete map); stability uses its modulus.')
    text = json.dumps(result, allow_nan=False)
    (out/'result.json').write_text(text)
    with (out/'progress.jsonl').open('a') as f:
        f.write(json.dumps({'fraction': 1., 'metrics': metrics})+'\n')
    store.write('result.json', text)
    print(json.dumps(metrics), flush=True)


if __name__ == '__main__':
    main()
