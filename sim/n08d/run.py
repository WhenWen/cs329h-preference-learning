"""n08d arms. Run on compute hosts with: bash sim/n08d/run.sh <mode> [options]

Modes
  pop      population flow at one (lam, point): start 1e-3 (primary, scored) and start 1 (global evidence).
  sampled  tabular or MLP sampled run at one (lam, point): batch B (primary), 16 B (noise reference for the
           quasi-cycle test) and the population flow at the same cell (the reference label), in parallel.
  sweep    population flow on the C2 alpha grid for several lam (one start size).
  control  contract checks (numpy stepper == n08 torch loop; lam-scaled Jacobian == n01 model) and the
           population lam = 1 centre cell at r0107's horizon 100 (expected E0 = 0.19999997).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import pickle
import time

import numpy as np

from sim.n08d import core

ROOT = Path(os.environ.get('LOOP_RUN_DIR', '/tmp/n08d'))
RUN = os.environ.get('LOOP_RUN_ID', 'local')
OUT = ROOT / 'shared/results/block8'
FIG = ROOT / 'shared/figures'


def progress(fraction, metrics):
    ROOT.mkdir(parents=True, exist_ok=True)
    line = (json.dumps({'fraction': float(fraction), 'metrics': metrics}, allow_nan=False, default=float) + '\n').encode()
    fd = os.open(ROOT / 'progress.jsonl', os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o644)
    try:
        os.write(fd, line)
    finally:
        os.close(fd)


def clean(v):
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, (np.floating, float)):
        v = float(v)
        return v if math.isfinite(v) else None
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), indent=2, allow_nan=False))


class Bucket:
    """Checkpoints in $LOOP_GCS_DIR/ckpt (resume after preemption or resubmission)."""

    def __init__(self):
        uri = os.environ.get('LOOP_GCS_DIR', '')
        self.bucket = None
        if uri.startswith('gs://'):
            from google.cloud import storage
            name, prefix = uri[5:].split('/', 1)
            self.bucket = storage.Client().bucket(name)
            self.prefix = prefix.rstrip('/') + '/ckpt/'

    def save(self, name, obj):
        if self.bucket is None:
            return
        blob = self.bucket.blob(self.prefix + name)
        blob.upload_from_string(pickle.dumps(obj))

    def load(self, name):
        if self.bucket is None:
            return None
        blob = self.bucket.blob(self.prefix + name)
        return pickle.loads(blob.download_as_bytes()) if blob.exists() else None


def wandb_run(name, config, rid):
    import wandb
    run = wandb.init(project='cs329h-cycles', mode='online', id=rid, resume='allow', name=name, config=clean(config),
                     settings=wandb.Settings(init_timeout=120))
    if not run.url or run.settings.mode != 'online':
        raise RuntimeError('Online W&B is required; no valid online run URL')
    return run


def save_trace(stem, trace, row):
    OUT.mkdir(parents=True, exist_ok=True)
    data = np.asarray(trace)
    np.savez_compressed(OUT / f'{stem}.npz', trace=data, columns=np.array(core.COLUMNS))
    import csv
    with (OUT / f'{stem}.csv').open('w') as f:
        w = csv.writer(f)
        w.writerow(core.COLUMNS[:13])
        step = max(1, len(data) // 20000)
        w.writerows(np.round(data[::step, :13], 10).tolist())
    write_json(OUT / f'{stem}.json', row)


def figure(stem, title, traces):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    colors = ['#0072B2', '#D55E00', '#009E73', '#CC79A7']
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8))
    for (label, trace), col in zip(traces, colors):
        a = np.asarray(trace)
        axes[0].plot(a[:, 0], a[:, 1], color=col, lw=.6, label=label)
        tail = a[a[:, 0] >= .8 * a[-1, 0]]
        axes[1].plot(tail[:, 0], tail[:, 1], color=col, lw=.6, label=label)
    a = np.asarray(traces[0][1])
    tail = a[a[:, 0] >= .8 * a[-1, 0]]
    axes[2].plot(tail[:, 0], tail[:, 4:13], lw=.5)
    axes[0].set(xlabel='Policy time', ylabel=r'Exploitability $E_0$', title='Whole run')
    axes[1].set(xlabel='Policy time', ylabel=r'$E_0$', title='Last 20% (readout window)')
    axes[2].set(xlabel='Policy time', ylabel='Response probability', title=f'{traces[0][0]}: policy, last 20%')
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(FIG / f'{stem}.{ext}', dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------- workers

def pop_worker(lam, alpha, size, horizon=None):
    row, trace = core.population(lam, alpha, size, horizon)
    return row, trace


def sweep_worker(lam, alpha, size):
    return core.population(lam, alpha, size)[0]


def sampled_worker(cfg, batch, role):
    lam, alpha, kind, opt = cfg['lam'], cfg['alpha'], cfg['kind'], cfg['optimizer']
    R, X = core.make_nets(kind, 1e-3, cfg['seed'])
    Kr, Kx = core.kernel(R), core.kernel(X)
    dt, ev = core.configure_step(Kr, Kx, alpha, lam, cfg['step_scale'])
    krate = float(ev.real.max())
    f, theory = core.theory_label(lam, alpha)
    stable = bool(f['formula_stable'] and krate < 0)
    requested = max(30 / max(abs(f['formula_rate']), 1e-12), 30 / max(abs(krate), 1e-12))
    H = min(1e6, max(100. if stable else 1000., requested))
    if cfg.get('horizon'):
        H = float(cfg['horizon'])
    total = int(math.ceil(H / dt))
    head_stride = max(1, int(.8 * total / 4000))
    tail_stride = max(1, int(.2 * total / 16384))
    tail_start = int(.8 * total)
    rng = np.random.default_rng(cfg['seed'] + (0 if role == 'primary' else 1000))
    cls = core.SGD if opt == 'sgd' else core.Adam
    ropt, xopt = cls(R.params, alpha * dt), cls(X.params, dt)
    stem = f"n08d_{cfg['arm']}_{role}_B{batch}_{RUN}"
    key = hashlib.sha256(json.dumps(dict(cfg={k: v for k, v in cfg.items() if k != 'budget_h'}, batch=batch, role=role),
                                    sort_keys=True).encode()).hexdigest()[:16]
    bucket = Bucket()
    ck_name = f'{cfg["arm"]}_{role}_{key}.pkl'
    saved = bucket.load(ck_name)
    step_i, trace, elapsed_prev = 0, [], 0.
    rid = hashlib.sha256((RUN + stem).encode()).hexdigest()[:20]
    if saved is not None:
        R.params[:] = saved['R']
        X.params[:] = saved['X']
        ropt.load(saved['ropt'])
        xopt.load(saved['xopt'])
        rng.bit_generator.state = saved['rng']
        step_i, trace, elapsed_prev, rid = saved['step'], saved['trace'], saved['elapsed'], saved['rid']
    config = dict(cfg, batch=batch, role=role, dt=dt, horizon=H, total_steps=total, kernel_rate=krate,
                  formula_rate=f['formula_rate'], theory_label=theory, tau=core.TAU, n=core.N, c=core.C)
    run = wandb_run(stem, config, rid)
    start = time.monotonic()
    last_ck = last_log = start
    budget = cfg['budget_h'] * 3600 - 150

    def observe():
        r, x = R.out(), X.out()
        if not (np.isfinite(r).all() and np.isfinite(x).all()):
            raise FloatingPointError('Nonfinite outputs: numerical failure, not a label')
        t = step_i * dt
        if not trace or trace[-1][0] != t:
            trace.append(core.observation(t, r, x))

    def checkpoint():
        bucket.save(ck_name, dict(R=R.params, X=X.params, ropt=ropt.state(), xopt=xopt.state(),
                                  rng=rng.bit_generator.state, step=step_i, trace=trace,
                                  elapsed=elapsed_prev + time.monotonic() - start, rid=rid))

    if not trace:
        observe()
    complete = True
    while step_i < total:
        core.step(R, X, ropt, xopt, lam, batch, rng)
        step_i += 1
        if step_i % (tail_stride if step_i >= tail_start else head_stride) == 0 or step_i == total:
            observe()
        if step_i % 2000 == 0:
            now = time.monotonic()
            if now - last_log >= 15:
                observe()
                o = trace[-1]
                m = dict(step=step_i, policy_time=o[0], exploitability_E0=o[1], regularized_gap_Etau=o[2], l1=o[3],
                         pmax=max(o[4:13]), batch=batch)
                run.log(m, step=step_i)
                if role == 'primary':
                    progress(min(.99, step_i / total), m)
                last_log = now
            if now - last_ck >= 300:
                checkpoint()
                last_ck = now
            if now - start + elapsed_prev >= budget:
                complete = False
                break
    observe()
    checkpoint()
    wall = elapsed_prev + time.monotonic() - start
    row = core.readout(trace, alpha, deterministic=False)
    if not complete:
        row.update(label='unresolved', sublabel='unresolved (budget)')
    row.update(kind=kind, optimizer=opt, lam=lam, alpha=alpha, batch=batch, role=role, seed=cfg['seed'], dt=dt,
               steps=step_i, total_steps=total, complete=complete, target_horizon=H, requested_horizon=requested,
               kernel_rate=krate, formula_rate=f['formula_rate'], max_real_eigenvalue=krate,
               efolds_formula=step_i * dt * abs(f['formula_rate']), efolds_kernel=step_i * dt * abs(krate),
               theory_label=theory, kernel_stable=bool(krate < 0), wall_hours=wall / 3600, tracking_url=run.url,
               cyclic_share_kappa=1., initial_reward_kernel_eigs=np.linalg.eigvalsh(Kr).tolist(),
               initial_policy_kernel_eigs=np.linalg.eigvalsh(Kx).tolist())
    if kind == 'mlp':
        row['final_reward_kernel_eigs'] = np.linalg.eigvalsh(core.kernel(R)).tolist()
        row['final_policy_kernel_eigs'] = np.linalg.eigvalsh(core.kernel(X)).tolist()
    save_trace(stem, trace, row)
    run.summary.update(clean({k: v for k, v in row.items() if not isinstance(v, list)}))
    run.finish()
    return row, trace


# ---------------------------------------------------------------- modes

STATE_KEYS = ('exploitability_E0', 'regularized_gap_Etau', 'max_real_eigenvalue', 'oscillation_amplitude',
              'cyclic_share_kappa')


def finish(metrics, state, tracking_url, section):
    (ROOT / 'shared/results/sections').mkdir(parents=True, exist_ok=True)
    (ROOT / 'shared/results/sections' / f'block8_n08d_{RUN}.md').write_text(section)
    progress(1., metrics)
    write_json(ROOT / 'result.json', dict(metrics=metrics, state=state, cost=0., tracking_url=tracking_url))
    print(json.dumps(clean(dict(metrics=metrics, tracking_url=tracking_url))), flush=True)


def mode_pop(args):
    alpha = core.point_alpha(args.point, args.lam)
    run = wandb_run(f'n08d_{args.arm}_{RUN}', dict(mode='pop', lam=args.lam, alpha=alpha, point=args.point),
                    hashlib.sha256((RUN + args.arm).encode()).hexdigest()[:20])
    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context('spawn')) as pool:
        rows = list(pool.map(pop_worker, [args.lam] * 2, [alpha] * 2, [1e-3, 1.]))
    for (row, trace), size in zip(rows, (1e-3, 1.)):
        if trace is None:
            raise RuntimeError(f'Population solver failed at start {size}: {row}')
        save_trace(f'n08d_{args.arm}_start{size:g}_{RUN}', trace, row)
    (small, tsmall), (large, tlarge) = rows
    figure(f'n08d_{args.arm}_{RUN}', f'Population flow, lam={args.lam}, alpha={alpha:.4g}: {small["sublabel"]}',
           [('start 1e-3', tsmall), ('start 1', tlarge)])
    metrics = dict(label_agreement=small['theory_agreement'], theory_agreement=small['theory_agreement'],
                   label_agreement_large=large['theory_agreement'],
                   oscillation_amplitude=small['oscillation_amplitude'], E0_tail_mean=small['exploitability_E0'],
                   E0_quantile_range=small['E0_quantile_range'],
                   policy_oscillation_amplitude=small['policy_oscillation_amplitude'], pmax_tail_mean=small['pmax_tail_mean'], min_policy=small['min_policy'],
                   leader_index=small['leader_index'], leader_switches=small['leader_switches'],
                   lockin_horizon_over_escape=small['lockin_horizon_over_escape'], horizon=small['horizon'],
                   efolds=small['efolds'])
    state = {k: small.get(k) for k in STATE_KEYS}
    state.update(label=small['label'], sublabel=small['sublabel'], theory_label=small['theory_label'],
                 label_large=large['label'], rows=[small, large])
    run.summary.update(clean(metrics))
    url = run.url
    run.finish()
    finish(metrics, state, url, f"""# n08d population flow, lam = {args.lam}, alpha = {alpha:.4g}

MEASURED (arm {RUN}): label {small['sublabel']} from start 1e-3 (D1 theory: {small['theory_label']});
start 1: {large['sublabel']}. E0 tail mean {small['exploitability_E0']:.4g}, tail range {small['oscillation_amplitude']:.3g},
largest per-response policy range {small['policy_oscillation_amplitude']:.3g},
min p {small['min_policy']:.3g}, leader switches in tail {small['leader_switches']}, horizon {small['horizon']:.4g}.
Traces: results/block8/n08d_{args.arm}_start*_{RUN}.(csv|npz|json); figure figures/n08d_{args.arm}_{RUN}.png.
""")


def mode_sampled(args):
    alpha = core.point_alpha(args.point, args.lam)
    cfg = dict(arm=args.arm, kind=args.kind, optimizer=args.optimizer, lam=args.lam, alpha=alpha, point=args.point,
               seed=args.seed, step_scale=args.step_scale, budget_h=args.budget_h, horizon=args.horizon)
    check = None
    if args.kind == 'mlp':
        check = core.torch_reference_check(args.optimizer, args.lam, alpha)
        print('torch reference check', json.dumps(check), flush=True)
        if not (check['kernel_error'] < 1e-10 and check['trajectory_error'] < 1e-9):
            raise AssertionError(f'numpy stepper does not reproduce the n08 torch loop: {check}')
    progress(0., dict(alpha=alpha, lam=args.lam))
    with ProcessPoolExecutor(3, mp_context=multiprocessing.get_context('spawn')) as pool:
        fp = pool.submit(sampled_worker, cfg, args.batch, 'primary')
        fr = pool.submit(sampled_worker, cfg, args.batch * args.noise_factor, 'noise')
        fpop = pool.submit(pop_worker, args.lam, alpha, 1e-3, args.horizon)
        (primary, tp), (ref, tr), (pop, tpop) = fp.result(), fr.result(), fpop.result()
    if tpop is None:
        raise RuntimeError(f'Population reference failed: {pop}')
    if not (primary['complete'] and ref['complete']):
        write_json(OUT / f'n08d_{args.arm}_partial_{RUN}.json', dict(primary=primary, noise=ref, population=pop))
        print('Budget exhausted before the horizon; checkpoint saved, resubmit to resume.', flush=True)
        raise SystemExit(3)
    primary = core.apply_noise_test(primary, ref, args.noise_factor)
    save_trace(f'n08d_{args.arm}_population_{RUN}', tpop, pop)
    figure(f'n08d_{args.arm}_{RUN}', f'{args.kind} {args.optimizer}, lam={args.lam}, alpha={alpha:.4g}: '
           f'{primary["sublabel"]} (population: {pop["sublabel"]})',
           [(f'B={args.batch}', tp), (f'B={args.batch * args.noise_factor}', tr), ('population', tpop)])
    metrics = dict(label_agreement=core.agree(primary['label'], pop['label']),
                   theory_agreement=core.agree_theory(primary['label'], pop['theory_label']),
                   oscillation_amplitude=primary['oscillation_amplitude'], E0_tail_mean=primary['exploitability_E0'],
                   E0_quantile_range=primary['E0_quantile_range'],
                   policy_oscillation_amplitude=primary['policy_oscillation_amplitude'],
                   policy_quantile_range=primary['policy_quantile_range'], pmax_tail_mean=primary['pmax_tail_mean'], min_policy=primary['min_policy'],
                   leader_index=primary['leader_index'], leader_switches=primary['leader_switches'],
                   noise_slope_vs_B=primary['noise_slope_vs_B'],
                   lockin_horizon_over_escape=primary['lockin_horizon_over_escape'],
                   population_oscillation_amplitude=pop['oscillation_amplitude'],
                   population_policy_oscillation_amplitude=pop['policy_oscillation_amplitude'], horizon=primary['horizon'],
                   efolds_kernel=primary['efolds_kernel'], wall_hours=max(primary['wall_hours'], ref['wall_hours']))
    if check:
        metrics['torch_trajectory_error'] = check['trajectory_error']
    state = {k: primary.get(k) for k in STATE_KEYS}
    state.update(label=primary['label'], sublabel=primary['sublabel'], population_label=pop['label'],
                 population_sublabel=pop['sublabel'], theory_label=pop['theory_label'], noise_label=ref['label'],
                 rows=dict(primary=primary, noise=ref, population=pop), torch_reference_check=check)
    finish(metrics, state, primary['tracking_url'], f"""# n08d {args.kind} {args.optimizer}, lam = {args.lam}, alpha = {alpha:.4g}

MEASURED (arm {RUN}, seed {args.seed}): B = {args.batch} label {primary['sublabel']}; B = {args.batch * args.noise_factor}
label {ref['sublabel']} (E0 5-95% range slope vs B {primary['noise_slope_vs_B']:.3g}); population flow at the same cell:
{pop['sublabel']}; D1 theory: {pop['theory_label']}. E0 tail mean {primary['exploitability_E0']:.4g}, tail range
{primary['oscillation_amplitude']:.3g}, policy range {primary['policy_oscillation_amplitude']:.3g}, min p {primary['min_policy']:.3g}, leader switches {primary['leader_switches']},
horizon {primary['horizon']:.4g} ({primary['efolds_kernel']:.3g} e-folds of the initial-kernel rate). W&B {primary['tracking_url']}.
Traces: results/block8/n08d_{args.arm}_*_{RUN}.(csv|npz|json); figure figures/n08d_{args.arm}_{RUN}.png.
""")


def mode_sweep(args):
    lams = [float(v) for v in args.lams.split(',')]
    tasks = [(lam, float(a), args.size) for lam in lams for a in np.logspace(-2, 4, 25)]
    run = wandb_run(f'n08d_{args.arm}_{RUN}', dict(mode='sweep', lams=lams, size=args.size),
                    hashlib.sha256((RUN + args.arm).encode()).hexdigest()[:20])
    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(sweep_worker, *t) for t in tasks]
        for i, fut in enumerate(futures):
            row = fut.result()
            rows.append(row)
            progress((i + 1) / len(tasks), dict(done=i + 1))
    import pandas as pd
    frame = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / f'n08d_{args.arm}_{RUN}.csv', index=False)
    failures = int((~frame.solver_success.astype(bool)).sum())
    ok = frame[frame.solver_success.astype(bool)]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(5.5, 3))
    styles = dict(converged=('#0072B2', 'o'), oscillating=('#D55E00', '^'), locked=('#CC79A7', 's'),
                  drifting=('#999999', 'x'))
    for lab, (col, mk) in styles.items():
        h = ok[ok.label == lab]
        ax.scatter(h.alpha, h.lam, c=col, marker=mk, s=18, label=lab)
    for lam in lams:
        lo, hi = core.window(lam)
        if lo:
            ax.plot([lo, hi], [lam, lam], color='k', lw=.6)
    ax.set(xscale='log', xlabel=r'$\alpha$ (reward speed / policy speed)', ylabel=r'on-policy share $\lambda$',
           title=f'Population flow, F1 n=9, c=.2, tau=.05, start {args.size:g}; line = D1 window')
    ax.legend(fontsize=7, frameon=False, loc='lower left')
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(FIG / f'n08d_{args.arm}_{RUN}.{ext}', dpi=180)
    unstable = ok[ok.theory_label != 'converged']
    metrics = dict(label_agreement=float((frame.theory_agreement.fillna(0)).mean()) if 'theory_agreement' in frame else 0.,
                   solver_failures=failures, cells=len(frame),
                   oscillating_share_in_window=float((unstable.label == 'oscillating').mean()) if len(unstable) else 0.,
                   locked_share_in_window=float((unstable.label == 'locked').mean()) if len(unstable) else 0.,
                   oscillation_amplitude=float(ok.oscillation_amplitude.max()),
                   policy_oscillation_amplitude=float(ok.policy_oscillation_amplitude.max()))
    for lam in lams:
        u = unstable[unstable.lam == lam]
        metrics[f'oscillating_share_in_window_lam{lam:g}'] = float((u.label == 'oscillating').mean()) if len(u) else 0.
    state = {k: float(ok[k].max()) for k in STATE_KEYS if k in ok}
    state['aggregation'] = 'max over cells; per-cell rows in the CSV'
    run.summary.update(clean(metrics))
    url = run.url
    run.finish()
    finish(metrics, state, url, f"""# n08d population sweep {args.arm}

MEASURED (arm {RUN}): lam in {lams}, 25 alpha (C2 grid), start {args.size:g}. Metrics {json.dumps(clean(metrics))}.
Table results/block8/n08d_{args.arm}_{RUN}.csv; figure figures/n08d_{args.arm}_{RUN}.png.
""")
    if failures:
        raise RuntimeError(f'{failures} solver failures (rows saved)')


def mode_control(args):
    from sim.block08.n01_reference import Model
    errs = []
    for lam in (.5, .9, 1.):
        for alpha in (.04, .54, 36., 3.6e4):
            J = core.linearization(np.eye(core.N) - 1 / core.N, np.eye(core.N) - 1 / core.N, alpha, lam)
            ref = Model(core.N, core.C, core.TAU, alpha, lam).jac(0, np.zeros(16))
            errs.append(float(np.abs(J - ref).max() / max(1., np.abs(ref).max())))
            f = core.formula(core.N, core.C, core.TAU, alpha, lam)
            errs.append(abs(float(np.linalg.eigvals(ref).real.max()) - f['formula_rate']) / max(1., abs(f['formula_rate'])))
    jac_err = max(errs)
    assert jac_err < 1e-9, jac_err
    checks = {f'{o}_lam{lam:g}': core.torch_reference_check(o, lam, 36.) for o in ('sgd', 'adam') for lam in (1., .5)}
    traj_err = max(c['trajectory_error'] for c in checks.values())
    kern_err = max(c['kernel_error'] for c in checks.values())
    assert traj_err < 1e-9 and kern_err < 1e-10, checks
    tab = core.Tabular(np.zeros(core.N))
    assert np.allclose(core.kernel(tab), np.eye(core.N) - 1 / core.N)
    lo, hi = core.window(.5)
    assert abs(lo - 1.54) < .02 and abs(hi - 841) < 3, (lo, hi)
    lo9, hi9 = core.window(.9)
    assert abs(lo9 - .448) < .005 and abs(hi9 - 2891) < 10, (lo9, hi9)
    row, trace = core.population(1., 36., 1e-3, horizon=args.horizon or 100.)
    if trace is None:
        raise RuntimeError(row)
    save_trace(f'n08d_control_pop_l1_center_{RUN}', trace, row)
    run = wandb_run(f'n08d_{args.arm}_{RUN}', dict(mode='control'), hashlib.sha256((RUN + args.arm).encode()).hexdigest()[:20])
    metrics = dict(exploitability_E0=row['exploitability_E0'], control_pass=float(abs(row['exploitability_E0'] - .19999997) < 1e-4),
                   label_agreement=row['theory_agreement'], oscillation_amplitude=row['oscillation_amplitude'],
                   jacobian_error=jac_err, torch_trajectory_error=traj_err, torch_kernel_error=kern_err)
    state = {k: row.get(k) for k in STATE_KEYS}
    state.update(label=row['label'], sublabel=row['sublabel'], torch_checks=checks,
                 reference='r0107: population lam=1 alpha=36 horizon 100, E0 0.1999999679, label diverged (lock-in)')
    run.summary.update(clean(metrics))
    url = run.url
    run.finish()
    finish(metrics, state, url, f"""# n08d control

MEASURED (arm {RUN}): lam-scaled Jacobian vs n01 model max rel. error {jac_err:.2g}; numpy stepper vs n08 torch loop
(SGD, Adam; lam 1, .5; 300 steps) max output error {traj_err:.2g}; population lam = 1, alpha = 36, horizon
{row['horizon']:g}: {row['sublabel']}, E0 {row['exploitability_E0']:.10f} (r0107: 0.1999999679).
""")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=('pop', 'sampled', 'sweep', 'control'))
    ap.add_argument('--arm', required=True)
    ap.add_argument('--lam', type=float, default=1.)
    ap.add_argument('--point', default='center')
    ap.add_argument('--kind', choices=('tabular', 'mlp'), default='tabular')
    ap.add_argument('--optimizer', choices=('sgd', 'adam'), default='sgd')
    ap.add_argument('--batch', type=int, default=4096)
    ap.add_argument('--noise-factor', type=int, default=16)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--step-scale', type=float, default=1.)
    ap.add_argument('--budget-h', type=float, default=5.)
    ap.add_argument('--horizon', type=float, default=None)
    ap.add_argument('--lams', default='0.5,0.75,0.9,0.95,0.99,1')
    ap.add_argument('--size', type=float, default=1e-3)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    dict(pop=mode_pop, sampled=mode_sampled, sweep=mode_sweep, control=mode_control)[args.mode](args)


if __name__ == '__main__':
    main()
