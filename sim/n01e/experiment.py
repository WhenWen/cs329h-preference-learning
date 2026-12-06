"""Continue only r3279 large-start misses. Numerical execution is remote only."""
import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.integrate import Radau
from scipy.special import logsumexp, softmax, xlogy
from sim.n01.experiment import Model, Store, RTOL, ATOL, observation_times

HERE = Path(__file__).parent
DENOMINATOR, ORIGINAL_MATCHES, MISS_COUNT = 5625, 5371, 254
STATE_KEYS = ('exploitability_E0', 'regularized_gap_Etau', 'max_real_eigenvalue',
              'oscillation_amplitude', 'cyclic_share_kappa')


def load_parents():
    rows = list(csv.DictReader((HERE/'parent_misses.csv').open()))
    for i, row in enumerate(rows):
        for key, val in list(row.items()):
            if val in ('True', 'False'):
                row[key] = val == 'True'
            elif key == 'final_centered_coordinates':
                row[key] = json.loads(val)
            elif val == '':
                row[key] = None
            else:
                try:
                    row[key] = float(val)
                except ValueError:
                    pass
        row['n'] = int(row['n'])
        row['cell_id'] = i
        assert row['start_size'] == 1 and row['solver_success'] and not row['label_match']
        assert row['formula_stable'] and len(row['final_centered_coordinates']) == 2*(row['n']-1)
    assert len(rows) == MISS_COUNT
    keys = {(r['n'],r['c'],r['tau'],r['alpha'],r['lam']) for r in rows}
    assert len(keys) == MISS_COUNT
    meta = json.loads((HERE/'parent_metrics.json').read_text())['metrics']
    assert meta['large_start_cells'] == DENOMINATOR
    assert meta['large_start_disagreements'] == MISS_COUNT
    return rows


def region(row):
    if row['alpha_edge_low'] is None:
        return 'no_window'
    if row['alpha'] < row['alpha_edge_low']:
        return 'below_window'
    if row['alpha'] > row['alpha_edge_high']:
        return 'above_window'
    return 'inside_window'


def score(recovered):
    return (ORIGINAL_MATCHES + recovered)/DENOMINATOR


def measure(model, times, states):
    n, tau = model.n, model.tau
    logits = model.Q@states[n-1:]
    p = softmax(logits, axis=0)
    ap = model.A@p
    dist = np.abs(p-1/n).sum(axis=0)
    amp = float(np.ptp(p, axis=1).sum())
    split = len(times)//2
    ratio = float(np.ptp(p[:,split:], axis=1).sum()/max(np.ptp(p[:,:split],axis=1).sum(), 1e-15))
    residual = float(np.linalg.norm(model.rhs(times[-1], states[:,-1]), ord=np.inf))
    converged = bool(dist.max()<1e-6 and amp<1e-6 and residual<1e-6)
    persistent = amp>1e-5 and .5<ratio<2
    pmin = p.min(axis=0)
    logmin = logits.min(axis=0)-logsumexp(logits,axis=0)
    # Relative thresholds detect motion on extremely starved faces without
    # confusing roundoff with a return. A tiny range alone is not convergence.
    rising = bool(logmin[-1]-logmin[0]>1e-7 and np.min(np.diff(logmin))>=-1e-8)
    E0 = ap.max(axis=0)
    Etau = tau*(logsumexp(ap/tau,axis=0)-math.log(n)) + tau*np.sum(xlogy(p,p*n),axis=0)
    return dict(label='converged' if converged else ('limit cycle' if persistent else 'diverged'),
                label_match=converged, solver_success=True, residual=residual,
                l1_distance=float(dist[-1]), l1_tail_max=float(dist.max()),
                oscillation_amplitude=amp, tail_half_amplitude_ratio=ratio,
                tail_min_policy=float(pmin.min()), min_policy_tail_start=float(pmin[0]),
                min_policy_final=float(pmin[-1]), log_min_policy_change=float(logmin[-1]-logmin[0]),
                monotone_min_p_rise=rising, tail_state_norm_max=float(np.abs(states).max()),
                exploitability_E0=float(E0.mean()), exploitability_E0_final=float(E0[-1]),
                regularized_gap_Etau=float(Etau.mean()), regularized_gap_Etau_final=float(Etau[-1]),
                cyclic_share_kappa=1., final_centered_coordinates=states[:,-1].tolist(),
                tail_samples=len(times))


def classify(parent, obs):
    if region(parent)=='below_window' and obs['label']=='converged':
        return 'below_window_slow_return'
    if obs['label']!='converged' and obs['monotone_min_p_rise'] and obs['oscillation_amplitude']<1e-5:
        return 'face_starvation'
    if region(parent)=='above_window' and obs['label']!='converged':
        return 'upper_edge_hysteresis_candidate'
    return 'other'


def escape_predictions(parent, model):
    r, x, p, _, _ = model.unpack(np.asarray(parent['final_centered_coordinates']))
    # D0 is explicitly the reward range at H; also retain the original range.
    rng = np.random.default_rng(0)
    direction = rng.normal(size=model.n); direction -= direction.mean()
    direction /= np.linalg.norm(direction)
    D0 = float(np.ptp(r))
    log_t = math.log(model.tau/parent['alpha']) + D0/model.tau
    return dict(D0_reward_range_at_H=D0, D0_initial_reward_range=float(np.ptp(direction)),
                logit_range_at_H=float(np.ptp(x)), min_policy_at_H=float(p.min()),
                escape_k=1., escape_prediction_origin='H; additional time, scaling estimate, unit k',
                escape_time_mixed=(model.n*D0/(parent['alpha']*(1-parent['lam'])) if parent['lam']<1 else None),
                escape_time_onpolicy=(math.exp(log_t) if log_t<700 else None),
                log_escape_time_onpolicy=log_t)


class BudgetExhausted(RuntimeError):
    pass


def integrate(store, model, parent, factor, start_t, start_y, deadline):
    """Radau accepted-step loop permits exact wall-budget checkpoints, no reruns."""
    target = factor*parent['horizon']
    rng = np.random.default_rng(0)
    rng.normal(size=model.n)  # same sample stream as the original observation grid
    times = observation_times(target, rng)
    checkpoint = store.root/'checkpoints'/f"cell{parent['cell_id']:03d}_{factor}H.npz"
    checkpoint.parent.mkdir(exist_ok=True)
    states = np.empty((len(start_y),len(times)))
    filled, nfev, njev = 0, 0, 0
    t, y = start_t, start_y
    if checkpoint.exists():
        with np.load(checkpoint) as saved:
            assert float(saved['target']) == target
            t, y = float(saved['t']), saved['y']
            filled, nfev, njev = int(saved['filled']), int(saved['nfev']), int(saved['njev'])
            states[:,:filled] = saved['states']
    last_save = time.monotonic()
    solver = None
    def save():
        tmp = checkpoint.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, t=t, y=y, target=target, filled=filled, states=states[:,:filled],
                            nfev=nfev+(solver.nfev if solver else 0),
                            njev=njev+(solver.njev if solver else 0))
        tmp.replace(checkpoint)
        store.put(checkpoint)
        store.progress(min(.99, t/(100*parent['horizon'])),
                       dict(cell_id=parent['cell_id'], target_factor=factor, reached_t=t,
                            target_t=target, tail_samples_saved=filled))
    if t < target:
        solver = Radau(model.rhs,t,y,target,rtol=RTOL,atol=ATOL,jac=model.jac)
        while solver.status=='running':
            if time.monotonic() >= deadline:
                save()
                raise BudgetExhausted(f'checkpointed at t={t} of {target}; resume this arm')
            message = solver.step()
            if solver.status=='failed':
                save()
                raise RuntimeError(message)
            t, y = float(solver.t), solver.y.copy()
            end = int(np.searchsorted(times,t,side='right'))
            if end>filled:
                states[:,filled:end] = solver.dense_output()(times[filled:end])
                filled = end
            if time.monotonic()-last_save>30:
                save(); last_save=time.monotonic()
        save()
    assert filled == len(times) and t == target and np.isfinite(states).all()
    obs = measure(model,times,states)
    obs.update(horizon=target, horizon_factor=factor,
               max_real_eigenvalue=parent['max_real_eigenvalue'], nfev=nfev+(solver.nfev if solver else 0),
               njev=njev+(solver.njev if solver else 0), slow=False)
    obs['mechanism_class'] = classify(parent,obs)
    # Save the policy tail for independent classification and figures.
    out = store.root/'shared/results/block1/n01e'
    out.mkdir(parents=True,exist_ok=True)
    tail = out/f"cell{parent['cell_id']:03d}_{factor}H_{store.run}_tail.csv"
    np.savetxt(tail,np.column_stack((times,softmax(model.Q@states[model.m:],axis=0).T)),
               delimiter=',',header='t,'+','.join(f'p{i}' for i in range(model.n)),comments='')
    store.put(tail)
    return obs


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cell',type=int,required=True)
    parser.add_argument('--max-wall-seconds',type=float,default=1050.)
    args=parser.parse_args()
    started=time.monotonic(); deadline=started+args.max_wall_seconds
    parents=load_parents(); parent=parents[args.cell]
    assert 0<=args.cell<len(parents)
    model=Model(*(parent[k] for k in ('n','c','tau','alpha','lam')))
    store=Store(); store.restore(); store.progress(0.,dict(cell_id=args.cell))
    out=store.root/'shared/results/block1/n01e'; out.mkdir(parents=True,exist_ok=True)
    done_path=store.root/'checkpoints'/f'cell{args.cell:03d}_observations.json'
    done_path.parent.mkdir(exist_ok=True)
    observations=json.loads(done_path.read_text()) if done_path.exists() else {}
    t=parent['horizon']; y=np.asarray(parent['final_centered_coordinates'])
    error=None
    for factor in (10,100):
        try:
            if str(factor) not in observations:
                observations[str(factor)]=integrate(store,model,parent,factor,t,y,deadline)
                done_path.write_text(json.dumps(observations,allow_nan=False)); store.put(done_path)
            obs=observations[str(factor)]
            t=obs['horizon']; y=np.asarray(obs['final_centered_coordinates'])
        except (BudgetExhausted,RuntimeError,ValueError) as exc:
            error=f'{type(exc).__name__}: {exc}'
            break
    payload=dict(cell_id=args.cell, parent=parent, parent_review='r3279',
                 parent_code='04045427a058d8f0fd4055bb006bc4d2fe9f6f72',
                 parent_csv_sha256=hashlib.sha256((HERE/'parent_misses.csv').read_bytes()).hexdigest(),
                 region=region(parent), escape_predictions=escape_predictions(parent,model),
                 observations=observations, complete='100' in observations, error=error,
                 classification_note='Operational finite-horizon classes; hysteresis remains a candidate.')
    path=out/f'cell{args.cell:03d}_{store.run}.json'
    path.write_text(json.dumps(payload,indent=2,allow_nan=False)); store.put(path)
    metrics=dict(below_window_share=sum(region(r)=='below_window' for r in parents)/MISS_COUNT,
                 label_agreement_large_original=score(0), original_denominator=DENOMINATOR,
                 original_misses=MISS_COUNT, assigned_cells=1, completed_cells=int(payload['complete']),
                 runtime_seconds=time.monotonic()-started)
    for factor in (10,100):
        obs=observations.get(str(factor))
        recovered=int(obs is not None and obs['label_match'])
        metrics[f'recovered_large_{factor}H']=recovered
        metrics[f'label_agreement_large_{factor}H']=score(recovered)
        metrics[f'completed_large_{factor}H']=int(obs is not None)
        metrics[f'nonconverged_large_{factor}H']=int(obs is not None and not obs['label_match'])
        metrics[f'unresolved_large_{factor}H']=int(obs is None or not obs['label_match'])
        for cls in ('below_window_slow_return','face_starvation','upper_edge_hysteresis_candidate','other'):
            metrics[f'class_{cls}_{factor}H']=int(obs is not None and obs['mechanism_class']==cls)
    metrics['label_agreement']=metrics['label_agreement_large_100H']
    latest=observations.get('100',observations.get('10',parent))
    state={k:latest[k] for k in STATE_KEYS}
    state.update(cell_id=args.cell, region=region(parent), reached_horizon=latest['horizon'],
                 score_scope='Partial strict lower bound: original matches plus this arm only. Reader must sum recovered counts across 254 unique cells.',
                 original_denominator=DENOMINATOR, complete=payload['complete'])
    store.progress(1. if payload['complete'] else .99,metrics)
    store.result(metrics,state,artifact=str(path.relative_to(store.root)),error=error,
                 note='CPU only, zero accelerator-hours. Nonconverged finite tails remain unresolved globally; no attractor proof.')
    if error:
        raise SystemExit(75)  # preserve checkpoints and request resumable recovery

if __name__=='__main__': main()
