"""n28 (E5) shard: NLHF algorithms and our remedies on real cyclic matrices.

Usage (compute hosts only):  bash sim/n28/run.sh sim.n28.run --source n16b --shard 0 --shards 25 [--smoke]
Per matrix: P (interior), Borda, maximal lottery (LP), p_tau* (IPO fixed point = regularized Nash, T2), d_BT (on-policy
DPO fixed point, lambda = 1) and the lambda = .9 floor fixed point, at tau in logspace(-3, 0, 13). Window label per tau:
the two-timescale Jacobian at d_BT over n16h's 25-point alpha grid (numpy spectrum; 'window' if any alpha is unstable).
NLHF rows (sim.n28.nlhf): every method x step config x tau x start (small = p_tau* + 1e-3 d, large = p_tau* + 1 d with
n16h's direction d, ref = uniform) with the exact oracle at a matched budget of Q evaluations; a sampled-oracle row
(k = 32 opponents per response per evaluation, seed 0) at tau in {0.01, 0.1}, start ref, Q_s evaluations.
Remedy rows (n16h's flow, horizon and fate rules C4/C5): on-policy lambda = 1, floor lambda = .9 and 1/t averaging, at the
worst alpha (largest Re) of each tau in {.0032, .01, .032, .1, .32}, starts small and large. Skipped for n16c mode 'all'
(n16h and n16k already ran those 48 matrices; reused, not rerun).
"""
import argparse
import json
import math
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.special import softmax

from sim.n28 import nlhf as N
from sim.n28 import sources as S

TAUS = np.logspace(-3, 0, 13)
ALPHAS = np.logspace(-2, 4, 25)
REMEDY_TAU_INDICES = (2, 4, 6, 8, 10)
SAMPLED_TAU_INDICES = (4, 8)
METHODS = ('plain', 'nashmd', 'nashema', 'egpo', 'omwu', 'omwu_reg', 'comal', 'fpavg')
TAG = 'v1'


def clean(v):
    if isinstance(v, dict): return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [clean(x) for x in v]
    if isinstance(v, np.ndarray): return clean(v.tolist())
    if isinstance(v, np.bool_): return bool(v)
    if isinstance(v, np.integer): return int(v)
    if isinstance(v, (np.floating, float)): return float(v) if np.isfinite(v) else None
    return v


def progress(out, fraction, **m):
    with (Path(out) / 'progress.jsonl').open('a') as f: f.write(json.dumps(clean(dict(fraction=fraction, metrics=m))) + '\n')


def shared_prefix():
    gcs = os.environ.get('LOOP_GCS_DIR', '')
    if not gcs.startswith('gs://'): return None
    return gcs.rstrip('/').rsplit('/', 1)[0] + f'/n28-shared/{TAG}'


def upload(name, text):
    from google.cloud import storage
    prefix = shared_prefix()
    if prefix is None: raise RuntimeError('LOOP_GCS_DIR is not gs://; cannot publish the shard table')
    b, base = prefix[5:].split('/', 1)
    storage.Client().bucket(b).blob(f'{base}/{name}').upload_from_string(text, content_type='application/json')
    return f'{prefix}/{name}'


# ----------------------------------------------------------------------------- per-matrix preparation
def prep(rec):
    from sim.n02 import block2 as flow
    from sim.n16b import driver as drv
    P = np.asarray(rec['P'], float); n = len(P)
    info = drv.matrix_info(P)
    out = dict(id=rec['id'], source=rec['source'], n=n, P=P.tolist(), cyclic=S.is_cyclic(P), kappa=info['cyclic_share_kappa'],
               maximal_lottery=np.asarray(info['maximal_lottery']).tolist(), ml_support=info['support_union'],
               borda_winners=info['borda_winners'], weak_winners=info['weak_winners'], set=info['set'], taus=[], fails=[])
    for ti, tau in enumerate(TAUS):
        row = dict(tau_index=ti, tau=float(tau))
        try: row['x_ipo'] = drv.fixed_point(P, tau, 1., 'ipo')[0].tolist()
        except Exception as e: out['fails'].append(dict(tau_index=ti, which='ipo', error=str(e)[:200]))
        try: row['x_dpo'] = drv.fixed_point(P, tau, 1., 'dpo')[0].tolist()
        except Exception as e: out['fails'].append(dict(tau_index=ti, which='dpo', error=str(e)[:200]))
        if ti in REMEDY_TAU_INDICES:
            try: row['x_dpo09'] = drv.fixed_point(P, tau, .9, 'dpo')[0].tolist()
            except Exception as e: out['fails'].append(dict(tau_index=ti, which='dpo0.9', error=str(e)[:200]))
        if 'x_dpo' in row:
            m = flow.Model(P, tau, 1.); xs = np.array(row['x_dpo']); rates = []
            for a in ALPHAS:
                J = drv.flow_jacobian(m, xs, a)
                rates.append(float(np.max(np.linalg.eigvals(J).real)) / max(float(np.linalg.norm(J, 2)), 1e-300))
            rates = np.array(rates)
            row.update(max_real_eigenvalue_rel=float(rates.max()), worst_alpha_index=int(rates.argmax()),
                       window=bool(rates.max() > 1e-8), window_unresolved=bool(abs(rates.max()) <= 1e-7),
                       unstable_alpha_indices=np.flatnonzero(rates > 1e-8).tolist())
            J = drv.flow_jacobian(m, xs, ALPHAS[row['worst_alpha_index']])
            row['max_real_eigenvalue'] = float(np.max(np.linalg.eigvals(J).real))
        out['taus'].append(row)
    return out


# ----------------------------------------------------------------------------- NLHF job
def nlhf_job(job):
    try:
        return _nlhf_job(job)
    except Exception:
        return dict(error=traceback.format_exc()[-3000:], id=job['M']['id'], method=job['method'], sampled=job['sampled'])


def _nlhf_job(job):
    from sim.n02 import block2 as flow
    from sim.n16b import driver as drv
    M = job['M']; method = job['method']; sampled = job['sampled']; Q = job['Q']
    t0 = time.monotonic()
    P = np.array(M['P']); n = len(P); A = P - .5; Amax = float(np.abs(A).max())
    pml = np.array(M['maximal_lottery']); d = flow.unit_direction(n, 2 * n)[n:]
    T = max(1, int(Q // N.EVALS[method]))
    rows = []
    for tr in M['taus']:
        if 'x_ipo' not in tr: continue
        ti = tr['tau_index']
        if sampled and ti not in SAMPLED_TAU_INDICES: continue
        xi = np.array(tr['x_ipo']); pt = softmax(xi)
        starts = [('ref', np.zeros(n))] if sampled else [('small', xi + 1e-3 * d), ('large', xi + 1. * d), ('ref', np.zeros(n))]
        for sname, th0 in starts:
            for k, (params, paper) in enumerate(N.configs(method, tr['tau'], Amax, T)):
                rows.append(dict(tau=tr['tau'], tau_index=ti, start=sname, theta0=th0, params=params, paper=paper, cfg=k,
                                 target=pml if method in N.TARGET_ML else pt, p_tau=pt,
                                 p_dpo=softmax(np.array(tr['x_dpo'])) if 'x_dpo' in tr else None, window=tr.get('window'),
                                 max_real_eigenvalue=tr.get('max_real_eigenvalue')))
    if not rows: return dict(id=M['id'], method=method, sampled=sampled, rows=[], seconds=0.)
    target = np.array([r['target'] for r in rows]); support = target > 1e-4
    res = N.run(method, P, rows, Q, target, support, sampled=sampled, k=32, seed=0)
    fate = N.fates(res, sampled)
    pe = res['p_end']; tau = np.array([r['tau'] for r in rows])
    etau = N.etau_rows(A, pe, tau); e0 = (pe @ A.T).max(1)
    out = []
    for i, r in enumerate(rows):
        try: d_mlset = drv.nash_set_distance(P, pe[i])
        except Exception: d_mlset = None
        d_bt = float(np.abs(pe[i] - r['p_dpo']).sum()) if r['p_dpo'] is not None else None
        hit = int(res['first_hit_iter'][i])
        out.append(dict(id=M['id'], source=M['source'], method=method, sampled=sampled, tau_index=r['tau_index'], tau=r['tau'],
                        window=r['window'], max_real_eigenvalue=r['max_real_eigenvalue'], start=r['start'], cfg=r['cfg'],
                        params=r['params'], paper=r['paper'], fate=fate[i], converged=fate[i] == 'converged',
                        oscillation_amplitude=float(res['amp'][i]), d_target=float(res['d_end'][i]),
                        target='maximal_lottery' if method in N.TARGET_ML else 'p_tau_star',
                        d_ml=float(np.abs(pe[i] - pml).sum()), d_ml_set=d_mlset, d_ptau=float(np.abs(pe[i] - r['p_tau']).sum()),
                        d_bt=d_bt, exploitability_E0=float(e0[i]), regularized_gap_Etau=float(etau[i]),
                        oracle_calls_to_1e6=(hit * N.EVALS[method] * (n * 32 if sampled else 1)) if hit > 0 else None,
                        oracle_calls_total=T * N.EVALS[method] * (n * 32 if sampled else 1), iterations=T,
                        min_supported_tail=float(res['min_supported_tail'][i]), powerlaw_cert=bool(res['powerlaw_cert'][i]),
                        p_end=pe[i].tolist()))
    return dict(id=M['id'], method=method, sampled=sampled, rows=out, seconds=time.monotonic() - t0)


# ----------------------------------------------------------------------------- remedy job (n16h flow)
def remedy_job(task):
    from sim.n16h import flow as F
    r = F.safe(task)
    keep = ('tau', 'tau_index', 'alpha', 'alpha_index', 'variant', 'lam', 'start', 'fate', 'resolved', 'converged', 'agree', 'theory',
            'max_real_eigenvalue', 'oscillation_amplitude', 't_end', 'wall_capped', 'horizon', 'l1_end', 'powerlaw_slope',
            'limit_l1', 'limit_nearest', 'exploitability_E0', 'regularized_gap_Etau', 'min_supported_p_end', 'seconds', 'error')
    o = {k: r.get(k) for k in keep}
    o.update(id=task['id'], source=task['source'], window=task['window'], method=f"flow_{task['variant']}" + ('' if task['lam'] == 1. else f"_lam{task['lam']}"))
    if r.get('m_end') is not None:
        m = np.asarray(r['m_end']); P = np.array(task['P']); A = P - .5
        o.update(m_end=m.tolist(), m_d_ptau=float(np.abs(m - task['refs']['p_tau_ipo']).sum()) if 'p_tau_ipo' in task['refs'] else None,
                 m_d_bt=float(np.abs(m - task['refs']['p_dpo']).sum()) if 'p_dpo' in task['refs'] else None,
                 m_Etau=float(N.etau_rows(A, m[None], [task['tau']])[0]), m_E0=float((A @ m).max()))
    if r.get('p_end') is not None: o['p_end'] = np.asarray(r['p_end']).tolist()
    return o


def remedy_tasks(M, seconds):
    out = []
    P = M['P']; n = M['n']
    borda = np.zeros(n); borda[M['borda_winners']] = 1. / len(M['borda_winners'])
    for tr in M['taus']:
        ti = tr['tau_index']
        if ti not in REMEDY_TAU_INDICES or 'x_dpo' not in tr or 'worst_alpha_index' not in tr: continue
        refs = dict(borda=borda, maximal_lottery=np.array(M['maximal_lottery']), p_dpo=softmax(np.array(tr['x_dpo'])))
        if 'x_ipo' in tr: refs['p_tau_ipo'] = softmax(np.array(tr['x_ipo']))
        j = tr['worst_alpha_index']; alpha = float(ALPHAS[j])
        for variant, lam, key in (('on', 1., 'x_dpo'), ('on', .9, 'x_dpo09'), ('avg', 1., 'x_dpo')):
            if key not in tr: continue
            rr = dict(refs); rr['p_variant'] = softmax(np.array(tr[key]))
            for s, size in (('small', 1e-3), ('large', 1.)):
                out.append(dict(id=M['id'], source=M['source'], window=tr.get('window'), rank=-1, tau=tr['tau'], tau_index=ti,
                                alpha=alpha, alpha_index=j, P=P, cell_seconds=seconds, n16c_unstable=bool(tr.get('window')),
                                upper_edge_band=False, variant=variant, lam=lam, eta=None, start=s, size=size,
                                x_star=tr[key], refs=rr))
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', required=True, choices=sorted(S.LOADERS))
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--shards', type=int, default=1)
    ap.add_argument('--arena-spec', default=None, help='one arena spec:dataset, e.g. stratum:code:140k')
    ap.add_argument('--view', default=None, help='one rapidata view')
    ap.add_argument('--Q', type=float, default=6e5); ap.add_argument('--Qs', type=float, default=2e4)
    ap.add_argument('--cell-seconds', type=float, default=60.); ap.add_argument('--workers', type=int, default=0)
    ap.add_argument('--smoke', action='store_true'); ap.add_argument('--max-matrices', type=int, default=0)
    a = ap.parse_args(); t0 = time.monotonic()
    out = Path(os.environ.get('LOOP_RUN_DIR', 'out_n28')); out.mkdir(parents=True, exist_ok=True)
    workers = a.workers or os.cpu_count()
    if a.source == 'arena' and a.arena_spec:
        spec, ds = a.arena_spec.rsplit(':', 1); recs = S.load_arena([(spec, ds)])
    elif a.source == 'rapidata' and a.view:
        recs = S.load_rapidata([a.view], str(out))
    else:
        recs = S.LOADERS[a.source]() if a.source != 'rapidata' else S.load_rapidata(out_dir=str(out))
    n_all = len(recs)
    recs = [r for i, r in enumerate(recs) if i % a.shards == a.shard]
    if a.max_matrices: recs = recs[:a.max_matrices]
    if a.smoke: a.Q, a.Qs, a.cell_seconds = 2e3, 500, 10.
    print(f'source {a.source}: {n_all} matrices, shard {a.shard}/{a.shards}: {len(recs)}', flush=True)
    if not recs and a.source != 'rapidata': raise SystemExit('no matrices in this shard')
    progress(out, .01, matrices=len(recs))
    preps = []; prep_err = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(prep, r): r for r in recs}
        for fu in as_completed(futs):
            try: preps.append(fu.result())
            except Exception: prep_err.append(dict(id=futs[fu]['id'], error=traceback.format_exc()[-1500:]))
    preps.sort(key=lambda m: m['id'])
    provs = {r['id']: clean(r['prov']) for r in recs}
    print(f'prepared {len(preps)}, prep errors {len(prep_err)}, {time.monotonic() - t0:.0f}s', flush=True)
    progress(out, .1, prepared=len(preps), prep_errors=len(prep_err))
    jobs = []
    for M in preps:
        for meth in METHODS:
            jobs.append(('nlhf', dict(M=M, method=meth, sampled=False, Q=a.Q)))
            jobs.append(('nlhf', dict(M=M, method=meth, sampled=True, Q=a.Qs)))
        if not (M['source'] == 'n16c' and provs[M['id']].get('mode') == 'all'):
            for t in remedy_tasks(M, a.cell_seconds): jobs.append(('remedy', t))
    # Longest first: exact NLHF jobs, then remedies, then sampled.
    jobs.sort(key=lambda j: 0 if j[0] == 'nlhf' and not j[1]['sampled'] else (1 if j[0] == 'remedy' else 2))
    rows = []; errors = []; done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(nlhf_job if k == 'nlhf' else remedy_job, j) for k, j in jobs]
        for fu in as_completed(futs):
            r = fu.result(); done += 1
            if 'rows' in r: rows.extend(r['rows'])
            elif 'error' in r and 'method' in r and 'fate' not in r: errors.append(r)
            else:
                if r.get('fate') == 'error': errors.append(dict(id=r['id'], method=r['method'], error=r.get('error')))
                rows.append(r)
            if done % max(1, len(jobs) // 20) == 0:
                progress(out, .1 + .85 * done / len(jobs), jobs_done=done, jobs=len(jobs), errors=len(errors))
                print('done', done, 'of', len(jobs), f'{time.monotonic() - t0:.0f}s', flush=True)
    mats = [{k: v for k, v in M.items() if k != 'taus'} | dict(prov=provs[M['id']], taus=[{k: v for k, v in t.items() if not k.startswith('x_')} | dict(
        p_tau=softmax(np.array(t['x_ipo'])).tolist() if 'x_ipo' in t else None, p_dpo=softmax(np.array(t['x_dpo'])).tolist() if 'x_dpo' in t else None)
        for t in M['taus']]) for M in preps]
    table = dict(tag=TAG, source=a.source, shard=a.shard, shards=a.shards, arena_spec=a.arena_spec, view=a.view, smoke=a.smoke,
                 Q=a.Q, Qs=a.Qs, n_source_matrices=n_all, matrices=mats, rows=rows, errors=errors, prep_errors=prep_err)
    text = json.dumps(clean(table), allow_nan=False)
    (out / 'n28_shard.json').write_text(text)
    name = f"{'smoke' if a.smoke else ('controls' if a.source == 'control' else 'shards')}/{a.source}-{a.arena_spec or a.view or ''}-s{a.shard:03d}of{a.shards:03d}.json".replace(':', '_')
    try: url = upload(name, text)
    except Exception as e:
        url = None; print('upload failed', repr(e), flush=True)
    # Shard-level metrics (the node's prediction is scored by the final read over all cells).
    from sim.n28.summary import summarize
    metrics, state = summarize(table)
    metrics.update(matrices=len(preps), rows=len(rows), errors=len(errors), prep_errors=len(prep_err), n_source_matrices=n_all)
    state.update(shared_table=url, wall_seconds=time.monotonic() - t0)
    cost = workers / 8 * (time.monotonic() - t0) / 3600
    (out / 'result.json').write_text(json.dumps(clean(dict(metrics=metrics, state=state, cost=cost, tracking_url='')), allow_nan=False))
    progress(out, 1., **{k: v for k, v in metrics.items() if isinstance(v, (int, float))})
    print(json.dumps(clean(metrics))[:3000], flush=True)
    if url is None and not a.smoke: raise SystemExit('shard table not published; the final read cannot see it')
    if recs and not rows or len(errors) > .2 * max(1, len(jobs)): raise SystemExit(f'too many errors: {len(errors)} of {len(jobs)}')


if __name__ == '__main__':
    main()
