"""n16h flow shard: nonlinear fate of two-timescale BT reward learning on the unstable real judge matrices (n16c),
and whether a sampling floor, an EMA of past policies or 1/t past-policy averaging restores convergence.

Model (same as n16b/n16c, sim.n02.block2): r' = -alpha * mu .* ((S(r) - P) mu), x' = Pi r / tau - x, p = softmax(x).
Variants of the sampling distribution mu:
  on-policy with floor  mu = (1 - lam)/n + lam p,       lam in {1, .99, .9, .5}
  EMA                   mu = m, m' = eta (p - m),        eta in {.01, .1, 1}
  1/t averaging         mu = m, m' = (p - m) / (1 + t)   (T5 in log time; G2')
Starts (C3): the variant's fixed point plus 1e-3 and 1 times the fixed centred direction in (r, x); m(0) = p(0).
Upper-edge coexistence probe (G1'): size-3 starts in a second direction at the three alpha grid points just above the
largest unstable alpha at each tau, on-policy lam = 1 and .9.
Fates: converged / lock_in (min p < 1e-6 with a quiet tail) / oscillating (policy tail amplitude > 1e-3) / slow.
Numerical work: compute hosts only.
"""
import argparse
import json
import math
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import softmax

from sim.n02 import block2 as flow
from sim.n16b import driver as drv
from sim.n16h import common as C

T_CAP = 1e5          # on-policy and EMA horizon cap (time units)
T_AVG = 1e7          # 1/t averaging horizon (power-law convergence, L8)
T_MIN = 2000.
AMP_OSC = 1e-3
STARVE = 1e-6


class Aug:
    """Two-timescale flow with the sampling distribution m as extra state."""

    def __init__(self, P, tau, mode, eta):
        self.M = flow.Model(P, tau, 1.)
        self.n = len(P); self.tau = tau; self.mode = mode; self.eta = eta

    def rate(self, t):
        return self.eta if self.mode == 'ema' else 1. / (1. + t)

    def rhs(self, t, z, alpha):
        n = self.n; r, x, m = z[:n], z[n:2 * n], z[2 * n:]
        rt = r / self.tau
        return np.concatenate([-alpha * self.M.grad(r, m), rt - rt.mean() - x, self.rate(t) * (softmax(x) - m)])

    def jac(self, t, z, alpha):
        n = self.n; r, x, m = z[:n], z[n:2 * n], z[2 * n:]
        p = softmax(x); e = self.rate(t); I = np.eye(n)
        J = np.zeros((3 * n, 3 * n))
        J[:n, :n] = -alpha * self.M.H(r, m)
        J[:n, 2 * n:] = -alpha * self.M.Dmu_g(r, m)
        J[n:2 * n, :n] = (I - 1. / n) / self.tau
        J[n:2 * n, n:2 * n] = -I
        J[2 * n:, n:2 * n] = e * (np.diag(p) - np.outer(p, p))
        J[2 * n:, 2 * n:] = -e * I
        return J

    def reduced(self, z, alpha):
        U = self.M.U; Z = np.zeros_like(U)
        B = np.block([[U, Z, Z], [Z, U, Z], [Z, Z, U]])
        return B.T @ self.jac(0., z, alpha) @ B


def direction(n, which):
    if which == 'xl':
        v = np.random.default_rng(1).standard_normal(2 * n)
        v[:n] -= v[:n].mean(); v[n:] -= v[n:].mean()
        return v / np.linalg.norm(v)
    return flow.unit_direction(n, 2 * n)


class Wall(Exception):
    pass


def trajectory(task):
    t_start = time.monotonic()
    P = np.array(task['P']); n = len(P); tau = task['tau']; alpha = task['alpha']
    xs = np.array(task['x_star']); ps = softmax(xs); kind = task['variant']
    zstar = np.r_[tau * xs, xs]
    d = direction(n, task['start']); z0 = zstar + task['size'] * d
    out = dict(task)
    for k in ('P', 'x_star', 'refs'): out.pop(k, None)
    # Local prediction at the variant's fixed point.
    if kind == 'on':
        m = flow.Model(P, tau, task['lam'])
        J = drv.flow_jacobian(m, xs, alpha)
        rate, theory, prec = drv.spectrum(J, lambda: drv.mp_flow(m, xs, alpha))
        f = lambda t, z: m.flow_rhs(z, alpha)
        jac = lambda t, z: m.flow_jac_full(z, alpha)
        full_star = zstar
    else:
        a = Aug(P, tau, kind, task.get('eta'))
        full_star = np.r_[zstar, ps]
        z0 = np.r_[z0, softmax(z0[n:])]
        if kind == 'ema':
            Jr = a.reduced(full_star, alpha); ev = np.linalg.eigvals(Jr)
            rate = float(ev.real.max()); thr = 1e-8 * float(np.linalg.norm(Jr, 2)); prec = 53
            theory = 'unstable' if rate > thr else ('stable' if rate < -thr else 'sign-unresolved')
        else:
            rate, theory, prec = -1.0, 'stable', None  # G2': averaged-flow Jacobians have Re = -1 in log time
        f = lambda t, z: a.rhs(t, z, alpha)
        jac = lambda t, z: a.jac(t, z, alpha)
    if kind == 'avg':
        T = T_AVG; required = T_AVG; slow_flag = False
    else:
        required = 30. / max(abs(rate), 1e-300)
        T = float(min(T_CAP, max(T_MIN, required))); slow_flag = required > T_CAP
    U = np.eye(n) - 1. / n
    convtol = 1e-9 * max(1., float(np.max(np.abs(xs))))

    def dev(z):
        zz = z - full_star
        return float(np.linalg.norm(np.concatenate([U @ zz[:n], U @ zz[n:2 * n]] + ([zz[2 * n:]] if len(z) > 2 * n else []))))

    cap = task['cell_seconds']

    def rhs(t, z):
        if time.monotonic() - t_start > cap: raise Wall()
        return f(t, z)

    def ev_conv(t, z): return dev(z) - convtol
    ev_conv.terminal = True; ev_conv.direction = -1
    supp = ps > 1e-4  # responses the fixed point supports; lock-in = one of them starved
    t_max = max(T, T_CAP)
    bounds = [0.] + [10. * math.sqrt(10.) ** k for k in range(40) if 10. * math.sqrt(10.) ** k < t_max * .9999] + [T, t_max]
    bounds = sorted(set(bounds))
    ts, ps_list = [0.], [softmax(z0[n:2 * n])]
    z = z0.copy(); t_end = 0.; converged = False; wall = False; solver = None; err = None; extended = False
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        if lo >= T * .9999:
            # Past the planned horizon, continue only a quiet starved state (to measure lock-in persistence / escape).
            recent = np.array(ps_list[-300:])
            if not (recent[:, supp].min() < STARVE and np.ptp(recent, axis=0).max() < AMP_OSC): break
            extended = True
        te = np.linspace(lo, hi, 301)[1:]
        sol = None
        for method in ('LSODA', 'Radau'):
            try:
                sol = solve_ivp(rhs, (lo, hi), z, method=method, jac=jac, rtol=1e-9, atol=1e-12, t_eval=te, events=[ev_conv])
                if sol.success: solver = method; break
                err = sol.message; sol = None
            except Wall:
                wall = True; sol = None; break
            except Exception as e:
                err = repr(e); sol = None
        if sol is None: break
        if sol.y.shape[1]:
            ts.extend(sol.t.tolist()); ps_list.extend(softmax(sol.y[n:2 * n], axis=0).T)
        if sol.status == 1 and len(sol.t_events[0]):
            z = sol.y_events[0][0]; t_end = float(sol.t_events[0][0]); converged = True
            ts.append(t_end); ps_list.append(softmax(z[n:2 * n])); break
        z = sol.y[:, -1]; t_end = hi
    ts = np.array(ts); pp = np.array(ps_list)
    l1 = np.abs(pp - ps).sum(1); minp = pp[:, supp].min(1)
    tail = pp[ts >= .8 * t_end] if t_end > 0 else pp[-1:]
    amp = float(np.ptp(tail, axis=0).max()) if len(tail) > 1 else 0.
    pe = pp[-1]
    if not converged and dev(z) < convtol: converged = True
    powerlaw = None
    if kind == 'avg' and not converged:
        # Pre-declared certificate: l1 to p* < 1e-6 at the end, or a >= 100x fall from t = 1e5 to the end with no
        # regrowth over the last decade (max over [T/10, T] at most 1.5x its value at T/10).
        sel = ts >= 1e5
        if l1[-1] < 1e-6: converged = True
        elif sel.sum() > 2 and t_end >= T_AVG * .999:
            seg = l1[sel]; last = l1[ts >= T_AVG / 10]
            powerlaw = float(math.log10(max(seg[0], 1e-300) / max(seg[-1], 1e-300)) / math.log10(ts[sel][-1] / ts[sel][0]))
            if seg[-1] <= seg[0] / 100. and last.max() <= 1.5 * last[0]:
                converged = True
    if converged: fate = 'converged'
    elif amp > AMP_OSC: fate = 'oscillating'
    elif minp[-1] < STARVE: fate = 'lock_in'
    else: fate = 'slow'
    # Oscillation is resolved once the run covers min(T, max(100, 300/|rate|)): >= 300 e-folds of the linear rate, i.e.
    # a saturated wave, not a transient (rotating waves at large alpha are too stiff to reach t = 2000 within the wall).
    t_osc = min(T, max(100., 300. / max(abs(rate), 1e-300)))
    resolved = fate == 'converged' or (fate == 'oscillating' and t_end >= t_osc) or (fate == 'lock_in' and t_end >= min(T, T_MIN))
    boundary_wave = bool(fate == 'oscillating' and tail[:, supp].min() < STARVE)
    starve = np.flatnonzero(minp < STARVE)
    t_starve = float(ts[starve[0]]) if len(starve) else None
    t_escape = None
    if len(starve):
        after = np.flatnonzero((ts > ts[starve[0]]) & (minp > .1 * ps[supp].min()))
        t_escape = float(ts[after[0]]) if len(after) else None
    hit = np.flatnonzero(l1 < 1e-6)
    t_conv = float(ts[hit[0]]) if len(hit) else None
    refs = task['refs']; mean_tail = tail.mean(0) if len(tail) else pe
    limit = {k: float(np.abs((pe if fate == 'converged' else mean_tail) - np.array(v)).sum()) for k, v in refs.items()}
    nearest = min(limit, key=limit.get)
    if theory == 'sign-unresolved': agree = False
    elif theory == 'stable': agree = fate == 'converged'
    else: agree = resolved and fate != 'converged'
    out.update(max_real_eigenvalue=rate, theory=theory, precision_bits=prec, horizon=T, required_horizon=required, slow_horizon=slow_flag,
               t_end=t_end, wall_capped=wall, solver=solver, solver_error=err if (not converged and not wall and t_end < T) else None,
               fate=fate, resolved=bool(resolved), agree=bool(agree), converged=bool(converged), oscillation_amplitude=amp,
               min_p_end=float(pe.min()), min_supported_p_end=float(minp[-1]), min_p_ever=float(minp.min()), boundary_wave=boundary_wave,
               horizon_extended=extended, t_starve=t_starve, t_escape=t_escape, t_l1_1e6=t_conv,
               l1_end=float(l1[-1]), powerlaw_slope=powerlaw, p_end=pe, limit_l1=limit, limit_nearest=nearest,
               exploitability_E0=flow.Model(P, tau, 1.).E0(pe), regularized_gap_Etau=flow.Model(P, tau, 1.).Etau(pe),
               seconds=time.monotonic() - t_start)
    return out


def safe(task):
    try:
        return trajectory(task)
    except Exception:
        r = {k: v for k, v in task.items() if k not in ('P', 'x_star', 'refs')}
        r.update(fate='error', resolved=False, agree=False, converged=False, error=traceback.format_exc()[-2000:])
        return r


def build(m, tau_indices, seconds, only=None):
    P = np.array(m['P']); n = len(P); info = drv.matrix_info(P)
    borda = np.zeros(n); borda[info['borda_winners']] = 1. / len(info['borda_winners'])
    unstable = {tuple(x) for x in m['n16c_unstable_small']['1.0']}
    tasks = []; failures = []
    for ti in tau_indices:
        tau = float(C.TAUS[ti]); fps = {}
        for lam in C.LAMS:
            try: fps[lam] = drv.fixed_point(P, tau, lam, 'dpo')[0]
            except Exception as e: failures.append(dict(tau_index=ti, lam=lam, error=str(e)))
        try: p_ipo = softmax(drv.fixed_point(P, tau, 1., 'ipo')[0])
        except Exception as e: p_ipo = None; failures.append(dict(tau_index=ti, lam='ipo', error=str(e)))
        refs = dict(borda=borda, maximal_lottery=np.array(info['maximal_lottery']))
        if p_ipo is not None: refs['p_tau_ipo'] = p_ipo
        if 1. in fps: refs['p_dpo'] = softmax(fps[1.])
        ua = [j for j, a in enumerate(C.ALPHAS) if (ti, round(float(a), 12)) in unstable]
        edge = list(range(max(ua) + 1, min(max(ua) + 4, len(C.ALPHAS)))) if ua else []
        for j, alpha in enumerate(C.ALPHAS):
            base = dict(rank=m['rank'], tau=tau, tau_index=ti, alpha=float(alpha), alpha_index=j, P=m['P'], cell_seconds=seconds,
                        n16c_unstable=(ti, round(float(alpha), 12)) in unstable, upper_edge_band=j in edge)
            variants = [dict(variant='on', lam=lam) for lam in C.LAMS] + [dict(variant='ema', eta=e, lam=1.) for e in C.ETAS] + [dict(variant='avg', lam=1.)]
            for v in variants:
                lam = v['lam'] if v['variant'] == 'on' else 1.
                if lam not in fps: continue
                r = dict(refs); r['p_variant'] = softmax(fps[lam])
                starts = [('small', 1e-3), ('large', 1.)]
                if v['variant'] == 'on' and v['lam'] in (1., .9) and j in edge: starts.append(('xl', 3.))
                for s, size in starts:
                    tasks.append(dict(base, **v, start=s, size=size, x_star=fps[lam], refs=r))
    if only: tasks = tasks[::max(1, len(tasks) // only)][:only]
    return tasks, failures, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rank', type=int, required=True); ap.add_argument('--tau-indices', type=int, nargs='+', required=True)
    ap.add_argument('--workers', type=int, default=os.cpu_count()); ap.add_argument('--cell-seconds', type=float, default=40.)
    ap.add_argument('--smoke', type=int, default=0, help='run only the first N tasks (preflight)')
    ap.add_argument('--no-upload', action='store_true')
    a = ap.parse_args(); start = time.monotonic()
    out = Path(os.environ['LOOP_RUN_DIR']); out.mkdir(parents=True, exist_ok=True)
    C.progress(out, 0., phase='start')
    m = next(x for x in C.matrices() if x['rank'] == a.rank)
    tasks, failures, info = build(m, a.tau_indices, a.cell_seconds, a.smoke or None)
    if not tasks: raise SystemExit('no tasks (all fixed points failed)')
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool, (out / 'cells.jsonl').open('w') as fp:
        futs = [pool.submit(safe, t) for t in tasks]
        for k, fu in enumerate(as_completed(futs)):
            r = fu.result(); rows.append(r); fp.write(json.dumps(C.clean(r), allow_nan=False) + '\n')
            if k % 50 == 0: C.progress(out, (k + 1) / len(tasks), done=k + 1, total=len(tasks))
    errors = sum(r['fate'] == 'error' for r in rows)
    small_on = [r for r in rows if r['variant'] == 'on' and r['start'] == 'small']
    metrics = dict(cells=len(rows), errors=errors, fixed_point_failures=len(failures),
                   label_agreement=sum(r['agree'] for r in small_on) / len(small_on) if small_on else None,
                   n_small_on=len(small_on), n_unresolved_small_on=sum(not r['resolved'] for r in small_on))
    for key, sel in [('floor_restores_convergence_share', lambda r: r['variant'] == 'on' and r['lam'] == .5),
                     ('averaging_converges_share', lambda r: r['variant'] == 'avg')]:
        rr = [r for r in rows if sel(r) and r['n16c_unstable']]
        metrics[key] = sum(r['converged'] for r in rr) / len(rr) if rr else None
    vals = lambda k: [r[k] for r in rows if r.get(k) is not None and np.isfinite(r[k])]
    state = {k: (float(np.median(vals(k))) if vals(k) else None) for k in ('exploitability_E0', 'regularized_gap_Etau', 'oscillation_amplitude')}
    state['max_real_eigenvalue'] = max(vals('max_real_eigenvalue')) if vals('max_real_eigenvalue') else None
    state.update(cyclic_share_kappa=info['cyclic_share_kappa'], rank=a.rank, tau_indices=a.tau_indices, n16c_run=m['n16c_run'],
                 judge=m['judge'], prompt=m['id'], fixed_point_failure_list=failures, wall_seconds=time.monotonic() - start,
                 scope='Shard of n16h; node verdicts come from the final-read over all shards')
    keep = ('rank', 'tau_index', 'alpha_index', 'variant', 'lam', 'eta', 'start', 'n16c_unstable', 'upper_edge_band', 'theory', 'max_real_eigenvalue',
            'fate', 'resolved', 'agree', 'converged', 'oscillation_amplitude', 'min_p_end', 't_end', 'horizon', 'slow_horizon', 'wall_capped',
            't_starve', 't_escape', 't_l1_1e6', 'l1_end', 'powerlaw_slope', 'limit_nearest', 'limit_l1', 'exploitability_E0', 'regularized_gap_Etau',
            'boundary_wave', 'min_supported_p_end', 'horizon_extended', 'seconds')
    compact = dict(rank=a.rank, tau_indices=a.tau_indices, expected=len(tasks), metrics=metrics, failures=failures,
                   rows=[{k: r.get(k) for k in keep} for r in rows])
    C.write(out / 'shard.json', compact)
    if errors > .05 * len(rows): raise SystemExit(f'{errors} of {len(rows)} trajectories raised errors; see cells.jsonl')
    if a.smoke and not a.no_upload:
        C.upload(f'smoke/r{a.rank:02d}.json', dict(ok=True)); state['smoke_listed'] = sorted(C.list_shared('smoke'))
    if not a.no_upload and not a.smoke:
        state['shared_summary'] = C.upload(f"flow/r{a.rank:02d}-t{'_'.join(map(str, a.tau_indices))}.json", compact)
    C.write(out / 'result.json', dict(metrics=metrics, state=state, cost=0., tracking_url=None,
                                      cpu_chip_hours=a.workers / 8 * state['wall_seconds'] / 3600))
    C.progress(out, 1., **{k: v for k, v in metrics.items() if not isinstance(v, (list, dict))})
    print(json.dumps(C.clean(metrics)), flush=True)


if __name__ == '__main__':
    main()
