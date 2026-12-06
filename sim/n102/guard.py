"""n102 guard: rerun a straggler's R3/R6 command at its own code snapshot with wall-clock guards.

Run with the snapshot directory (sim/n102/snap/<commit>) as the working directory:
    python ../../guard.py --task-cap 900 [--fp-cap 4] [--dump-every 180] -- sim.r3.run_r3v2 --matrix ... (original args)

What it changes, and only this:
  * dyn.integrate_chunks: the same code (dyn.py blob 4c9e2f6, identical in d520476, c28bc9aa and 9b5927cb), plus a hard
    wall-clock cap that also stops a single solve_ivp chunk. The original checks its per-trajectory budget only between
    chunks, so one stiff Radau chunk can run for hours (r0576, r7569, r7608). A capped trajectory ends exactly as a
    budget-hit one does in the original (budget=True, record up to the last finished chunk); strict scoring already
    counts budget-hit cells as failures. Trajectories that finish under the cap are bit-for-bit the original code path.
  * dyn.Model.fp_averaged (only with --fp-cap): the same LSODA warm start, stopped after --fp-cap seconds; on the cap it
    returns its start point, so fixed_point's second Newton pass decides ok/err exactly as before (a failure is then
    recorded as dpo_ok/ipo_ok False). Every capped call is logged with kind and tau. Suspected cause of r7850's
    lambda=1 analysis hang (it never reaches the trajectory stage; lambda=0.5 on the same matrix finished in 8 s).
  * faulthandler dumps every --dump-every seconds, so any remaining hang shows where it is.
"""
import argparse
import faulthandler
import os
import runpy
import sys
import time


class WallCap(Exception):
    pass


def event(_event, **kw):
    """Append one line to $LOOP_RUN_DIR/n102_guard_events.csv (workers append with O_APPEND; lines are short)."""
    d = os.environ.get("LOOP_RUN_DIR")
    if not d:
        return
    path = os.path.join(d, "n102_guard_events.csv")
    line = ",".join([_event] + [f"{k}={v}" for k, v in kw.items()]) + "\n"
    with open(path, "a") as h:
        h.write(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-cap", type=float, required=True, help="hard wall seconds per trajectory")
    ap.add_argument("--fp-cap", type=float, default=0.0, help="hard wall seconds per fp_averaged call (0 = off)")
    ap.add_argument("--dump-every", type=float, default=180.0)
    ap.add_argument("module")
    ap.add_argument("args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    sys.path.insert(0, os.getcwd())
    faulthandler.dump_traceback_later(a.dump_every, repeat=True)

    import numpy as np
    from scipy.integrate import solve_ivp
    from scipy.special import log_softmax, softmax
    from sim.r3 import dyn

    cap = float(a.task_cap)

    def integrate_chunks(f, jac, z0, T, dist_fn, method="Radau", rtol=1e-10, atol=1e-13, budget_s=300.0,
                         n_chunks=100, bound=1e4, per_chunk=20):
        t0 = time.time()
        deadline = t0 + cap

        def fw(t, z):
            if time.time() > deadline:
                raise WallCap()
            return f(t, z)

        def jw(t, z):
            if time.time() > deadline:
                raise WallCap()
            return jac(t, z)

        z = np.array(z0, float)
        tw = 0.8 * T
        tail, env, tend = [], [], []
        finite, bounded, hit_budget, t = True, True, False, 0.0
        edges = np.linspace(0, T, n_chunks + 1)
        kw = {"jac": jw} if (jac is not None and method in ("Radau", "BDF", "LSODA")) else {}
        for lo, hi in zip(edges[:-1], edges[1:]):
            try:
                sol = solve_ivp(fw, (lo, hi), z, method=method, rtol=rtol, atol=atol, dense_output=True, **kw)
            except WallCap:
                hit_budget = True
                event("trajectory_wall_cap", method=method, T=f"{T:.6g}", t_reached=f"{t:.6g}", cap_s=f"{cap:g}",
                      chunks_done=len(env))
                if not env:
                    # Capped inside the first chunk. The original always finishes its first chunk before checking its
                    # budget, so its records are never empty, and dyn.label needs env[-1:]. Record the distance at the
                    # last state reached (the start) so the cell ends as a budget-hit one, not as a task error (r25070).
                    env.append(float(dist_fn(z)))
                    tend.append(float(t))
                break
            if not sol.success or not np.isfinite(sol.y).all():
                finite = False
                break
            z = sol.y[:, -1]
            t = hi
            ts = np.linspace(lo, hi, per_chunk)
            d = np.array([dist_fn(sol.sol(s)) for s in ts])
            env.append(float(d.max()))
            tend.append(float(hi))
            if hi > tw:
                tail.extend(d[ts >= tw].tolist())
            if np.abs(z).max() > bound:
                bounded = False
                break
            if time.time() - t0 > budget_s:
                hit_budget = True
                break
        return {"tail": tail, "env": env, "t_env": tend, "t_end": t, "finite": finite, "bounded": bounded,
                "budget": hit_budget, "wall": time.time() - t0, "z_end": z}

    dyn._n102_orig_integrate_chunks = dyn.integrate_chunks  # kept for the preflight's equality check
    dyn.integrate_chunks = integrate_chunks

    if a.fp_cap > 0:
        fcap = float(a.fp_cap)

        def fp_averaged(self, kind, tau, x0, T=60.0):
            deadline = time.time() + fcap

            def f(t, y):
                if time.time() > deadline:
                    raise WallCap()
                p = softmax(y)
                lb = log_softmax(self.logrho + self.M(kind, p) / tau)
                return np.exp(lb - np.log(np.maximum(p, 1e-300))) - 1.0
            try:
                sol = solve_ivp(f, (0, T), x0 - x0.mean(), method="LSODA", rtol=1e-8, atol=1e-10)
                y = sol.y[:, -1]
            except WallCap:
                event("fp_averaged_cap", model=type(self).__name__, kind=kind, tau=f"{tau:.6g}", cap_s=f"{fcap:g}")
                print(f"N102 fp_averaged capped after {fcap:g}s: class={type(self).__name__} kind={kind} tau={tau:.6g}",
                      flush=True)
                y = np.asarray(x0, float)
            return y - y.mean()

        dyn.Model.fp_averaged = fp_averaged

    print(f"N102 guard: task_cap={cap:g}s fp_cap={a.fp_cap:g}s module={a.module} args={a.args}", flush=True)
    sys.argv = [a.module] + list(a.args)
    runpy.run_module(a.module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
