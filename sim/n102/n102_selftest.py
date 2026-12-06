"""n102 preflight (run through guard.py with the 9b5927cb snapshot as working directory):
1. the guarded integrate_chunks returns bit-identical records to the original on a stiff Radau problem with a Jacobian;
2. the wall cap stops a slow chunk and reports budget=True;
3. the lambda = 1 fixed-point analysis (R3.analysis) on r7850's matrix as printed in its log (4 decimals; the exact
   0/1 entries are exact), timed, with any fp_averaged caps logged by the guard.
Writes $LOOP_RUN_DIR/result.json with the timings; exit 0 only if checks 1-2 pass and 3 finishes.
"""
import json
import os
import sys
import time

import numpy as np
from scipy.special import softmax

from sim.r3 import dyn
from sim.r3 import run_r3 as R3

out = {}
A = np.array([[-1000.0, 999.0], [0.0, -1.0]])


def f(t, z):
    return A @ z + np.array([np.sin(t), 0.0])


def jac(t, z):
    return A


def dist(z):
    return float(np.linalg.norm(z))


z0 = np.array([1.0, 2.0])
a = dyn._n102_orig_integrate_chunks(f, jac, z0, 50.0, dist, method="Radau", budget_s=60)
b = dyn.integrate_chunks(f, jac, z0, 50.0, dist, method="Radau", budget_s=60)
same = all(np.array_equal(np.asarray(a[k]), np.asarray(b[k])) for k in a if k != "wall")
out["equal_records"] = bool(same)
a2 = dyn._n102_orig_integrate_chunks(f, None, z0, 50.0, dist, method="LSODA", budget_s=60)
b2 = dyn.integrate_chunks(f, None, z0, 50.0, dist, method="LSODA", budget_s=60)
out["equal_records_lsoda"] = bool(all(np.array_equal(np.asarray(a2[k]), np.asarray(b2[k])) for k in a2 if k != "wall"))


def slow(t, z):
    time.sleep(0.01)
    return -z


t0 = time.time()
c = dyn.integrate_chunks(slow, None, z0, 1e6, dist, method="RK45", budget_s=1e9, n_chunks=1)
out["cap_budget_flag"] = bool(c["budget"])
out["cap_wall_s"] = time.time() - t0
print("checks 1-2:", json.dumps(out), flush=True)

P = np.array([[0.5, 1.0, 0.4576, 0.8907], [0.0, 0.5, 0.4526, 0.2191], [0.5424, 0.5474, 0.5, 0.4381],
              [0.1093, 0.7809, 0.5619, 0.5]])
P, nclip = R3.finish_P(P)
m = dyn.Model(P)
sol = R3.Solver(m)
t0 = time.time()
rows, summ, extra = R3.analysis(m, [f"y{i}" for i in range(4)], P, sol)
out["analysis_s"] = time.time() - t0
out["dpo_fail"] = int(sum(not r["dpo_ok"] for r in rows))
out["ipo_fail"] = int(sum(not r["ipo_ok"] for r in rows))
out["tau_critical_refined"] = summ["tau_critical_refined"]
out["min_p_dpo_tau0"] = rows[0]["min_p_dpo"]
print("check 3:", json.dumps(out, default=float), flush=True)
ok = out["equal_records"] and out["equal_records_lsoda"] and out["cap_budget_flag"] and out["cap_wall_s"] < 2000
d = os.environ.get("LOOP_RUN_DIR", ".")
with open(os.path.join(d, "result.json"), "w") as h:
    json.dump(dict(metrics=out, state={}, cost=out["analysis_s"] / 3600, tracking_url=""), h, default=float)
sys.exit(0 if ok else 1)
