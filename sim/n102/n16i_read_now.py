"""n102: n16i's second read, now, on the completed 0.8B vLLM bf16 panel (r25072; split check r25073/r25074).

The plan (j0886) orders it to run at once rather than wait for block 11's reruns, which the full n102 read (read.py)
waits on. Same widened read as read.py's n16i part (sim/n102/n16i_read.run over the n16i exchange first, then the n102
rerun), plus the 80+80 vs 160 batch-composition check. Exit 0 only when the 0.8B vLLM bf16 cell has all 160 items and
the p16i1 gap is computable. Run with sim/n102/snap/514b9ffd as the working directory.
"""
import json
import math
import os
import sys
import time

sys.path.insert(0, os.getcwd())
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import fsspec  # noqa: E402
import n16i_read  # noqa: E402

BASE = "s3://marin-us-east-04a/kaiyuew/research-loop"
EX = f"{BASE}/n102-exchange"
T0 = time.time()
out = os.environ.get("LOOP_RUN_DIR", "n16i_read_now_out")
nm, nst, copies = n16i_read.run([f"{BASE}/n16i-exchange", f"{EX}/n16i"], os.path.join(out, "n16i"))
metrics = {k: v for k, v in nm.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
           and (not isinstance(v, float) or math.isfinite(v))}
try:
    from sim.n16i import compare as C
    sfs, root = fsspec.core.url_to_fs(f"{EX}/n16i-split")
    split = {}
    for d in sfs.ls(root, detail=False):
        try:
            sfs.cat_file(f"{d}/result.json")
        except FileNotFoundError:
            continue
        for line in sfs.cat_file(f"{d}/pairs.jsonl").decode().splitlines():
            r = json.loads(line)
            split[r["id"]] = {"ij": r["ij"], "d_first": r["d_first"], "d_reverse": r["d_reverse"]}
    full = copies.get(("Qwen/Qwen3.5-0.8B", "vllm-bf16"), {})
    if split and full:
        c = C.compare(split, full)
        for k in ("items", "max_abs_dlogit", "max_abs_dP_avg", "flips_no_condorcet", "matches_within_1e-3"):
            if k in c:
                metrics[f"split_vs_full__{k}"] = c[k]
        metrics["split__share_no_condorcet"] = C.prevalence(split)["share_no_condorcet"]
except Exception as e:  # noqa: BLE001
    print("n16i split comparison failed:", repr(e), flush=True)
items = nm.get("vllm_bf16_items_0p8b", 0)
gap = nm.get("bf16_vs_fp32_prevalence_gap_0p8b")
complete = items == 160 and gap is not None
metrics["n16i_complete"] = int(complete)
state = {"exploitability_E0": None, "regularized_gap_Etau": None, "max_real_eigenvalue": None,
         "oscillation_amplitude": None, "cyclic_share_kappa": nm.get("0p8b__vllm_bf16__cyclic_share_kappa"),
         "scoring_unit": nst.get("scoring_unit"), "runs": nst.get("runs")}
with open(os.path.join(out, "result.json"), "w") as h:
    json.dump(dict(metrics=metrics, state=state, cost=(time.time() - T0) / 3600, tracking_url=""), h, indent=1, default=str)
print(json.dumps(dict(items_0p8b_vllm_bf16=items, gap=gap, complete=complete), default=str), flush=True)
sys.exit(0 if complete else 4)
