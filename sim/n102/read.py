"""n102 final read: are block 11 (n11), R6 (n17) and n16i complete once their stragglers' reruns are counted?

Inputs (s3, readable from cpu-short-east):
  n102-exchange/<tag>/<run>/        guarded CPU reruns, tag = the straggler they replace (r0576, r7569, r7608, r7850)
  n102-exchange/n16i/<run>/         0.8B vLLM bf16 160-item rerun of r13455 (sim.n16i.cell layout)
  n102-exchange/n16i-split/<run>/   the same cell as two 80-item arms (batch-composition check, not used for n16i)
  n16i-exchange/<run>/              every n16i cell (read first, so an original copy wins over a rerun)

A block counts as complete when every straggler it named has a rerun that exited 0 with its result.json, and for
block 11 the F1 control (r0576) reproduces tau_critical_refined = 0.23094 +- 0.002; n16i is complete when the widened
n16i read has all 160 items of the 0.8B vLLM bf16 cell and computes the p16i1 gap. blocks_completed is the count (0-3).
Cell counts are reported per rerun so later readers can add them to the pooled tables; budget-hit and capped cells are
failures under the strict rule and are counted separately.
Run with the 514b9ffd snapshot as working directory (sim.n16i imports and sim/n16 paths are relative).
"""
import csv
import io
import json
import math
import os
import sys
import time

sys.path.insert(0, os.getcwd())
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))

BASE = "s3://marin-us-east-04a/kaiyuew/research-loop"
EX = f"{BASE}/n102-exchange"
N16I_EX = f"{BASE}/n16i-exchange"
BLOCKS = {"block11_n11": ["r0576", "r7569", "r7608"], "R6_n17": ["r7850"]}
CONTROL = dict(tag="r0576", metric="tau_critical_refined", value=0.23094, tol=0.002)
T0 = time.time()


def truthy(v):
    return str(v).strip().lower() in ("true", "1", "1.0")


def latest_runs(fs, tag):
    """All finished reruns under a tag (those with n102_status.json), newest first."""
    try:
        dirs = fs.ls(f"{EX}/{tag}", detail=False)
    except FileNotFoundError:
        return []
    out = []
    for d in dirs:
        try:
            st = json.loads(fs.cat_file(f"{d}/n102_status.json"))
        except FileNotFoundError:
            continue
        st["dir"] = d
        out.append(st)
    out.sort(key=lambda s: -s.get("written_at", 0))
    return out


def cell_counts(fs, d, files):
    rows = []
    for name in files:
        if name.startswith("cells") and name.endswith(".csv"):
            rows += list(csv.DictReader(io.StringIO(fs.cat_file(f"{d}/{name}").decode())))
    small = [r for r in rows if r.get("start") == "small"]
    c = dict(cells=len(rows), cells_small=len(small),
             budget_hit_small=sum(truthy(r.get("budget_hit")) for r in small),
             errors=sum(r.get("label") == "error" for r in rows))
    if small and "strict_agree" in small[0]:  # strict-label code (run_r3v2)
        c.update(strict_agree_small=sum(truthy(r["strict_agree"]) for r in small),
                 resolved_small=sum(truthy(r["resolved"]) for r in small),
                 resolved_agree_small=sum(truthy(r["resolved"]) and truthy(r["agree"]) for r in small))
    else:  # first-generation code (run_r3 / r6_criteria): agree, slow
        ok = [r for r in small if r.get("label") != "error"]
        c.update(agree_nonslow_small=sum(truthy(r["agree"]) and not truthy(r["slow"]) for r in ok),
                 nonslow_small=sum(not truthy(r["slow"]) for r in ok), slow_small=sum(truthy(r["slow"]) for r in ok))
    return c


def main():
    import fsspec
    fs, _ = fsspec.core.url_to_fs(EX)
    out = os.environ["LOOP_RUN_DIR"]
    metrics, state, detail = {}, {}, {}
    found = 0
    complete = {}
    for block, tags in BLOCKS.items():
        ok_all = True
        for tag in tags:
            runs = latest_runs(fs, tag)
            ok_runs = [s for s in runs if s.get("exit_status") == 0 and s.get("has_result")]
            s = ok_runs[0] if ok_runs else (runs[0] if runs else None)
            if s is None:
                detail[tag] = dict(status="missing")
                ok_all = False
                continue
            found += 1
            res = json.loads(fs.cat_file(f"{s['dir']}/result.json")) if s.get("has_result") else {}
            m = res.get("metrics", {})
            ev = []
            if "n102_guard_events.csv" in s.get("files", []):
                ev = fs.cat_file(f"{s['dir']}/n102_guard_events.csv").decode().splitlines()
            d = dict(run=s["run"], exit_status=s.get("exit_status"), has_result=s.get("has_result"),
                     reruns_seen=len(runs), label_agreement=m.get("label_agreement"),
                     trajectory_wall_caps=sum(e.startswith("trajectory_wall_cap") for e in ev),
                     fp_averaged_caps=sum(e.startswith("fp_averaged_cap") for e in ev),
                     **cell_counts(fs, s["dir"], s.get("files", [])))
            for k in ("label_agreement_resolved", "label_agreement_lower", "label_agreement_upper", "definite_unstable_cells",
                      "tau_critical", "tau_critical_refined", "task_errors", "budget_hit", "dpo_ok", "kappa", "n_models",
                      "share_no_condorcet", "t4b_violations", "jac_fd_rel_err"):
                if k in m:
                    d[k] = m[k]
            good = s.get("exit_status") == 0 and bool(s.get("has_result")) and d.get("label_agreement") is not None \
                and isinstance(d["label_agreement"], (int, float)) and math.isfinite(d["label_agreement"])
            if tag == CONTROL["tag"]:
                v = m.get(CONTROL["metric"])
                d["control_ok"] = v is not None and abs(v - CONTROL["value"]) <= CONTROL["tol"]
                metrics["control_tau_critical_refined"] = v
                good = good and d["control_ok"]
            d["complete"] = bool(good)
            ok_all = ok_all and good
            detail[tag] = d
            st = res.get("state", {})
            state[tag] = {k: st.get(k) for k in ("exploitability_E0", "regularized_gap_Etau", "max_real_eigenvalue",
                                                 "oscillation_amplitude", "cyclic_share_kappa")}
            for k, v in d.items():
                if isinstance(v, (int, float, bool)):
                    metrics[f"{tag}__{k}"] = float(v)
        complete[block] = ok_all
    # n16i: the widened n16i read over the n16i exchange (first) and the n102 rerun.
    n16i_ok = False
    try:
        import n16i_read
        nm, nst, copies = n16i_read.run([N16I_EX, f"{EX}/n16i"], os.path.join(out, "n16i"))
        items = nm.get("vllm_bf16_items_0p8b", 0)
        found += int(items > 0)
        n16i_ok = items == 160 and nm.get("bf16_vs_fp32_prevalence_gap_0p8b") is not None
        for k in ("vllm_bf16_items_0p8b", "bf16_vs_fp32_prevalence_gap_0p8b", "0p8b__think_minus_off_vllm_bf16",
                  "0p8b__think_minus_off_vllm_bf16_items", "0p8b__vllm_bf16__full_share_no_condorcet",
                  "0p8b__vllm_bf16__full_share_no_weak_condorcet", "0p8b__engine_at_bf16__max_abs_dP_avg",
                  "duplicate_items", "duplicate_max_abs_dlogit", "cells_read"):
            if k in nm:
                metrics[f"n16i__{k}"] = nm[k]
        # batch-composition check: the 80 + 80 split copy against the 160-item copy (both n102 reruns, same code)
        try:
            from sim.n16i import compare as C
            sfs, _ = fsspec.core.url_to_fs(f"{EX}/n16i-split")
            split = {}
            for d in sfs.ls(f"{EX}/n16i-split", detail=False):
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
                        metrics[f"n16i_split_vs_full__{k}"] = c[k]
                metrics["n16i_split__share_no_condorcet"] = C.prevalence(split)["share_no_condorcet"]
        except Exception as e:  # noqa: BLE001
            print("n16i split comparison failed:", repr(e), flush=True)
    except Exception as e:  # noqa: BLE001
        print("n16i widened read failed:", repr(e), flush=True)
        detail["n16i"] = dict(error=repr(e))
    complete["n16i"] = bool(n16i_ok)
    metrics["blocks_completed"] = int(sum(complete.values()))
    for b, v in complete.items():
        metrics[f"complete__{b}"] = int(v)
    if found == 0:
        print("n102 read: no rerun results found in the exchange", flush=True)
        sys.exit(3)
    main_state = state.get("r7569") or next(iter(state.values()), {})
    res = dict(metrics=metrics, state=dict(main_state, per_rerun=state, detail=detail, completeness=complete),
               cost=(time.time() - T0) / 3600, tracking_url="")
    with open(os.path.join(out, "result.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)
    with open(os.path.join(out, "n102_detail.json"), "w") as f:
        json.dump(detail, f, indent=1, default=str)
    print(json.dumps(dict(completeness=complete, detail=detail), indent=1, default=str), flush=True)


if __name__ == "__main__":
    main()
