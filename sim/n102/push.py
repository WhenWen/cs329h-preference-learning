"""Copy an n102 rerun's tables from $LOOP_RUN_DIR to the n102 exchange (s3, readable from cpu-short-east and h100).

Layout: <EXCHANGE>/<tag>/<LOOP_RUN_ID>/{*.csv, dynamics_*.json, result.json, n102_status.json}; n102_status.json goes
last, so a reader takes a run only once that file exists.
"""
import argparse
import glob
import json
import os
import time

EXCHANGE = "s3://marin-us-east-04a/kaiyuew/research-loop/n102-exchange"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--status", type=int, required=True)
    ap.add_argument("--exchange", default=EXCHANGE)
    a = ap.parse_args()
    import fsspec
    run_dir = os.environ["LOOP_RUN_DIR"]
    run = os.environ.get("LOOP_RUN_ID", "local")
    root = f"{a.exchange.rstrip('/')}/{a.tag}/{run}"
    names = sorted(set(glob.glob(os.path.join(run_dir, "*.csv")) + glob.glob(os.path.join(run_dir, "dynamics_*.json"))
                       + glob.glob(os.path.join(run_dir, "result.json"))))
    names = [p for p in names if not os.path.basename(p).startswith("prompts_")]  # per-prompt R6 table: large, not needed
    for p in names:
        with open(p, "rb") as h, fsspec.open(f"{root}/{os.path.basename(p)}", "wb") as o:
            o.write(h.read())
    st = dict(tag=a.tag, run=run, node=os.environ.get("LOOP_NODE"), exit_status=a.status, files=[os.path.basename(p) for p in names],
              has_result=os.path.exists(os.path.join(run_dir, "result.json")), written_at=time.time())
    with fsspec.open(f"{root}/n102_status.json", "w") as o:
        o.write(json.dumps(st))
    print("n102 exchange written:", root, json.dumps(st), flush=True)


if __name__ == "__main__":
    main()
