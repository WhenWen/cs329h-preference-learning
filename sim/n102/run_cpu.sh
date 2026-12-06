#!/usr/bin/env bash
# n102: rerun one R3/R6 straggler at its own code snapshot under sim/n102/guard.py, then copy its outputs to the
# n102 s3 exchange so the final read (on cpu-short-east) can pool them with the H100 n16i rerun.
# usage: bash sim/n102/run_cpu.sh SNAPSHOT TAG OUTER_TIMEOUT_S GUARD_ARGS... MODULE ARGS...
#   SNAPSHOT  commit snapshot under sim/n102/snap (d520476f | c28bc9aa | 9b5927cb)
#   TAG       exchange sub-folder (straggler run id it replaces, e.g. r7569)
set -uo pipefail
snap=$1; tag=$2; outer=$3; shift 3
root=$(pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_DISABLE_TELEMETRY=1
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install --user -q uv 2>/dev/null || python3 -m pip install --user --break-system-packages -q uv 2>/dev/null \
    || (command -v curl >/dev/null && curl -LsSf https://astral.sh/uv/install.sh | sh) || true
fi
command -v uv >/dev/null 2>&1 || { echo 'n102/run_cpu.sh: could not install uv' >&2; exit 2; }
echo "n102: snapshot $snap, tag $tag, outer timeout ${outer}s, host $(hostname), cpus $(nproc)"
echo "n102: cpu check: nproc=$(nproc) nproc_all=$(nproc --all) cpu.max=$(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo none) affinity=$(python3 -c 'import os;print(len(os.sched_getaffinity(0)))' 2>/dev/null)"
# Same locked environment as the originals (uv.lock blob f1030a3 at HEAD and at all three straggler commits).
(cd "$root" && uv sync --frozen -q) || { echo 'n102: uv sync failed' >&2; exit 2; }
cd "$root/sim/n102/snap/$snap"
status=0
timeout -s TERM "$outer" uv run --frozen --project "$root" python "$root/sim/n102/guard.py" "$@" || status=$?
echo "n102: guarded command exited with status $status"
cd "$root"
uv run --no-project --python 3.12 --with s3fs --with fsspec python sim/n102/push.py --tag "$tag" --status "$status" \
  || echo "N102 EXCHANGE PUSH FAILED (tag $tag)" >&2
exit "$status"
