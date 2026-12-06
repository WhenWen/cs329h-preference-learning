#!/usr/bin/env bash
# n102: the n16i vLLM cell (sim/n16i/run.sh at 514b9ffd, vllm branch, bf16 backends) run from the code snapshot
# sim/n102/snap/514b9ffd through sim/n102/n16i_cell.py (per-item make_record wall cap, N102_ITEM_CAP seconds).
# usage: bash sim/n102/run_n16i.sh OUTER_TIMEOUT_S [sim.n16i.cell args, as in r13455]
set -euo pipefail
outer=$1; shift
root=$(pwd)
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install --user uv 2>/dev/null || python3 -m pip install --user --break-system-packages uv 2>/dev/null \
    || (command -v curl >/dev/null && curl -LsSf https://astral.sh/uv/install.sh | sh) || true
fi
command -v uv >/dev/null 2>&1 || { echo 'n102/run_n16i.sh: could not install uv' >&2; exit 2; }
if ! nvidia-smi; then echo 'n102/run_n16i.sh: no NVIDIA GPU visible' >&2; exit 2; fi
case " $* " in *" --dtype bfloat16 "*) ;; *) echo 'n102/run_n16i.sh: only the bf16 vLLM cell is supported' >&2; exit 2;; esac
best=""; best_kb=0
for d in "${TMPDIR:-}" /tmp "$HOME" /scratch /local /data /mnt /mnt/local /opt/dlami/nvme /workspace /var/tmp; do
  [ -n "$d" ] && [ -d "$d" ] && [ -w "$d" ] || continue
  case "$d" in "${LOOP_RUN_DIR:-/nonexistent}"*) continue;; esac
  kb=$(df -Pk "$d" | awk 'NR==2{print $4}')
  if [ "${kb:-0}" -gt "$best_kb" ]; then best_kb=$kb; best=$d; fi
done
echo "n102-n16i: HF cache on $best ($((best_kb/1024/1024)) GiB free)"
export HF_HOME="$best/n16g-hf-cache" VLLM_CACHE_ROOT="$best/n16g-vllm-cache"
mkdir -p "$HF_HOME" "$VLLM_CACHE_ROOT"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_USE_FLASHINFER_SAMPLER=0 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN || true
cd "$root/sim/n102/snap/514b9ffd"
for b in FLASH_ATTN FLASH_ATTN FLASH_ATTN; do   # as n16i run.sh; repeats retry port collisions (EADDRINUSE)
  export VLLM_ATTENTION_BACKEND=$b
  export VLLM_PORT=$((20000 + RANDOM % 40000))
  echo "n102-n16i-vllm: attention backend $b, VLLM_PORT=$VLLM_PORT"
  status=0
  timeout -s TERM "$outer" uv run --no-project --python 3.12 \
    --with vllm==0.25.1 --with transformers==5.24.1 --with sympy==1.14.0 --with scipy \
    --with gcsfs --with s3fs \
    python "$root/sim/n102/n16i_cell.py" --engine vllm "$@" || status=$?
  [ "$status" -eq 0 ] && exit 0
  [ "$status" -eq 124 ] && { echo "n102-n16i: outer timeout ${outer}s" >&2; exit 124; }
  echo "n102-n16i-vllm: backend $b failed with status $status" >&2
  sleep $((5 + RANDOM % 10))
done
exit 1
