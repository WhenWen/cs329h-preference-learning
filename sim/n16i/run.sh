#!/usr/bin/env bash
# n16i: engine x dtype cells for the R5 Qwen3.5 thinking-off judges.
# Usage: bash sim/n16i/run.sh {hf|vllm|read} [args for sim.n16i.cell or sim.n16i.read]
#   hf   : transformers 5.24.1 + torch 2.9.1 (the n16g/run.sh gpu stack)
#   vllm : vLLM 0.25.1 (the n16g/think.sh stack); fp32 tries attention backends that accept float32
#   read : numpy/scipy/matplotlib + s3fs (CPU)
set -euo pipefail
kind=$1; shift
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install --user uv 2>/dev/null || python3 -m pip install --user --break-system-packages uv 2>/dev/null \
    || (command -v curl >/dev/null && curl -LsSf https://astral.sh/uv/install.sh | sh) || true
fi
command -v uv >/dev/null 2>&1 || { echo 'n16i/run.sh: could not install uv' >&2; exit 2; }
if [ "$kind" = read ] || [ "$kind" = refcheck ]; then
  exec uv run --no-project --python 3.12 --with numpy==2.2.6 --with scipy==1.15.3 --with sympy==1.14.0 \
    --with matplotlib --with s3fs --with gcsfs python -m sim.n16i.$kind "$@"
fi
if ! nvidia-smi; then echo 'n16i/run.sh: no NVIDIA GPU visible' >&2; exit 2; fi
best=""; best_kb=0
for d in "${TMPDIR:-}" /tmp "$HOME" /scratch /local /data /mnt /mnt/local /opt/dlami/nvme /workspace /var/tmp; do
  [ -n "$d" ] && [ -d "$d" ] && [ -w "$d" ] || continue
  case "$d" in "${LOOP_RUN_DIR:-/nonexistent}"*) continue;; esac
  kb=$(df -Pk "$d" | awk 'NR==2{print $4}')
  if [ "${kb:-0}" -gt "$best_kb" ]; then best_kb=$kb; best=$d; fi
done
echo "n16i: HF cache on $best ($((best_kb/1024/1024)) GiB free)"
export HF_HOME="$best/n16g-hf-cache" VLLM_CACHE_ROOT="$best/n16g-vllm-cache"
mkdir -p "$HF_HOME" "$VLLM_CACHE_ROOT"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_USE_FLASHINFER_SAMPLER=0 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN || true
if [ "$kind" = hf ]; then
  exec uv run --no-project --python 3.12 --with torch==2.9.1 \
    --with transformers==5.24.1 --with accelerate==1.16.0 \
    --with sympy==1.14.0 --with numpy==2.2.6 --with scipy==1.15.3 --with pyarrow==20.0.0 \
    --with gcsfs --with s3fs --with jinja2 \
    python -m sim.n22.precision --engine hf "$@"
fi
[ "$kind" = vllm ] || { echo "n16i/run.sh: unknown kind $kind" >&2; exit 2; }
case " $* " in
  *" --dtype float32 "*) backends="FLEX_ATTENTION TRITON_ATTN AUTO";;
  *) backends="FLASH_ATTN FLASH_ATTN FLASH_ATTN";;   # as n16g think.sh; repeats retry port collisions (EADDRINUSE)
esac
for b in $backends; do
  if [ "$b" = AUTO ]; then unset VLLM_ATTENTION_BACKEND; else export VLLM_ATTENTION_BACKEND=$b; fi
  export VLLM_PORT=$((20000 + RANDOM % 40000))
  echo "n16i-vllm: attention backend $b, VLLM_PORT=$VLLM_PORT"
  status=0
  uv run --no-project --python 3.12 \
    --with vllm==0.25.1 --with transformers==5.24.1 --with sympy==1.14.0 --with scipy \
    --with gcsfs --with s3fs \
    python -m sim.n16i.cell --engine vllm "$@" || status=$?
  [ "$status" -eq 0 ] && exit 0
  echo "n16i-vllm: backend $b failed with status $status" >&2
  sleep $((5 + RANDOM % 10))
done
exit 1
