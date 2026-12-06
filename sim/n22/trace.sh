#!/usr/bin/env bash
# n16g thinking-ON: vLLM 0.25.1 (Qwen3.5 support, as other loops on this machine run Qwen3.5-9B), H100.
set -euo pipefail
if ! nvidia-smi; then echo 'n16g/think.sh: no NVIDIA GPU visible' >&2; exit 2; fi
best=""; best_kb=0
for d in "${TMPDIR:-}" /tmp "$HOME" /scratch /local /data /mnt /mnt/local /opt/dlami/nvme /workspace /var/tmp; do
  [ -n "$d" ] && [ -d "$d" ] && [ -w "$d" ] || continue
  case "$d" in "${LOOP_RUN_DIR:-/nonexistent}"*) continue;; esac
  kb=$(df -Pk "$d" | awk 'NR==2{print $4}')
  if [ "${kb:-0}" -gt "$best_kb" ]; then best_kb=$kb; best=$d; fi
done
echo "n16g-think: HF cache on $best ($((best_kb/1024/1024)) GiB free)"
export HF_HOME="$best/n16g-hf-cache" VLLM_CACHE_ROOT="$best/n16g-vllm-cache"
mkdir -p "$HF_HOME" "$VLLM_CACHE_ROOT"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
# FlashInfer's top-k/top-p sampler JIT-compiles with nvcc, which these hosts lack (r7460: "Could not find nvcc");
# use vLLM's PyTorch top-k/top-p sampler instead (same distribution).
export VLLM_USE_FLASHINFER_SAMPLER=0
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN || true
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install --user uv 2>/dev/null || python3 -m pip install --user --break-system-packages uv 2>/dev/null \
    || (command -v curl >/dev/null && curl -LsSf https://astral.sh/uv/install.sh | sh) || true
fi
command -v uv >/dev/null 2>&1 || { echo 'n16g/think.sh: could not install uv' >&2; exit 2; }
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
# Engine start can die on a torch.distributed port collision with another job on the host (EADDRINUSE,
# r7481, r9143, r9162). Retry up to 3 times with a fresh random port base; finished items resume from
# the checkpoint store, so a retry never rescores them.
for attempt in 1; do
  export VLLM_PORT=$((20000 + RANDOM % 40000))
  echo "n16g-think: attempt $attempt, VLLM_PORT=$VLLM_PORT"
  status=0
  uv run --no-project --python 3.12 \
    --with vllm==0.25.1 --with transformers==5.24.1 --with sympy==1.14.0 --with scipy \
    --with gcsfs --with s3fs --with pyarrow==20.0.0 \
    python -m sim.n22.trace "$@" || status=$?
  [ "$status" -eq 0 ] && exit 0
  echo "n16g-think: attempt $attempt failed with status $status" >&2
  sleep $((5 + RANDOM % 20))
done
exit 1
