#!/usr/bin/env bash
# n16g: Qwen3.5 judge ladder through sim.n16g.entry, transformers 5.24.1 (native qwen3_5 / qwen3_5_moe).
# Usage: bash sim/n16g/run.sh {gpu|cpu} --judge ... --dataset mt --start S --count C --dtype {bfloat16|float32} [--n16g-diagnostics]
set -euo pipefail
mode=$1; shift
if [ "$mode" = gpu ]; then
  if ! nvidia-smi; then echo 'n16g/run.sh: no NVIDIA GPU visible' >&2; exit 2; fi
  torch_args=(--with torch==2.9.1)
else
  torch_args=(--with torch==2.9.1+cpu --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match)
fi
best=""; best_kb=0
for d in "${TMPDIR:-}" /tmp "$HOME" /scratch /local /data /mnt /mnt/local /opt/dlami/nvme /workspace /var/tmp; do
  [ -n "$d" ] && [ -d "$d" ] && [ -w "$d" ] || continue
  case "$d" in "${LOOP_RUN_DIR:-/nonexistent}"*) continue;; esac
  kb=$(df -Pk "$d" | awk 'NR==2{print $4}')
  if [ "${kb:-0}" -gt "$best_kb" ]; then best_kb=$kb; best=$d; fi
done
echo "n16g: HF cache on $best ($((best_kb/1024/1024)) GiB free)"
export HF_HOME="$best/n16g-hf-cache"
mkdir -p "$HF_HOME"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN || true
export OMP_NUM_THREADS=${N16_THREADS:-8} MKL_NUM_THREADS=${N16_THREADS:-8}
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install --user uv 2>/dev/null || python3 -m pip install --user --break-system-packages uv 2>/dev/null \
    || (command -v curl >/dev/null && curl -LsSf https://astral.sh/uv/install.sh | sh) || true
fi
command -v uv >/dev/null 2>&1 || { echo 'n16g/run.sh: could not install uv' >&2; exit 2; }
exec uv run --no-project --python 3.12 "${torch_args[@]}" \
  --with transformers==5.24.1 --with accelerate==1.16.0 \
  --with sympy==1.14.0 --with numpy==2.2.6 --with scipy==1.15.3 --with pyarrow==20.0.0 \
  --with gcsfs --with s3fs --with jinja2 \
  python -m sim.n16g.entry "$@"
