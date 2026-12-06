#!/usr/bin/env bash
# n16e: run the unchanged sim/n16 judge on an H100 host (bf16, Accelerate layer split).
# Puts the Hugging Face cache on the largest local disk (72B bf16 is ~145 GB) and logs the host.
set -euo pipefail
if ! nvidia-smi -L; then echo 'n16e/gpu.sh: no NVIDIA GPU visible' >&2; exit 2; fi
best=""; best_kb=0
for d in "${TMPDIR:-}" /tmp "$HOME" /scratch /local /data /mnt /mnt/local /opt/dlami/nvme /workspace /var/tmp; do
  [ -n "$d" ] && [ -d "$d" ] && [ -w "$d" ] || continue
  case "$d" in "${LOOP_RUN_DIR:-/nonexistent}"*) continue;; esac
  kb=$(df -Pk "$d" | awk 'NR==2{print $4}')
  if [ "${kb:-0}" -gt "$best_kb" ]; then best_kb=$kb; best=$d; fi
done
echo "n16e: HF cache on $best ($((best_kb/1024/1024)) GiB free)"
df -h "$best" || true
if [ "$best_kb" -lt $((160*1024*1024)) ]; then echo "n16e: warning, under 160 GiB free for the model cache" >&2; fi
export HF_HOME="$best/n16e-hf-cache"
mkdir -p "$HF_HOME"
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install --user uv 2>/dev/null || python3 -m pip install --user --break-system-packages uv 2>/dev/null \
    || (command -v curl >/dev/null && curl -LsSf https://astral.sh/uv/install.sh | sh) || true
fi
command -v uv >/dev/null 2>&1 || { echo 'n16e/gpu.sh: could not install uv' >&2; exit 2; }
export N16_MODULE=sim.n16e.entry
export N16_THREADS=${N16_THREADS:-8}
exec bash sim/n16/run.sh gpu "$@"
