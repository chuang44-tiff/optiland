#!/bin/bash
# GPU gate for the runtime-LoRA swap: merged, then lora, each in its own container.
# usage: swap_gate.sh <image tag> <out dir> [adapter dir]
# No `set -e`: lora runs even if merged fails; both exit codes are printed.
IMG="$1"; OUT="$2"
ADAPTER="${3:-/home/linuxmachine/optivibe-training/runs/grpo-smoke-20261211T034129-fla/adapter}"
if [ -z "$IMG" ] || [ -z "$OUT" ]; then echo "usage: $0 <image> <out dir> [adapter dir]" >&2; exit 2; fi
HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="$(cd "$HERE/../src" && pwd)"
mkdir -p "$OUT" || exit 2
OUT="$(cd "$OUT" && pwd)"; ADAPTER="$(cd "$ADAPTER" && pwd)" || exit 2   # absolute paths: a relative -v is a named volume
declare -A RC
for MODE in merged lora; do
  echo "=== swap gate: $MODE ==="
  # timeout runs INSIDE the container: killing the docker CLI would leave the container holding the GPU
  docker run --rm --gpus all --ipc=host --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -e PYTHONPATH=/trainer-src:/src \
    -v /media/linuxmachine/SSDVolume1/models:/models:ro -v "$ADAPTER":/adapter:ro \
    -v "$HERE":/scripts:ro -v "$SRC":/trainer-src:ro -v "$OUT":/out \
    "$IMG" timeout -k 60 900 python3 /scripts/swap_gate.py --mode "$MODE" --model /models/Qwen3.5-9B \
      --adapter /adapter --out /out --n 4 --new 512 --ctx 2000 2>&1 | tee "$OUT/gate-$MODE.log"
  RC[$MODE]=${PIPESTATUS[0]}
done
echo "exit codes: merged=${RC[merged]} lora=${RC[lora]}"
grep -h VERDICT "$OUT"/gate-merged.log "$OUT"/gate-lora.log
[ "${RC[merged]}" = 0 ] && [ "${RC[lora]}" = 0 ]
