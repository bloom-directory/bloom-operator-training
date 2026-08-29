#!/usr/bin/env bash
# Phase 3 gate (docs/06-training.md): 5 optimizer steps on 20 tasks without
# OOM, with peak VRAM under 5000 MiB.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export GYM_URL=${GYM_URL:-http://127.0.0.1:8420}

OUT=${OUT:-runs/smoke-train}
rm -rf "$OUT"

curl -sf "$GYM_URL/healthz" >/dev/null || {
  echo "no gym at $GYM_URL — start it with: ./target/release/bloom-gym serve --workers 8"
  exit 1
}

# Sample peak VRAM independently of the trainer, so the number is not the
# trainer's own claim about itself.
PEAK_FILE=$(mktemp)
( while true; do
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$PEAK_FILE"
    sleep 0.5
  done ) &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null || true; rm -f "$PEAK_FILE"' EXIT

python3 trainer/train.py --levels "${LEVELS:-0,1}" --prompts 20 --steps 5 \
    --out "$OUT" --num-generations "${G:-8}" \
    --generation-batch-size "${GEN_BS:-16}" --micro-batch "${MICRO:-2}" \
    --grad-accum "${ACC:-8}"

kill $SAMPLER 2>/dev/null || true
PEAK=$(sort -n "$PEAK_FILE" | tail -1)
echo "peak GPU memory during the run: ${PEAK} MiB (budget 5000)"
[ "$PEAK" -lt 5000 ] || { echo "FAIL: peak VRAM ${PEAK} MiB exceeds the 5000 MiB budget"; exit 1; }
[ -d "$OUT/adapter" ] || { echo "FAIL: no adapter written to $OUT/adapter"; exit 1; }
echo "smoke-train: PASS"
