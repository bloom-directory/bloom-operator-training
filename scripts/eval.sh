#!/usr/bin/env bash
# Evaluate a trained adapter on the same held-out set as scripts/baseline.sh.
#   scripts/eval.sh runs/l01/adapter [out.json]
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
ADAPTER=${1:?usage: scripts/eval.sh <adapter-dir> [out.json]}
OUT=${2:-runs/eval.json}
python3 trainer/evaluate.py --adapter "$ADAPTER" --levels "${LEVELS:-0,1}" \
    --n "${N:-200}" --split "${SPLIT:-test}" --seed "${EVAL_SEED:-1234}" --out "$OUT"
