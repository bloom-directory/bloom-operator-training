#!/usr/bin/env bash
# Record the untrained baseline. Phase 4's gate is +0.15 absolute over this
# number, so without it the gate is unmeasurable.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
OUT=${OUT:-runs/baseline.json}
python3 trainer/evaluate.py --levels "${LEVELS:-0,1}" --n "${N:-200}" \
    --split "${SPLIT:-test}" --seed "${EVAL_SEED:-1234}" --out "$OUT"
