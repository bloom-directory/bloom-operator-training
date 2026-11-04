#!/usr/bin/env bash
# Evaluate every family with N seeds each (default 20), including held-out wording.
#   scripts/eval.sh runs/l01/adapter [out.json]
set -euo pipefail
cd "$(dirname "$0")/.."
# The project venv if it exists (see docs/07-runbook.md), else system python3.
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
ADAPTER=${1:?usage: scripts/eval.sh <adapter-dir> [out.json]}
OUT=${2:-runs/eval.json}
# MODE=agent measures the multi-turn bloom_vfs loop the model is trained for;
# MODE=script reproduces the historical single-turn numbers. WORDING=both adds
# the Gate C1 paraphrase holdout.
"$PY" trainer/evaluate.py --adapter "$ADAPTER" --levels "${LEVELS:-0,1}" \
    --mode "${MODE:-agent}" --wording "${WORDING:-both}" \
    --n "${N:-20}" --even --split "${SPLIT:-test}" --seed "${EVAL_SEED:-1234}" --out "$OUT"
