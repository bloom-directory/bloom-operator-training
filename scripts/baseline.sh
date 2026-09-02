#!/usr/bin/env bash
# Record the untrained baseline. Phase 4's gate is +0.15 absolute over this
# number, so without it the gate is unmeasurable.
set -euo pipefail
cd "$(dirname "$0")/.."
# The project venv if it exists (see docs/07-runbook.md), else system python3.
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
OUT=${OUT:-runs/baseline.json}
# The baseline has to be measured the same way the trained model is, or the
# comparison is between two different things. MODE=agent is the multi-turn
# mounted OpenCode bash loop; MODE=script reproduces the historical single-turn number.
"$PY" trainer/evaluate.py --levels "${LEVELS:-0,1}" --n "${N:-200}" \
    --mode "${MODE:-agent}" --wording "${WORDING:-both}" \
    --split "${SPLIT:-test}" --seed "${EVAL_SEED:-1234}" --out "$OUT"
