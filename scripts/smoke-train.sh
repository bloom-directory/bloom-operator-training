#!/usr/bin/env bash
# Phase 3 gate (docs/06-training.md): 5 optimizer steps on 20 tasks without
# OOM, with peak VRAM under 5000 MiB.
set -euo pipefail
cd "$(dirname "$0")/.."
# The project venv if it exists (see docs/07-runbook.md), else system python3.
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
OUT=${OUT:-runs/smoke-train}
rm -rf "$OUT"

# With GYM_URL set we attach to the server you started and leave its lifetime
# alone. Unset — the default — the trainer starts and supervises its own, which
# is the path a long run actually takes, so that is the path this gate covers.
if [[ -n "${GYM_URL:-}" ]]; then
  curl -sf "$GYM_URL/healthz" >/dev/null || {
    echo "GYM_URL is set to $GYM_URL but nothing is serving there"
    exit 1
  }
  echo "attaching to $GYM_URL (unset GYM_URL to test the supervised path)"
else
  echo "using a trainer-supervised env server"
fi

# Sample peak VRAM independently of the trainer, so the number is not the
# trainer's own claim about itself — but sample *this process*, not the whole
# card. The GPU is often shared (an ollama server, someone else's run), and
# whole-card sampling charges their memory to our budget and fails the gate for
# a reason that has nothing to do with the trainer.
PEAK_FILE=$(mktemp)
trap 'kill $SAMPLER 2>/dev/null || true; rm -f "$PEAK_FILE"' EXIT

"$PY" trainer/train.py --levels "${LEVELS:-0,1}" --prompts 20 --steps 5 \
    --out "$OUT" --num-generations "${G:-8}" \
    --generation-batch-size "${GEN_BS:-16}" --micro-batch "${MICRO:-2}" \
    --grad-accum "${ACC:-8}" &
TRAINER=$!

( while kill -0 $TRAINER 2>/dev/null; do
    # The trainer's own pid, plus any child it spawns on the device.
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits \
      | awk -F', *' -v root=$TRAINER '
          { cmd = "ps -o ppid= -p " $1; cmd | getline ppid; close(cmd)
            if ($1 == root || ppid+0 == root) print $2 }' >> "$PEAK_FILE"
    sleep 0.5
  done ) &
SAMPLER=$!

wait $TRAINER || { echo "FAIL: trainer exited nonzero"; exit 1; }
kill $SAMPLER 2>/dev/null || true
PEAK=$(sort -n "$PEAK_FILE" | tail -1)
[ -n "$PEAK" ] || { echo "FAIL: never sampled the trainer's GPU memory"; exit 1; }
echo "peak GPU memory during the run: ${PEAK} MiB (budget 5000)"
[ "$PEAK" -lt 5000 ] || { echo "FAIL: peak VRAM ${PEAK} MiB exceeds the 5000 MiB budget"; exit 1; }
[ -d "$OUT/adapter" ] || { echo "FAIL: no adapter written to $OUT/adapter"; exit 1; }
echo "smoke-train: PASS"
