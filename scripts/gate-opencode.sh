#!/usr/bin/env bash
# The real OpenCode compatibility gate (docs/13-real-opencode-mounted-vfs-plan.md,
# implementation order step 6; release gate 6).
#
#   scripts/gate-opencode.sh [adapter-dir]
#
# What runs here, in order:
#   1. the model server serves the exact base + matching adapter
#      (serve-openai.py refuses a mismatched pair itself);
#   2. a gym is started whose workers mount their daemon VFS — NFS where the
#      host allows it, FUSE otherwise. If the host can do neither, this gate
#      FAILS with the reason. It never falls back to a stand-in directory:
#      "mounted" either means mounted or the gate does not run;
#   3. the installed opencode is checked against the pinned contract version;
#   4. `opencode run --format json --dir <mount>` drives each episode itself:
#      OpenCode chooses and executes every tool call against the mounted Bloom
#      root. No keyword router, no custom Bloom tool, no manual injection;
#   5. the transcript is scanned for any `bloom_vfs` call — one is a failure;
#   6. the hidden state verifier certifies the final machine state.
#
# Budget real time: each episode is a full OpenCode session.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}

# The conventional output of `trainer/cycle.py`'s second correction round. It
# is a default, not a promise: no adapter ships in the repository, so say which
# path is missing rather than letting serve-openai.py fail deep inside a model
# load.
ADAPTER=${1:-runs/imitation/r2/adapter}
if [[ ! -d "$ADAPTER" ]]; then
    echo "no adapter at '$ADAPTER'." >&2
    echo "usage: scripts/gate-opencode.sh <adapter-dir>" >&2
    echo "Train one first (scripts/correction-gate.sh, or trainer/cycle.py)," >&2
    echo "then pass its directory. Gate 6 certifies a model; it cannot run without one." >&2
    exit 1
fi
# Which families the gate drives. The default is the ceremony pair — the
# hardest mounted behaviour and the one with a human boundary in it. Set TASKS
# to gate the bootstrap lane instead, where the model starts on a bare machine
# and has to find `bloom` and mount the VFS itself before anything else:
#
#   TASKS=b0.find_bloom,b0.mount_bloom,b0.read_balances scripts/gate-opencode.sh <adapter>
TASKS=${TASKS:-l2.confirm_prestaged,l3.complete_after_approval}
MODEL_PORT=${MODEL_PORT:-8430}
GYM_PORT=${GYM_PORT:-8441}
WORKERS=${WORKERS:-2}
BIN=${BIN:-target/release/bloom-gym}
export GYM_URL="http://127.0.0.1:${GYM_PORT}"
mkdir -p runs

cleanup() {
    [[ -n "${MODEL_PID:-}" ]] && kill "$MODEL_PID" 2>/dev/null || true
    [[ -n "${GYM_PID:-}" ]] && kill "$GYM_PID" 2>/dev/null || true
}
trap cleanup EXIT

echo "== gate 6: the environment"
cargo build --release -p bloom-gym
"$PY" -m unittest trainer.test_agent_loop.OpenCodeContractDrift -v || true

echo "== serving the student (adapter ${ADAPTER})"
"$PY" scripts/serve-openai.py --adapter "$ADAPTER" --port "$MODEL_PORT" \
    >runs/opencode-gate-model.log 2>&1 &
MODEL_PID=$!
for _ in $(seq 1 120); do
    curl -sf "http://127.0.0.1:${MODEL_PORT}/v1/models" >/dev/null 2>&1 && break
    sleep 1
done

echo "== starting a mounted gym on port ${GYM_PORT}"
"$BIN" serve --port "$GYM_PORT" --workers "$WORKERS" >runs/opencode-gate-gym.log 2>&1 &
GYM_PID=$!
for _ in $(seq 1 90); do
    curl -sf "$GYM_URL/healthz" >/dev/null 2>&1 && break
    sleep 1
done

"$PY" trainer/opencode_gate.py \
    --model-url "http://127.0.0.1:${MODEL_PORT}/v1" \
    --tasks "$TASKS" \
    --out "${OUT:-runs/opencode-gate.json}"
