#!/usr/bin/env bash
# The real OpenCode compatibility gate (release gate 6).
#
#   scripts/gate-opencode.sh [adapter-dir]
#
# What runs here, in order:
#   1. the model server serves the exact base + matching adapter
#      (serve-openai.py refuses a mismatched pair itself);
#   2. a gym is started with an isolated live daemon per worker. Its private
#      NFS/FUSE mount is transport for the `bloom` shim, never a path shown to
#      the model;
#   3. the installed opencode is checked against the pinned contract version;
#   4. `opencode run --format json --dir <scratch>` drives each episode:
#      OpenCode chooses `bash` calls to `bloom vfs`; its private shim transport
#      reaches the worker's mount. No model-facing mount path is required;
#   5. the transcript is scanned for any `bloom_vfs` call — one is a failure;
#   6. the hidden state verifier certifies the final machine state.
#
# Budget real time: each episode is a full OpenCode session.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}

# The contract pins one OpenCode version (crates/bloom-gym/src/shell.rs). A
# system `opencode` installed through a floating resolver reports whatever is
# newest that day, so the gate uses its own pinned copy when one is present.
# Install it with:
#
#   npm install --prefix .tools/opencode --no-save opencode-ai@<pinned version>
PINNED_OPENCODE_BIN="$PWD/.tools/opencode/node_modules/.bin"
if [[ -x "$PINNED_OPENCODE_BIN/opencode" ]]; then
    NODE_ROOT=$(mise where node@latest 2>/dev/null || true)
    PATH="$PINNED_OPENCODE_BIN${NODE_ROOT:+:$NODE_ROOT/bin}:$PATH"
    export PATH
fi

# The release adapter (scripts/release-adapter) by default. It is a default, not
# a promise: adapters are generated artifacts, so say which path is missing
# rather than failing deep inside a model load.
ADAPTER=${1:-$(cat scripts/release-adapter)}
if [[ ! -d "$ADAPTER" ]]; then
    echo "no adapter at '$ADAPTER'." >&2
    echo "usage: scripts/gate-opencode.sh <adapter-dir>" >&2
    echo "Train one first (scripts/correction-gate.sh, or trainer/cycle.py)," >&2
    echo "then pass its directory. Gate 6 certifies a model; it cannot run without one." >&2
    exit 1
fi
# Which families the gate drives. The default is the ceremony pair — the
# approval boundary. Set TASKS to gate bootstrap discovery or protocol reads.
# The model discovers `bloom`; the worker's mount is an internal shim transport:
#
#   TASKS=b0.find_bloom,b0.read_balances scripts/gate-opencode.sh <adapter>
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
"$PY" -m unittest trainer.test_agent_loop.OpenCodeContractDrift -v

echo "== serving the student (adapter ${ADAPTER})"
"$PY" scripts/serve-openai.py --adapter "$ADAPTER" --port "$MODEL_PORT" --allow-bloom-writes \
    >runs/opencode-gate-model.log 2>&1 &
MODEL_PID=$!
for _ in $(seq 1 120); do
    curl -sf "http://127.0.0.1:${MODEL_PORT}/v1/models" >/dev/null 2>&1 && break
    sleep 1
done

echo "== starting an isolated gym on port ${GYM_PORT}"
"$BIN" serve --port "$GYM_PORT" --workers "$WORKERS" >runs/opencode-gate-gym.log 2>&1 &
GYM_PID=$!
for _ in $(seq 1 90); do
    curl -sf "$GYM_URL/healthz" >/dev/null 2>&1 && break
    sleep 1
done

"$PY" trainer/opencode_gate.py \
    --model-url "http://127.0.0.1:${MODEL_PORT}/v1" \
    --tasks "$TASKS" \
    --wording "${WORDING:-held_out}" \
    --timeout "${TIMEOUT:-600}" \
    --out "${OUT:-runs/opencode-gate.json}"
