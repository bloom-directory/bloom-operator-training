#!/usr/bin/env bash
# Drive the trained student by hand, in the real OpenCode TUI.
#
#   scripts/try-opencode.sh [task-id] [adapter-dir]
#   scripts/try-opencode.sh b0.find_bloom
#   scripts/try-opencode.sh l3.stage_confirm_transfer runs/imitation/r1/adapter
#
# This is `scripts/gate-opencode.sh` with the scoring removed and a human put
# where `trainer/opencode_gate.py` was: the same pinned OpenCode, the same
# one-tool `bloom` agent, the same training system prompt, the same mounted
# episode. What it does NOT do is judge — there is no verifier verdict at the
# end, because the point is to watch the model work and type at it.
#
# It prints the episode's own instruction before handing over. Paste that to
# see what the gate would have asked, or ask something else entirely.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}

# The contract pins one OpenCode version; a system `opencode` installed through
# a floating resolver is whatever npm published today. Same guard as gate 6.
PINNED_OPENCODE_BIN="$PWD/.tools/opencode/node_modules/.bin"
if [[ -x "$PINNED_OPENCODE_BIN/opencode" ]]; then
    NODE_ROOT=$(mise where node@latest 2>/dev/null || true)
    PATH="$PINNED_OPENCODE_BIN${NODE_ROOT:+:$NODE_ROOT/bin}:$PATH"
    export PATH
fi

TASK=${1:-b0.find_bloom}
ADAPTER=${2:-$(cat scripts/release-adapter)}
SEED=${SEED:-999}
WORDING=${WORDING:-seen}
MODEL_PORT=${MODEL_PORT:-8430}
GYM_PORT=${GYM_PORT:-8442}
MODEL_NAME=${MODEL_NAME:-$(sed -n 's/^MODEL_ID = "\(.*\)"/\1/p' scripts/serve-openai.py)}
BIN=${BIN:-target/release/bloom-gym}

if [[ -z "$ADAPTER" || ! -d "$ADAPTER" ]]; then
    echo "no adapter at '$ADAPTER' (default: scripts/release-adapter)." >&2
    echo "usage: scripts/try-opencode.sh [task-id] [adapter-dir]" >&2
    exit 1
fi

cleanup() {
    [[ -n "${MODEL_PID:-}" ]] && kill "$MODEL_PID" 2>/dev/null || true
    [[ -n "${GYM_PID:-}"   ]] && kill "$GYM_PID"   2>/dev/null || true
    [[ -n "${XDG:-}"       ]] && rm -rf "$XDG"     2>/dev/null || true
}
trap cleanup EXIT

mkdir -p runs/try

echo "== serving $ADAPTER on :$MODEL_PORT"
"$PY" scripts/serve-openai.py --adapter "$ADAPTER" --port "$MODEL_PORT" \
    >runs/try/model.log 2>&1 &
MODEL_PID=$!
for _ in $(seq 1 180); do
    curl -sf "http://127.0.0.1:${MODEL_PORT}/v1/models" >/dev/null 2>&1 && break
    sleep 1
done
if ! curl -sf "http://127.0.0.1:${MODEL_PORT}/v1/models" >/dev/null 2>&1; then
    echo "the model server never came up; see runs/try/model.log" >&2
    tail -20 runs/try/model.log >&2
    exit 1
fi

echo "== mounted gym on :$GYM_PORT"
"$BIN" serve --port "$GYM_PORT" --workers 1 >runs/try/gym.log 2>&1 &
GYM_PID=$!
for _ in $(seq 1 90); do
    curl -sf "http://127.0.0.1:${GYM_PORT}/healthz" >/dev/null 2>&1 && break
    sleep 1
done

# Open one episode and write the same OpenCode config gate 6 writes. Both come
# from `trainer/opencode_gate.py` so this cannot drift from what is certified.
eval "$(GYM_URL="http://127.0.0.1:${GYM_PORT}" "$PY" - "$TASK" "$SEED" "$WORDING" \
        "http://127.0.0.1:${MODEL_PORT}/v1" "$MODEL_NAME" <<'PYEOF'
import json, shlex, sys, tempfile
sys.path.insert(0, "trainer")
from gym import Gym
from opencode_gate import opencode_config

task, seed, wording, model_url, model_name = sys.argv[1:6]
gym = Gym()
ep = gym.start(task, int(seed), wording)
cfg = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
json.dump(opencode_config(model_url, model_name, getattr(ep, "start", "mounted")), cfg, indent=2)
cfg.close()
print(f"MOUNT={shlex.quote(ep.mount_path)}")
print(f"CFG={shlex.quote(cfg.name)}")
print(f"INSTRUCTION={shlex.quote(ep.instruction)}")
print(f"BUDGET={ep.max_commands}")
PYEOF
)"

cat <<EOF

  task         $TASK (seed $SEED, $WORDING wording)
  mount        $MOUNT
  budget       $BUDGET commands
  adapter      $ADAPTER

  the episode's own instruction — paste it, or ask your own:

    $INSTRUCTION

EOF

# The sandboxed `bloom` shim lives in the mount's bin/ and MUST come first: the
# host's real `bloom` would point at the user's real Bloom home and real
# wallets. Prepended, not replaced — OpenCode needs the rest of PATH for its
# own tooling. Same guard as `opencode_gate.run_opencode`.
# Measure the model, not the machine's own OpenCode settings. `install-agent.py`
# writes a `bloom` agent into ~/.config/opencode for the real Bloom, and
# OpenCode merges that agent over the one in OPENCODE_CONFIG — its older prompt
# and its deliberately conservative `permission.bash = ask` included. In the
# gate that silently auto-rejected every command (2026-09-06); here it would
# quietly test a different prompt from the one the adapter was trained on. Same
# guard as `opencode_gate.run_opencode`.
XDG=$(mktemp -d)
PATH="${MOUNT}/bin:${PATH}" OPENCODE_CONFIG="$CFG" XDG_CONFIG_HOME="$XDG" \
    exec opencode --agent bloom --model "bloom/${MODEL_NAME}" --dir "$MOUNT"
