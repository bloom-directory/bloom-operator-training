#!/usr/bin/env bash
# Launch the measured adapter in owner-supervised OpenCode against real Bloom.
# Requires ADAPTER and RELEASE_RESULTS_DIR with artifact-bound held-out results.
# Refuse stale endpoints, unmeasured weights and untested CLI versions.
# Remaining arguments are passed to OpenCode. RUST_LOG=error keeps daemon
# startup traces out of the model's command observations while retaining errors.
set -euo pipefail
OPERATOR_MODE=${BLOOM_OPERATOR_MODE:-inspection}
SERVER_MODE_ARGS=()
case "$OPERATOR_MODE" in
    inspection) ;;
    supervised) SERVER_MODE_ARGS+=(--allow-bloom-writes) ;;
    *) echo "BLOOM_OPERATOR_MODE must be inspection or supervised." >&2; exit 64 ;;
esac
for argument in "$@"; do
    case "$argument" in
        --auto|--auto=*|-m|-m?*|--model|--model=*|--agent|--agent=*|--attach|--attach=*|--share|--share=*)
            echo "The Bloom launcher rejects model/agent overrides, remote attachments and automatic permission approval." >&2
            exit 64
            ;;
    esac
done
case "${1:-}" in
    attach|serve|web|acp|providers|mcp|upgrade|uninstall|pr|github|import|export|agent|plugin|db|debug)
        echo "Use this launcher for the Bloom TUI or 'run'; manage OpenCode through its own command." >&2
        exit 64
        ;;
esac
cd "$(dirname "$0")/.."

# Bun extracts OpenTUI's native renderer into TMPDIR before dlopen(3). Training
# and OpenCode gate runs can fill this host's tmpfs/user quota, at which point
# Bun falls back to the virtual /$bunfs path and the TUI fails before drawing a
# frame. Keep the launcher's small native-library scratch files on the project
# filesystem instead. Set OPENCODE_TMPDIR to override this location.
export TMPDIR=${OPENCODE_TMPDIR:-"$PWD/runs/opencode-tmp"}
mkdir -p "$TMPDIR"

# The contract pins one OpenCode version; a system `opencode` installed through
# a floating resolver is whatever npm published today. Same guard as gate 6.
PINNED_OPENCODE_BIN="$PWD/.tools/opencode/node_modules/.bin"
if [[ -x "$PINNED_OPENCODE_BIN/opencode" ]]; then
    NODE_ROOT=$(mise where node@latest 2>/dev/null || true)
    PATH="$PINNED_OPENCODE_BIN${NODE_ROOT:+:$NODE_ROOT/bin}:$PATH"
    export PATH
fi

MODEL_URL=${MODEL_URL:-http://127.0.0.1:8430}
ADAPTER=${ADAPTER:-$(cat scripts/release-adapter)}
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}
# Where scripts/gate-final.sh writes the sweep; the check below refuses an
# incomplete or stale one.
RELEASE_RESULTS_DIR=${RELEASE_RESULTS_DIR:-runs/final}
RESULTS=("$RELEASE_RESULTS_DIR"/*.json)
"$PY" scripts/check-model-release.py --adapter "$ADAPTER" --operator-mode "$OPERATOR_MODE" "${RESULTS[@]}"
if [[ "$(opencode --version)" != "1.18.16" ]]; then
    echo "This operator requires pinned OpenCode 1.18.16." >&2
    exit 1
fi
BLOOM_VERSION=$(bloom --version)
if [[ "$BLOOM_VERSION" != $'bloom 0.3.2\nbloom-daemon 0.3.2\nbloom-ipc 1 (compatible; cli 1, daemon 1)' ]]; then
    echo "This model requires Bloom CLI and daemon 0.3.2 with compatible IPC; verify the deployed service combination before use." >&2
    exit 1
fi
if ! curl -sf "${MODEL_URL}/v1/models" >/dev/null 2>&1; then
    if [[ "$MODEL_URL" != "http://127.0.0.1:8430" || "${BLOOM_AUTOSTART:-1}" == "0" ]]; then
        echo "no model server at ${MODEL_URL}." >&2
        echo "Set MODEL_URL to a running endpoint, or leave the default URL and enable BLOOM_AUTOSTART." >&2
        exit 1
    fi

    if [[ ! -f "$ADAPTER/adapter_config.json" ]]; then
        echo "no trained Bloom adapter at '$ADAPTER' for automatic startup." >&2
        exit 1
    fi

    mkdir -p runs/serve
    echo "starting Bloom model server from $ADAPTER ..." >&2
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      nohup "$PY" scripts/serve-openai.py --adapter "$ADAPTER" --port 8430 "${SERVER_MODE_ARGS[@]}" \
      >runs/serve/server.log 2>&1 &
    echo $! >runs/serve/server.pid
    for _ in $(seq 1 120); do
        curl -sf "${MODEL_URL}/v1/models" >/dev/null 2>&1 && break
        sleep 1
    done
    if ! curl -sf "${MODEL_URL}/v1/models" >/dev/null 2>&1; then
        echo "model server did not become healthy; see runs/serve/server.log" >&2
        exit 1
    fi
fi

# Check loaded bytes, including an endpoint that was healthy before this launch.
"$PY" scripts/check-model-release.py --adapter "$ADAPTER" --operator-mode "$OPERATOR_MODE" --model-url "$MODEL_URL" "${RESULTS[@]}"

# Inline configuration wins over older installed agent permissions. It contains
# only this local provider and the owner-supervised Bloom agent, no credentials.
export OPENCODE_CONFIG_CONTENT
OPENCODE_CONFIG_CONTENT=$("$PY" - "$MODEL_URL" <<'PY'
import json
import sys
sys.path.insert(0, 'trainer')
from opencode_gate import opencode_config
print(json.dumps(opencode_config(sys.argv[1].rstrip('/') + '/v1', 'bloom-student')))
PY
)

# `error`, not `off`: a real failure inside bloom should still reach the model.
export RUST_LOG=${RUST_LOG:-error}

# This agent carries its own purpose-built, contract-hashed instructions.
# Do not append an unrelated global Claude compatibility prompt to them.
export OPENCODE_DISABLE_CLAUDE_CODE_PROMPT=1

exec opencode --pure --agent bloom "$@"
