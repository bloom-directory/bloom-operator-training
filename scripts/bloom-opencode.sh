#!/usr/bin/env bash
# Launch a trained adapter in OpenCode against the real Bloom triad.
# ADAPTER defaults to scripts/release-adapter. Bloom writes are allowed;
# Bloom itself requires a human signature before funds move.
# Remaining arguments are passed to OpenCode. RUST_LOG=error keeps daemon
# startup traces out of the model's command observations while retaining errors.
set -euo pipefail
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

# Keep pinned OpenCode's local database isolated from any newer version of
# OpenCode installed globally on the host.
export XDG_DATA_HOME=${OPENCODE_DATA_HOME:-"$PWD/runs/opencode-data"}
mkdir -p "$XDG_DATA_HOME"

# The contract pins one OpenCode version; a system `opencode` installed through
# a floating resolver is whatever npm published today. Same guard as gate 6.
PINNED_OPENCODE_BIN="$PWD/.tools/opencode/node_modules/.bin"
if [[ ! -x "$PINNED_OPENCODE_BIN/opencode" ]]; then
    common=$(git rev-parse --git-common-dir 2>/dev/null || true)
    if [[ -n $common && -x "$common/../.tools/opencode/node_modules/.bin/opencode" ]]; then
        PINNED_OPENCODE_BIN=$(cd "$common/../.tools/opencode/node_modules/.bin" && pwd)
    fi
fi
if [[ -x "$PINNED_OPENCODE_BIN/opencode" ]]; then
    NODE_ROOT=$(mise where node@latest 2>/dev/null || true)
    PATH="$PINNED_OPENCODE_BIN${NODE_ROOT:+:$NODE_ROOT/bin}:$PATH"
    export PATH
fi

MODEL_URL=${MODEL_URL:-http://127.0.0.1:8430}
ADAPTER=${ADAPTER:-$(cat scripts/release-adapter)}
if [[ -z ${PY:-} ]]; then
    if [[ -x .venv/bin/python ]]; then
        PY=.venv/bin/python
    else
        common=$(git rev-parse --git-common-dir 2>/dev/null || true)
        if [[ -n $common && -x $common/../.venv/bin/python ]]; then
            PY=$(cd "$common/../.venv/bin" && pwd)/python
        else
            PY=python3
        fi
    fi
fi
if ! command -v opencode >/dev/null 2>&1; then
    echo "opencode CLI not found on PATH." >&2
    exit 1
fi
if [[ "$MODEL_URL" == "http://127.0.0.1:8430" && -f runs/serve/server.pid ]] && curl -sf "${MODEL_URL}/v1/models" >/dev/null 2>&1; then
    if ! "$PY" scripts/check-served-adapter.py "$MODEL_URL" "$ADAPTER" >/dev/null 2>&1; then
        old_pid=$(cat runs/serve/server.pid 2>/dev/null || true)
        if [[ -n "$old_pid" ]] && kill -0 "$old_pid" 2>/dev/null; then
            kill "$old_pid" 2>/dev/null || true
            for _ in $(seq 1 20); do
                kill -0 "$old_pid" 2>/dev/null || break
                sleep 0.2
            done
        fi
    fi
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
    echo "waiting for GPU availability (up to ${GPU_WAIT_SECONDS:-600} s)..." >&2
    deadline=$((SECONDS + ${GPU_WAIT_SECONDS:-600}))
    while ! BLOOM_GPU_MAX_USED_MIB=${BLOOM_GPU_MAX_USED_MIB:-4000} "$PY" -c 'import sys; sys.path.insert(0, "trainer"); from gpu import gpu_lease; import torch; gpu_lease(enabled=torch.cuda.is_available()).__enter__()' 2>runs/serve/gpu-wait.log; do
        if (( SECONDS >= deadline )); then
            echo "GPU not available; last reason:" >&2
            tail -n 3 runs/serve/gpu-wait.log >&2
            exit 1
        fi
        sleep 4
    done
    echo "starting Bloom model server from $ADAPTER ..." >&2
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      BLOOM_GPU_MAX_USED_MIB=${BLOOM_GPU_MAX_USED_MIB:-4000} \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      nohup "$PY" scripts/serve-openai.py --adapter "$ADAPTER" --port 8430 \
      >runs/serve/server.log 2>&1 &
    echo $! >runs/serve/server.pid
    for _ in $(seq 1 600); do
        curl -sf "${MODEL_URL}/v1/models" >/dev/null 2>&1 && break
        sleep 1
    done
    if ! curl -sf "${MODEL_URL}/v1/models" >/dev/null 2>&1; then
        echo "model server did not become healthy; see runs/serve/server.log" >&2
        tail -n 30 runs/serve/server.log >&2 || true
        exit 1
    fi
fi

# A reused or fresh server must serve exactly this adapter, operator runtime
# and write mode. Anything else fails closed.
"$PY" scripts/check-served-adapter.py "$MODEL_URL" "$ADAPTER" || exit 1

# Inline configuration wins over older installed agent permissions. It contains
# only this local provider and the owner-supervised Bloom agent, no credentials.
export OPENCODE_CONFIG_CONTENT
OPENCODE_CONFIG_CONTENT=$("$PY" - "$MODEL_URL" <<'PY'
import json
import os
import sys
sys.path.insert(0, 'trainer')
from opencode_gate import opencode_config, scripted_dev_bash_allowed
print(json.dumps(opencode_config(sys.argv[1].rstrip('/') + '/v1', 'bloom-student',
                                allow_all_bash=scripted_dev_bash_allowed(os.environ))))
PY
)

# `error`, not `off`: a real failure inside bloom should still reach the model.
export RUST_LOG=${RUST_LOG:-error}

# This agent carries its own purpose-built, contract-hashed instructions.
# Do not append an unrelated global Claude compatibility prompt to them.
export OPENCODE_DISABLE_CLAUDE_CODE_PROMPT=1

exec opencode --pure --agent bloom "$@"
