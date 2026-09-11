#!/usr/bin/env bash
# Open OpenCode on the trained Bloom student, against the real `bloom` on this
# host. Everything after `--` (or any extra argument) is passed to opencode.
#
#   scripts/bloom-opencode.sh                 # the TUI
#   scripts/bloom-opencode.sh run "what wallets do i have?"
#
# The one thing this adds over `opencode --agent bloom` is RUST_LOG.
#
# `bloom` logs its RPC engine startup to stderr at INFO — 13 lines per
# invocation, ANSI-coloured, before any output the command was asked for. The
# OpenCode bash tool hands the model stdout and stderr concatenated, so what
# the model reads back from `bloom vfs ls /wallets` opens with
#
#     2026-09-04T01:54:31.666980Z  INFO rpc.engine.built chain=anvil ...
#
# and the directory listing is somewhere below the fold. Measured 2026-09-03:
# the student answered several turns by quoting a log timestamp back, because
# that genuinely is what the top of its observation said.
#
# The gym's `bloom` shim prints no such preamble, so nothing in training taught
# the model to read past it. Until a corpus is collected against output that
# looks like this, silencing the logs is what makes the agent usable — and it
# is the right default regardless: the model is being asked to read command
# output, not a daemon's startup trace.
set -euo pipefail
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
if ! curl -sf "${MODEL_URL}/v1/models" >/dev/null 2>&1; then
    if [[ "$MODEL_URL" != "http://127.0.0.1:8430" || "${BLOOM_AUTOSTART:-1}" == "0" ]]; then
        echo "no model server at ${MODEL_URL}." >&2
        echo "Set MODEL_URL to a running endpoint, or leave the default URL and enable BLOOM_AUTOSTART." >&2
        exit 1
    fi

    ADAPTER=${ADAPTER:-}
    if [[ -z "$ADAPTER" ]]; then
        # r2 is intentionally absent: its lower teacher-forced loss hid a
        # catastrophic autoregressive regression (zero tool calls in the real
        # OpenCode gate). Only checkpoints that remain release candidates may
        # be auto-selected.
        for candidate in runs/training-v7/r3/adapter runs/training-v7/r1/adapter; do
            if [[ -f "$candidate/adapter_config.json" ]]; then
                ADAPTER=$candidate
                break
            fi
        done
    fi
    if [[ -z "$ADAPTER" || ! -f "$ADAPTER/adapter_config.json" ]]; then
        echo "no trained Bloom adapter is available for automatic startup." >&2
        exit 1
    fi

    PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}
    mkdir -p runs/serve
    echo "starting Bloom model server from $ADAPTER ..." >&2
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      nohup "$PY" scripts/serve-openai.py --adapter "$ADAPTER" --port 8430 \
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

# `error`, not `off`: a real failure inside bloom should still reach the model.
export RUST_LOG=${RUST_LOG:-error}

# This agent carries its own purpose-built, contract-hashed instructions.
# Do not append an unrelated global Claude compatibility prompt to them.
export OPENCODE_DISABLE_CLAUDE_CODE_PROMPT=1

exec opencode --agent bloom "$@"
