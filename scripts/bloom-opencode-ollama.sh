#!/usr/bin/env bash
# Launch a local Ollama-quantized Bloom operator model in OpenCode against the real Bloom triad.
# Usage: scripts/bloom-opencode-ollama.sh [extra opencode args...]
# Example: scripts/bloom-opencode-ollama.sh run "what is my wallet address and ETH balance?"
set -euo pipefail

cd "$(dirname "$0")/.."

OPENCODE_BIN=$(command -v opencode || true)
if [[ -z "$OPENCODE_BIN" ]]; then
    echo "opencode CLI not found on PATH." >&2
    exit 1
fi

OLLAMA_URL="${OLLAMA_URL:-http://127.0.0.1:11434}"
BRIDGE_PORT="${BRIDGE_PORT:-11435}"
BRIDGE_URL="http://127.0.0.1:${BRIDGE_PORT}"
OLLAMA_MODEL="${OLLAMA_MODEL:-bloom-operator:latest}"
CONTEXT="${BLOOM_CONTEXT:-16384}"
MAX_TOKENS="${BLOOM_MAX_TOKENS:-2048}"

if ! curl -sf "${OLLAMA_URL}/api/tags" | grep -q "\"${OLLAMA_MODEL}\""; then
    echo "Ollama model '${OLLAMA_MODEL}' not found at ${OLLAMA_URL}." >&2
    exit 1
fi

if ! curl -sf "${BRIDGE_URL}/v1/models" >/dev/null 2>&1; then
    mkdir -p runs/serve
    nohup env OLLAMA_URL="$OLLAMA_URL" BRIDGE_PORT="$BRIDGE_PORT" BLOOM_CONTEXT="$CONTEXT" \
        python3 scripts/ollama-openai-bridge.py > runs/serve/ollama-bridge.log 2>&1 &
    for _ in $(seq 1 20); do
        curl -sf "${BRIDGE_URL}/v1/models" >/dev/null 2>&1 && break
        sleep 0.2
    done
fi

export OPENCODE_CONFIG_CONTENT
OPENCODE_CONFIG_CONTENT=$(cat <<EOF
{
  "\$schema": "https://opencode.ai/config.json",
  "provider": {
    "bloom-ollama": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Bloom Local Ollama",
      "options": {
        "baseURL": "${BRIDGE_URL}/v1",
        "apiKey": "ollama"
      },
      "models": {
        "${OLLAMA_MODEL}": {
          "name": "Bloom Operator (${OLLAMA_MODEL})",
          "limit": {
            "context": ${CONTEXT},
            "output": ${MAX_TOKENS}
          }
        }
      }
    }
  },
  "model": "bloom-ollama/${OLLAMA_MODEL}"
}
EOF
)

export RUST_LOG=${RUST_LOG:-error}
if [[ $# -gt 0 && "$1" == "run" ]]; then
    shift
    exec "$OPENCODE_BIN" run --standalone --model "bloom-ollama/${OLLAMA_MODEL}" "$@"
else
    exec "$OPENCODE_BIN" --standalone "$@"
fi
