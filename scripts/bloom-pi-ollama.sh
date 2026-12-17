#!/usr/bin/env bash
# Launch a local Ollama-quantized Bloom operator model in Pi against the real Bloom triad.
# Usage: scripts/bloom-pi-ollama.sh [extra pi args...]
# Override model with: OLLAMA_MODEL=bloom-operator:v10 scripts/bloom-pi-ollama.sh
set -euo pipefail

cd "$(dirname "$0")/.."

PI_BIN=$(command -v pi || true)
if [[ -z "$PI_BIN" ]]; then
    echo "pi CLI not found on PATH." >&2
    exit 1
fi

OLLAMA_URL="${OLLAMA_URL:-http://127.0.0.1:11434}"
BRIDGE_PORT="${BRIDGE_PORT:-11435}"
BRIDGE_URL="http://127.0.0.1:${BRIDGE_PORT}"
OLLAMA_MODEL="${OLLAMA_MODEL:-bloom-operator:v10}"
CONTEXT="${BLOOM_CONTEXT:-16384}"
MAX_TOKENS="${BLOOM_MAX_TOKENS:-2048}"

if ! curl -sf "${OLLAMA_URL}/api/tags" | grep -q "\"${OLLAMA_MODEL}\""; then
    echo "Ollama model '${OLLAMA_MODEL}' not found at ${OLLAMA_URL}." >&2
    exit 1
fi

if ! curl -sf "${BRIDGE_URL}/v1/models" >/dev/null 2>&1; then
    mkdir -p runs/serve
    nohup env OLLAMA_URL="$OLLAMA_URL" BRIDGE_PORT="$BRIDGE_PORT" python3 scripts/ollama-openai-bridge.py \
        > runs/serve/ollama-bridge.log 2>&1 &
    for _ in $(seq 1 20); do
        curl -sf "${BRIDGE_URL}/v1/models" >/dev/null 2>&1 && break
        sleep 0.2
    done
fi

PI_CONFIG_DIR="$PWD/runs/pi-ollama-config"
mkdir -p "$PI_CONFIG_DIR"

cat << EOF > "$PI_CONFIG_DIR/settings.json"
{
  "compaction": {
    "enabled": true,
    "reserveTokens": 4096,
    "keepRecentTokens": 4096
  }
}
EOF

cat << EOF > "$PI_CONFIG_DIR/models.json"
{
  "providers": {
    "bloom-ollama": {
      "name": "Bloom Local Ollama",
      "baseUrl": "${BRIDGE_URL}/v1",
      "api": "openai-completions",
      "apiKey": "ollama",
      "models": [
        {
          "id": "${OLLAMA_MODEL}",
          "name": "Bloom Operator (${OLLAMA_MODEL})",
          "reasoning": true,
          "contextWindow": ${CONTEXT},
          "maxTokens": ${MAX_TOKENS}
        }
      ]
    }
  }
}
EOF

SYSTEM_PROMPT="You are an autonomous operator inside a Linux container. Use the \`bash\` tool to inspect files and run commands.
- Printing text or JSON in chat does not create files or run commands; always use \`bash\`.
- Be concise and batch read-only commands into one \`bash\` call.

This machine uses Bloom: \`bloom vfs cat /AGENTS.md\` explains it. Bloom requires a human signature before any funds move."

export PI_CODING_AGENT_DIR="$PI_CONFIG_DIR"
export RUST_LOG=${RUST_LOG:-error}

exec "$PI_BIN" \
    --provider bloom-ollama \
    --model "$OLLAMA_MODEL" \
    --tools bash \
    --no-context-files \
    --no-skills \
    --no-prompt-templates \
    --system-prompt "$SYSTEM_PROMPT" \
    "$@"
