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
OLLAMA_MODEL="${OLLAMA_MODEL:-bloom-operator:v10}"
CONTEXT="${BLOOM_CONTEXT:-16384}"
MAX_TOKENS="${BLOOM_MAX_TOKENS:-2048}"

if ! curl -sf "${OLLAMA_URL}/api/tags" | grep -q "\"${OLLAMA_MODEL}\""; then
    echo "Ollama model '${OLLAMA_MODEL}' not found at ${OLLAMA_URL}." >&2
    exit 1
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
      "baseUrl": "${OLLAMA_URL}/v1",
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

SYSTEM_PROMPT="You are an autonomous operator inside a Linux environment with Bloom. Use the \`bash\` tool to inspect Bloom via \`bloom vfs\` and run commands.
- Printing text or JSON in chat does not run commands; always use \`bash\`.
- Read \`bloom vfs cat /AGENTS.md\` before acting on Bloom.
- Bloom requires a human signature before any funds move."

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
