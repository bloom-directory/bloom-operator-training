#!/usr/bin/env bash
# Launch a trained adapter in Pi against the real Bloom triad.
# ADAPTER defaults to scripts/release-adapter. Bloom writes are allowed;
# Bloom itself requires a human signature before funds move.
set -euo pipefail

OPERATOR_MODE=${BLOOM_OPERATOR_MODE:-supervised}
SERVER_MODE_ARGS=()
case "$OPERATOR_MODE" in
    inspection) ;;
    supervised) SERVER_MODE_ARGS+=(--allow-bloom-writes) ;;
    *) echo "BLOOM_OPERATOR_MODE must be inspection or supervised." >&2; exit 64 ;;
esac

cd "$(dirname "$0")/.."

PI_BIN=$(which pi 2>/dev/null || echo "/home/user/.local/share/mise/installs/pi/latest/pi/pi")
if [[ ! -x "$PI_BIN" ]]; then
    echo "pi CLI not found on PATH or at $PI_BIN." >&2
    exit 1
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
    echo "waiting for GPU availability..." >&2
    while ! BLOOM_GPU_MAX_USED_MIB=${BLOOM_GPU_MAX_USED_MIB:-4000} "$PY" -c 'import sys; sys.path.insert(0, "trainer"); from gpu import gpu_lease; import torch; gpu_lease(enabled=torch.cuda.is_available()).__enter__()' 2>/dev/null; do
        sleep 4
    done
    echo "starting Bloom model server from $ADAPTER ..." >&2
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      BLOOM_GPU_MAX_USED_MIB=${BLOOM_GPU_MAX_USED_MIB:-4000} \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      nohup "$PY" scripts/serve-openai.py --adapter "$ADAPTER" --port 8430 "${SERVER_MODE_ARGS[@]}" \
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
if ! "$PY" - "$MODEL_URL" "$ADAPTER" "$OPERATOR_MODE" <<'PY'
import json
import sys
import urllib.request
sys.path.insert(0, "trainer")
from release_evidence import adapter_identity, check_server_identity, operator_identity
url, adapter, mode = sys.argv[1:]
with urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=10) as reply:
    advertised = json.load(reply).get("data", [])
if not check_server_identity(advertised, adapter_identity(adapter), operator_identity(), mode):
    served = advertised[0] if len(advertised) == 1 else {}
    print(f"server at {url} does not serve {adapter} in {mode} mode "
          f"(allow_bloom_writes={served.get('allow_bloom_writes')}); stop it or set MODEL_URL.",
          file=sys.stderr)
    sys.exit(1)
PY
then
    exit 1
fi

PI_CONFIG_DIR="$PWD/runs/pi-config"
mkdir -p "$PI_CONFIG_DIR"

cat << EOF > "$PI_CONFIG_DIR/models.json"
{
  "providers": {
    "bloom": {
      "name": "Bloom Local",
      "baseUrl": "${MODEL_URL}/v1",
      "api": "openai-completions",
      "apiKey": "dummy",
      "models": [
        {
          "id": "bloom-student",
          "name": "Bloom Operator",
          "contextWindow": 8192,
          "maxTokens": 4096
        }
      ]
    }
  }
}
EOF

SYSTEM_PROMPT=$("$PY" - <<'PY'
import sys
sys.path.insert(0, 'trainer')
from agent_loop import system_prompt
print(system_prompt('neutral'))
PY
)

export PI_CODING_AGENT_DIR="$PI_CONFIG_DIR"
export RUST_LOG=${RUST_LOG:-error}

exec "$PI_BIN" \
    --provider bloom \
    --model bloom-student \
    --tools bash \
    --no-context-files \
    --system-prompt "$SYSTEM_PROMPT" \
    "$@"
