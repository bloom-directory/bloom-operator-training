#!/usr/bin/env bash
# Launch a trained adapter in Pi against the real Bloom triad.
# ADAPTER defaults to scripts/release-adapter. Bloom writes are allowed;
# Bloom itself requires a human signature before funds move.
set -euo pipefail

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

# A reused or fresh server must serve exactly this adapter and operator runtime. Anything else fails closed.
"$PY" scripts/check-served-adapter.py "$MODEL_URL" "$ADAPTER" || exit 1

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
