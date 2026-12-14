#!/usr/bin/env bash
# End-to-end Colab RL runner:
# 1. Uploads SFT adapter to an already-allocated (or newly allocated) Colab GPU VM
# 2. Starts rl_server.py on GPU with frozen 'ref' SFT adapter + batched generation
# 3. Opens SSH tunnel and runs host-side 4-worker parallel rl_driver.py against real Bloom 0.5.3
# 4. Downloads the RL-improved adapter to OUT_DIR
# NOTE: Do not run without explicit user approval.
set -euo pipefail

ADAPTER_DIR="${1:?Usage: colab_run_rl.sh <sft_adapter_dir> <out_dir> [steps] [model]}"
OUT_DIR="${2:?Usage: colab_run_rl.sh <sft_adapter_dir> <out_dir> [steps] [model]}"
STEPS="${3:-40}"
MODEL="${4:-Qwen/Qwen3-14B}"
PORT="${RL_LOCAL_PORT:-8445}"
GYM_DIR="/home/code/bloom/worktrees/antigravity/bloom-grpo-gym/bloom-053/scripts/bench_gym"
PY="/home/code/bloom/worktrees/agy-qwen-1109/bloom-grpo-gym/operator-ready/.venv/bin/python"

mkdir -p "$OUT_DIR"

echo "[1/5] Packing SFT adapter + RL server scripts..."
tar -C "$ADAPTER_DIR" -czf /tmp/rl_sft_adapter.tar.gz .
tar -C "$GYM_DIR" -czf /tmp/rl_gym_scripts.tar.gz rl_server.py rl_grpo.py collect.py tasks.py env.py

echo "[2/5] Uploading to Colab VM..."
colab upload /tmp/rl_sft_adapter.tar.gz /content/rl_sft_adapter.tar.gz
colab upload /tmp/rl_gym_scripts.tar.gz /content/rl_gym_scripts.tar.gz

cat > /tmp/colab_start_rl_server.py <<EOF
import os, subprocess, time, urllib.request
os.makedirs("/content/rl_adapter", exist_ok=True)
os.makedirs("/content/rl_scripts", exist_ok=True)
os.makedirs("/content/rl_out", exist_ok=True)
subprocess.run(["tar", "-xzf", "/content/rl_sft_adapter.tar.gz", "-C", "/content/rl_adapter"], check=True)
subprocess.run(["tar", "-xzf", "/content/rl_gym_scripts.tar.gz", "-C", "/content/rl_scripts"], check=True)
subprocess.run(["pkill", "-f", "rl_server.py"], check=False)
log = open("/content/rl_server.log", "w")
subprocess.Popen(
    [
        "python3", "/content/rl_scripts/rl_server.py",
        "--model", ${MODEL@Q},
        "--adapter", "/content/rl_adapter",
        "--out", "/content/rl_out",
        "--host", "127.0.0.1",
        "--port", "8000",
        "--lr", "1.5e-5",
        "--beta", "0.02",
        "--max-len", "16384",
    ],
    stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
)
for _ in range(180):
    try:
        urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=2).read()
        print("RL_SERVER_READY")
        break
    except Exception:
        time.sleep(2)
else:
    raise SystemExit("rl_server failed to start: " + open("/content/rl_server.log").read()[-2000:])
EOF

echo "[3/5] Starting GPU rl_server.py on Colab..."
timeout 420 colab exec -f /tmp/colab_start_rl_server.py

echo "[4/5] Opening SSH tunnel and running 4-worker parallel GRPO RL ($STEPS steps)..."
colab ssh -- -N -L "${PORT}:127.0.0.1:8000" &
SSH_PID=$!
trap 'kill $SSH_PID 2>/dev/null || true' EXIT
sleep 5

"$PY" "$GYM_DIR/rl_driver.py" \
  --server-url "http://127.0.0.1:${PORT}" \
  --steps "$STEPS" \
  --group-size 4 \
  --workers 4 \
  --temperature 0.7 \
  --log "$OUT_DIR/rl_train.jsonl"

echo "[5/5] Saving and downloading RL adapter..."
curl -sf -X POST "http://127.0.0.1:${PORT}/rl/save" -H "Content-Type: application/json" -d '{}'
cat > /tmp/colab_pack_rl_out.py <<'EOF'
import subprocess
subprocess.run(["tar", "-C", "/content/rl_out/adapter", "-czf", "/content/rl_adapter_out.tar.gz", "."], check=True)
print("PACKED_OK")
EOF
timeout 120 colab exec -f /tmp/colab_pack_rl_out.py
colab download /content/rl_adapter_out.tar.gz "$OUT_DIR/adapter.tar.gz"
mkdir -p "$OUT_DIR/adapter"
tar -xzf "$OUT_DIR/adapter.tar.gz" -C "$OUT_DIR/adapter"
echo "DONE! RL adapter saved to $OUT_DIR/adapter"
