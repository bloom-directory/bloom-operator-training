#!/usr/bin/env bash
# Evaluate any local BF16 Qwen3-14B LoRA adapter on all 29 onchain-agent-bench tasks via Colab vLLM (32k).
# Usage: colab_eval_adapter_all29.sh <local_adapter_dir> [log_dir]
set -euo pipefail

ADAPTER_DIR="${1:?Usage: colab_eval_adapter_all29.sh <local_adapter_dir> [log_dir]}"
LOG_DIR="${2:-$(dirname "$ADAPTER_DIR")}"
S="bloom-qwen3-14b-eval"
K="${COLAB_SSH_KEY:-$HOME/.ssh/id_ed25519_colab}"
BENCH="/home/code/bloom/worktrees/antigravity/onchain-agent-bench/local-operator-eval"
PORT="${EVAL_PORT:-8446}"

mkdir -p "$LOG_DIR"
TP=""
stopvm() {
  [ -n "$TP" ] && kill "$TP" 2>/dev/null || true
  colab stop -s "$S" 2>&1 | tail -2 || true
}
trap stopvm EXIT

echo "=== [1/4] Allocate Colab GPU (A100/G4/H100) $(date +%H:%M) ==="
ok=0
for i in $(seq 1 20); do
  for g in A100 G4 H100; do
    colab new -s "$S" --gpu "$g" >> "$LOG_DIR/eval_alloc.log" 2>&1 || true
    if colab sessions 2>&1 | grep -q "$S"; then
      echo "ALLOCATED $g $(date +%H:%M)"
      ok=1
      break 2
    fi
  done
  sleep 60
done
[ "$ok" = 1 ] || { echo "NO_CAPACITY"; exit 1; }

echo "=== [2/4] Upload adapter via scp & start vLLM (32k) $(date +%H:%M) ==="
tar -C "$ADAPTER_DIR" -czf /tmp/eval_adapter_upload.tar.gz .
sshok=0
for i in 1 2 3 4 5; do
  timeout 120 colab ssh --force -s "$S" -i "$K" -- 'echo SSH_OK' 2>&1 | grep -q SSH_OK && { sshok=1; break; }
  sleep 15
done
[ "$sshok" = 1 ] || { echo "SSH_FAILED"; exit 4; }

scp -i "$K" \
  -o "ProxyCommand=colab ssh --proxy-mode --force -s $S -i $K" \
  -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=180 \
  /tmp/eval_adapter_upload.tar.gz root@colab:/content/eval_adapter_upload.tar.gz

cat > /tmp/colab_serve_eval_adapter.py <<'EOF'
import os, subprocess, time, urllib.request
subprocess.run(["pip", "install", "-q", "vllm"], check=True)
os.makedirs("/content/eval_adapter", exist_ok=True)
subprocess.run(["tar", "-xzf", "/content/eval_adapter_upload.tar.gz", "-C", "/content/eval_adapter"], check=True)
subprocess.run(["pkill", "-f", "vllm"], check=False)
time.sleep(2)
log = open("/content/vllm.log", "w")
cmd = [
    "vllm", "serve", "Qwen/Qwen3-14B",
    "--dtype", "bfloat16",
    "--served-model-name", "qwen3-14b-base",
    "--enable-lora", "--max-lora-rank", "32",
    "--lora-modules", "bloom-student=/content/eval_adapter",
    "--host", "127.0.0.1", "--port", "8000",
    "--kv-cache-dtype", "fp8",
    "--max-model-len", "32768",
    "--max-num-seqs", "1",
    "--gpu-memory-utilization", "0.94",
    "--enable-auto-tool-choice",
    "--tool-call-parser", "hermes",
    "--reasoning-parser", "qwen3",
]
p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
for i in range(400):
    if p.poll() is not None:
        raise SystemExit("VLLM_DIED: " + open("/content/vllm.log").read()[-2500:])
    try:
        urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=2)
        print("VLLM_READY", i * 3, flush=True)
        break
    except Exception:
        time.sleep(3)
else:
    raise SystemExit("VLLM_TIMEOUT: " + open("/content/vllm.log").read()[-1500:])
EOF
timeout 1200 colab exec -s "$S" -f /tmp/colab_serve_eval_adapter.py --timeout 1000

echo "=== [3/4] Open SSH tunnel $(date +%H:%M) ==="
tun=0
for i in 1 2 3 4; do
  ssh -v -N -L "127.0.0.1:${PORT}:127.0.0.1:8000" -i "$K" \
    -o "ProxyCommand=colab ssh --proxy-mode --force -s $S -i $K" \
    -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
    -o ServerAliveInterval=30 -o ConnectTimeout=180 root@colab > "$LOG_DIR/eval_tunnel.log" 2>&1 &
  TP=$!
  for j in $(seq 1 40); do
    grep -q 'Entering interactive session' "$LOG_DIR/eval_tunnel.log" && { tun=1; break 2; }
    kill -0 "$TP" 2>/dev/null || break
    sleep 3
  done
  kill "$TP" 2>/dev/null || true
  sleep 10
done
[ "$tun" = 1 ] || { echo "EVAL_TUNNEL_NEVER_UP"; exit 5; }

echo "=== [4/4] Run all 29 benchmark tasks $(date +%H:%M) ==="
cd "$BENCH"
idx=0
for t in tasks/evm/* tasks/solana/*; do
  [ -d "$t" ] || continue
  idx=$((idx + 1))
  cport=$((28900 + idx))
  aport=$((28720 + idx))
  echo "=== BENCH [$idx/29] $t $(date +%H:%M)"
  BENCH_OPENAI_BASE_URL="http://127.0.0.1:${PORT}/v1" \
  BENCH_OPENAI_MAX_TOKENS=4096 \
  BENCH_BLOOM_CHECKOUT=/home/code/bloom/worktrees/antigravity/bloom/bloom-053-pinned \
  BENCH_CEREMONY_PORT="$cport" \
  BENCH_ANVIL_HOST_PORT="$aport" \
  timeout 2400 .venv/bin/bench run --lane bloom --model bloom-operator --task "$t" --trials 1 2>&1 | tail -6 || true
done
echo "=== EVAL_ALL29_DONE $(date +%H:%M) ==="
