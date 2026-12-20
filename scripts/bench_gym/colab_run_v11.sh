#!/usr/bin/env bash
# Fast single-VM Colab pipeline for Qwen3-14B v11:
#   Stage 0: Reuse or allocate 80GB+/96GB Colab GPU (G4/H100)
#   Stage 1: Length-bucketed BF16 LoRA SFT (micro-batch=2, token-weighted, val-best) + fast scp sync
#   Stage 2: vLLM serve (--max-num-seqs 8, 32k ctx) + 4-worker parallel 29-task onchain-agent-bench eval
#
# Env toggles:
#   SESSION=bloom-qwen3-14b-v11     Colab session name
#   SKIP_SFT=1                      Skip SFT and upload existing SFT_RUN/adapter
#   SKIP_EVAL=1                     Skip 29-task eval
#   KEEP_SESSION=1                  Leave Colab VM alive on exit for immediate RL/re-eval
#   EVAL_WORKERS=4                  Parallel bench workers (default 4)
#   MICRO_BATCH=2                   SFT length-bucketed micro-batch size (default 2)
set -euo pipefail

S="${SESSION:-bloom-qwen3-14b-v11}"
K="${COLAB_SSH_KEY:-$HOME/.ssh/id_ed25519_colab}"
GYM="/home/code/bloom/worktrees/antigravity/bloom-grpo-gym/bloom-053/scripts/bench_gym"
BENCH="/home/code/bloom/worktrees/antigravity/onchain-agent-bench/local-operator-eval"
DATA="${DATA:-/data/bloom-operator-runs/syn-gym-v11/train_v11_clean.jsonl}"
SFT_RUN="${SFT_RUN:-/data/bloom-operator-runs/qwen3-14b-syn-v11}"
SKIP_SFT="${SKIP_SFT:-0}"
SKIP_SERVE="${SKIP_SERVE:-0}"
SKIP_EVAL="${SKIP_EVAL:-0}"
KEEP_SESSION="${KEEP_SESSION:-0}"
EVAL_WORKERS="${EVAL_WORKERS:-4}"
MICRO_BATCH="${MICRO_BATCH:-2}"
PORT="${EVAL_PORT:-8449}"
REMOTE_ADAPTER="${REMOTE_ADAPTER:-/content/runs/qwen3-14b-syn-v11/adapter}"

mkdir -p "$SFT_RUN"
TP=""
cleanup() {
  [ -n "$TP" ] && kill "$TP" 2>/dev/null || true
  if [ "$KEEP_SESSION" != "1" ]; then
    colab stop -s "$S" 2>&1 | tail -2 || true
  else
    echo "KEEP_SESSION=1: leaving Colab session '$S' running."
  fi
}
trap cleanup EXIT

echo "=== [Stage 0] Ensure 80GB+/96GB Colab GPU (G4/H100) session=$S $(date +%H:%M) ==="
if colab sessions 2>&1 | grep -q "$S"; then
  echo "REUSING existing session $S $(date +%H:%M)"
else
  ok=0
  ALLOC_ROUNDS="${ALLOC_ROUNDS:-100}"
  for i in $(seq 1 "$ALLOC_ROUNDS"); do
    for g in G4 H100 A100; do
      colab new -s "$S" --gpu "$g" >> "$SFT_RUN/alloc.log" 2>&1 || true
      if colab sessions 2>&1 | grep -q "$S"; then
        echo "ALLOCATED $g $(date +%H:%M)"
        ok=1
        break 2
      fi
    done
    sleep 45
  done
  [ "$ok" = 1 ] || { echo "NO_CAPACITY"; exit 1; }
fi

ensure_ssh() {
  local sshok=0
  for i in 1 2 3 4 5; do
    timeout 120 colab ssh --force -s "$S" -i "$K" -- 'echo SSH_OK' 2>&1 | grep -q SSH_OK && { sshok=1; break; }
    sleep 10
  done
  [ "$sshok" = 1 ] || { echo "SSH_FAILED"; return 1; }
}

if [ "$SKIP_SFT" = "2" ]; then
  echo "=== [Stage 1] SKIP_SFT=2: adapter already on Colab $(date +%H:%M) ==="
elif [ "$SKIP_SFT" = "1" ] && [ -f "$SFT_RUN/adapter/adapter_model.safetensors" ]; then
  echo "=== [Stage 1] SKIP_SFT=1: uploading existing adapter via scp $(date +%H:%M) ==="
  ensure_ssh
  tar -C "$SFT_RUN" -czf /tmp/sft_v11_upload.tar.gz adapter
  scp -i "$K" \
    -o "ProxyCommand=colab ssh --proxy-mode --force -s $S -i $K" \
    -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
    -o ConnectTimeout=180 \
    /tmp/sft_v11_upload.tar.gz root@colab:/content/sft_v11_upload.tar.gz
  cat > /tmp/colab_unpack_v11.py <<EOF
import os, subprocess
subprocess.run(["pip", "install", "-q", "peft", "accelerate", "transformers>=4.51.0", "vllm"], check=True)
os.makedirs("/content/runs/qwen3-14b-syn-v11", exist_ok=True)
subprocess.run(["tar", "-xzf", "/content/sft_v11_upload.tar.gz", "-C", "/content/runs/qwen3-14b-syn-v11"], check=True)
print("SFT_V11_UPLOADED", flush=True)
EOF
  timeout 600 colab exec -s "$S" -f /tmp/colab_unpack_v11.py --timeout 540
else
  echo "=== [Stage 1] Fast length-bucketed BF16 LoRA SFT v11 (mb=$MICRO_BATCH, lr=5e-5, 2ep) $(date +%H:%M) ==="
  colab upload -s "$S" "$GYM/train_qwen3_bf16.py" /content/train_qwen3_bf16.py
  colab upload -s "$S" "$DATA" /content/train_v11_clean.jsonl

  cat > /tmp/colab_launch_sft_v11.py <<EOF
import os, subprocess, time
from pathlib import Path
subprocess.run(["pkill", "-f", "vllm"], check=False)
subprocess.run(["pkill", "-f", "rl_server.py"], check=False)
time.sleep(3)
subprocess.run(["pip", "install", "-q", "peft", "accelerate", "transformers>=4.51.0", "vllm"], check=True)
os.makedirs("/content/runs/qwen3-14b-syn-v11", exist_ok=True)
for f in ["/content/TRAIN_DONE", "/content/TRAIN_FAILED", "/content/train.log"]:
    if Path(f).exists():
        Path(f).unlink()
script = """#!/usr/bin/env bash
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python3 /content/train_qwen3_bf16.py \\\\
  --model Qwen/Qwen3-14B \\\\
  --data /content/train_v11_clean.jsonl \\\\
  --out /content/runs/qwen3-14b-syn-v11 \\\\
  --epochs 2 --lr 5e-5 --grad-accum 16 --micro-batch ${MICRO_BATCH} --lora-r 32 --lora-alpha 64 --max-len ${MAX_LEN:-12288} --val-frac 0.05 \\\\
  > /content/train.log 2>&1
tar -C /content/runs/qwen3-14b-syn-v11 -czf /content/adapter.tar.gz adapter train.json
echo DONE > /content/TRAIN_DONE
"""
open("/content/run_sft.sh", "w").write(script)
os.chmod("/content/run_sft.sh", 0o755)
subprocess.Popen(
    ["bash", "-c", "/content/run_sft.sh || echo FAILED > /content/TRAIN_FAILED"],
    start_new_session=True,
)
print("SFT_V11_LAUNCHED", flush=True)
EOF
  timeout 1200 colab exec -s "$S" -f /tmp/colab_launch_sft_v11.py --timeout 900

  while true; do
    out=$(timeout 120 colab exec -s "$S" -f "$GYM/colab_poll_train.py" --timeout 90 2>&1 || true)
    status=$(echo "$out" | { grep "STATUS:" || true; } | tail -1 || true)
    echo "$(date +%H:%M) $status"
    if echo "$status" | grep -q "STATUS:DONE"; then break; fi
    if echo "$status" | grep -q "STATUS:FAILED"; then echo "$out" | tail -40; exit 2; fi
    sleep 45
  done

  echo "=== Downloading SFT v11 adapter via scp $(date +%H:%M) ==="
  ensure_ssh
  scp -i "$K" \
    -o "ProxyCommand=colab ssh --proxy-mode --force -s $S -i $K" \
    -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
    -o ConnectTimeout=180 \
    root@colab:/content/adapter.tar.gz "$SFT_RUN/adapter.tar.gz"
  tar -xzf "$SFT_RUN/adapter.tar.gz" -C "$SFT_RUN"
  cat "$SFT_RUN/train.json"
fi

if [ "$SKIP_EVAL" = "1" ]; then
  echo "=== SKIP_EVAL=1: done $(date +%H:%M) ==="
  exit 0
fi

if [ "$SKIP_SERVE" != "1" ]; then
  echo "=== [Stage 2] Serve adapter in vLLM & run 29 tasks ($EVAL_WORKERS parallel workers) $(date +%H:%M) ==="
  cat > /tmp/colab_serve_v11.py <<EOF
import subprocess, time, urllib.request
subprocess.run(["pkill", "-f", "rl_server.py"], check=False)
subprocess.run(["pkill", "-f", "vllm"], check=False)
time.sleep(3)
vram_mb = int(subprocess.check_output(
    ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], text=True
).strip().splitlines()[0])
max_len = "32768" if vram_mb >= 70000 else "24576"
max_seqs = "8" if vram_mb >= 70000 else "4"
print(f"[eval] VRAM={vram_mb}MiB -> max_model_len={max_len}, max_num_seqs={max_seqs}", flush=True)
log = open("/content/vllm.log", "w")
cmd = [
    "vllm", "serve", "Qwen/Qwen3-14B",
    "--dtype", "bfloat16",
    "--served-model-name", "qwen3-14b-base",
    "--enable-lora", "--max-lora-rank", "32",
    "--lora-modules", "bloom-student=${REMOTE_ADAPTER}",
    "--host", "127.0.0.1", "--port", "8000",
    "--kv-cache-dtype", "fp8",
    "--max-model-len", max_len,
    "--max-num-seqs", max_seqs,
    "--gpu-memory-utilization", "0.92",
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
  timeout 1200 colab exec -s "$S" -f /tmp/colab_serve_v11.py --timeout 900
else
  echo "=== [Stage 2] SKIP_SERVE=1: reusing live vLLM on :8000 ($EVAL_WORKERS parallel workers) $(date +%H:%M) ==="
fi

ensure_ssh
tun=0
for i in 1 2 3 4; do
  ssh -v -N -L "127.0.0.1:${PORT}:127.0.0.1:8000" -i "$K" \
    -o "ProxyCommand=colab ssh --proxy-mode --force -s $S -i $K" \
    -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
    -o ServerAliveInterval=30 -o ConnectTimeout=180 root@colab > "$SFT_RUN/eval_tunnel.log" 2>&1 &
  TP=$!
  for j in $(seq 1 40); do
    grep -q 'Entering interactive session' "$SFT_RUN/eval_tunnel.log" && { tun=1; break 2; }
    kill -0 "$TP" 2>/dev/null || break
    sleep 3
  done
  kill "$TP" 2>/dev/null || true
  sleep 10
done
[ "$tun" = 1 ] || { echo "EVAL_TUNNEL_NEVER_UP"; exit 5; }

# Run all 29 tasks with EVAL_WORKERS parallel workers (each gets unique ceremony + anvil ports)
cd "$BENCH"
mkdir -p "$SFT_RUN/eval_logs"
run_one() {
  local idx="$1" t="$2"
  local cport=$((28900 + idx))
  local aport=$((28720 + idx))
  local safe
  safe=$(echo "$t" | tr '/' '_')
  echo "=== START [$idx/29] $t (cport=$cport aport=$aport) $(date +%H:%M)"
  BENCH_OPENAI_BASE_URL="http://127.0.0.1:${PORT}/v1" \
  BENCH_OPENAI_MAX_TOKENS=4096 \
  BENCH_OPENAI_TEMPERATURE=0.6 \
  BENCH_OPENAI_TOP_P=0.95 \
  BENCH_BLOOM_CHECKOUT=/home/code/bloom/worktrees/antigravity/bloom/bloom-053-pinned \
  BENCH_CEREMONY_PORT="$cport" \
  BENCH_ANVIL_HOST_PORT="$aport" \
  timeout 1800 .venv/bin/bench run --lane bloom --model bloom-operator --task "$t" --trials 1 \
    > "$SFT_RUN/eval_logs/${idx}_${safe}.log" 2>&1 || true
  echo "=== DONE  [$idx/29] $t $(date +%H:%M) | $(tail -n 2 "$SFT_RUN/eval_logs/${idx}_${safe}.log" | tr '\n' ' ')"
}

idx=0
pids=()
for t in tasks/evm/* tasks/solana/*; do
  [ -d "$t" ] || continue
  idx=$((idx + 1))
  run_one "$idx" "$t" &
  pids+=($!)
  # Stagger first wave slightly to avoid cold Petal-cache provisioning races
  [ "$idx" -le "$EVAL_WORKERS" ] && sleep 8
  while [ "$(jobs -rp | wc -l)" -ge "$EVAL_WORKERS" ]; do
    sleep 2
  done
done
for pid in "${pids[@]}"; do
  wait "$pid" || true
done
echo "=== V11_ALL29_DONE $(date +%H:%M) ==="
