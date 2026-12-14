#!/usr/bin/env bash
# Unified single-VM Colab pipeline for Qwen3-14B v8:
#   Stage 1: BF16 LoRA SFT on train_v8.jsonl (237 verified real-Bloom tasks, 2 epochs, compacted 16k)
#   Stage 2: 4-worker batched GRPO RL against real Bloom 0.5.3 (40 steps, frozen SFT 'ref' anchor)
#   Stage 3: Full 29-task official onchain-agent-bench evaluation via vLLM (32k context)
# Automatically stops the Colab VM on exit. NOTE: Do not run without explicit user approval.
set -euo pipefail

S="bloom-qwen3-14b-v8-rl"
K="${COLAB_SSH_KEY:-$HOME/.ssh/id_ed25519_colab}"
GYM="/home/code/bloom/worktrees/antigravity/bloom-grpo-gym/bloom-053/scripts/bench_gym"
BENCH="/home/code/bloom/worktrees/antigravity/onchain-agent-bench/local-operator-eval"
DATA="/data/bloom-operator-runs/syn-gym-v8/train_v8.jsonl"
SFT_RUN="/data/bloom-operator-runs/qwen3-14b-syn-v8"
RL_RUN="/data/bloom-operator-runs/qwen3-14b-rl-v1"
RL_STEPS="${1:-40}"
SKIP_SFT="${SKIP_SFT:-0}"
PORT=8445

mkdir -p "$SFT_RUN" "$RL_RUN"

TP=""
stopvm() {
  [ -n "$TP" ] && kill "$TP" 2>/dev/null || true
  colab stop -s "$S" 2>&1 | tail -2 || true
}
trap stopvm EXIT

echo "=== [Stage 0] Allocate one Colab 80GB GPU (H100/A100) $(date +%H:%M) ==="
ok=0
for i in 1 2 3 4 5 6 7 8; do
  for g in H100 A100; do
    extra=()
    [ "$g" = "A100" ] && extra=(--high-mem)
    colab new -s "$S" --gpu "$g" "${extra[@]}" >> "$SFT_RUN/alloc.log" 2>&1 || true
    if colab sessions 2>&1 | grep -q "$S"; then
      echo "ALLOCATED $g $(date +%H:%M)"
      ok=1
      break 2
    fi
  done
  sleep 60
done
[ "$ok" = 1 ] || { echo "NO_CAPACITY"; exit 1; }

vram_mb=$(timeout 120 colab exec -s "$S" -c 'import subprocess; print(subprocess.check_output(["nvidia-smi","--query-gpu=memory.total","--format=csv,noheader,nounits"],text=True).strip().splitlines()[0])' --timeout 90 2>&1 | grep -Eo '[0-9]{4,6}' | tail -1 || echo 80000)
echo "GPU VRAM: ${vram_mb} MiB"
if [ "${vram_mb:-80000}" -lt 60000 ]; then
  export RL_WORKERS=2
  echo "VRAM < 60GB -> setting RL_WORKERS=2 to avoid OOM"
fi

if [ "$SKIP_SFT" = "1" ] && [ -f "$SFT_RUN/adapter/adapter_model.safetensors" ]; then
  echo "=== [Stage 1] SKIP_SFT=1: uploading existing local v8 SFT adapter $(date +%H:%M) ==="
  tar -C "$SFT_RUN" -czf /tmp/sft_v8_upload.tar.gz adapter
  colab upload -s "$S" /tmp/sft_v8_upload.tar.gz /content/sft_v8_upload.tar.gz
  timeout 600 colab exec -s "$S" -c 'import os, subprocess; subprocess.run(["pip","install","-q","peft","accelerate","transformers>=4.51.0","vllm"],check=True); os.makedirs("/content/runs/qwen3-14b-syn-v8",exist_ok=True); subprocess.run(["tar","-xzf","/content/sft_v8_upload.tar.gz","-C","/content/runs/qwen3-14b-syn-v8"],check=True); print("SFT_UPLOADED")' --timeout 540
else
  echo "=== [Stage 1] BF16 LoRA SFT v8 (237 verified trajectories, 2 epochs) $(date +%H:%M) ==="
  colab upload -s "$S" "$GYM/train_qwen3_bf16.py" /content/train_qwen3_bf16.py
  colab upload -s "$S" "$DATA" /content/train_v8.jsonl

  cat > /tmp/colab_launch_sft_v8.py <<'EOF'
import os, subprocess
subprocess.run(["pip", "install", "-q", "peft", "accelerate", "transformers>=4.51.0", "vllm"], check=True)
os.makedirs("/content/runs/qwen3-14b-syn-v8", exist_ok=True)
script = """#!/usr/bin/env bash
set -euo pipefail
python3 /content/train_qwen3_bf16.py \\
  --model Qwen/Qwen3-14B \\
  --data /content/train_v8.jsonl \\
  --out /content/runs/qwen3-14b-syn-v8 \\
  --epochs 2 --lr 1e-4 --grad-accum 16 --lora-r 32 --lora-alpha 64 --max-len 16384 \\
  > /content/sft_train.log 2>&1
tar -C /content/runs/qwen3-14b-syn-v8 -czf /content/adapter.tar.gz adapter train.json
split -b 8M /content/adapter.tar.gz /content/part_
echo DONE > /content/train_status.txt
"""
open("/content/run_sft.sh", "w").write(script)
os.chmod("/content/run_sft.sh", 0o755)
open("/content/train_status.txt", "w").write("RUNNING\n")
subprocess.Popen(
    ["bash", "-c", "/content/run_sft.sh || echo FAILED > /content/train_status.txt"],
    start_new_session=True,
)
print("SFT_LAUNCHED", flush=True)
EOF
  timeout 900 colab exec -s "$S" -f /tmp/colab_launch_sft_v8.py --timeout 600

  while true; do
    out=$(timeout 120 colab exec -s "$S" -f "$GYM/colab_poll_train.py" --timeout 90 2>&1 || true)
    status=$(echo "$out" | grep "STATUS:" | tail -1 || true)
    echo "$(date +%H:%M) $status"
    if echo "$status" | grep -q "STATUS:DONE"; then break; fi
    if echo "$status" | grep -q "STATUS:FAILED"; then echo "$out" | tail -40; exit 2; fi
    sleep 45
  done

  # Download SFT adapter backup (chunked)
  parts=$(timeout 120 colab exec -s "$S" -f "$GYM/colab_list_parts.py" --timeout 90 2>&1 | grep "^PARTS:" | tail -1 | sed 's/^PARTS://')
  rm -f "$SFT_RUN"/part_* "$SFT_RUN/adapter.tar.gz"
  for p in $parts; do
    bn=$(basename "$p")
    for try in 1 2 3; do
      timeout 120 colab download -s "$S" "$p" "$SFT_RUN/$bn" && break
      sleep 5
    done
  done
  cat "$SFT_RUN"/part_* > "$SFT_RUN/adapter.tar.gz"
  tar -xzf "$SFT_RUN/adapter.tar.gz" -C "$SFT_RUN"
  cat "$SFT_RUN/train.json"
fi

echo "=== [Stage 2] 4-worker Batched GRPO RL ($RL_STEPS steps) $(date +%H:%M) ==="
bash "$GYM/colab_run_rl.sh" "$S" "/content/runs/qwen3-14b-syn-v8/adapter" "$RL_RUN" "$RL_STEPS" "Qwen/Qwen3-14B"

echo "=== [Stage 3] Serve RL adapter in vLLM (32k) & run all 29 benchmark tasks $(date +%H:%M) ==="
cat > /tmp/colab_serve_rl_v1.py <<'EOF'
import subprocess, time, urllib.request
subprocess.run(["pkill", "-f", "rl_server.py"], check=False)
subprocess.run(["pkill", "-f", "vllm"], check=False)
time.sleep(3)
log = open("/content/vllm.log", "w")
cmd = [
    "vllm", "serve", "Qwen/Qwen3-14B",
    "--dtype", "bfloat16",
    "--served-model-name", "qwen3-14b-base",
    "--enable-lora", "--max-lora-rank", "32",
    "--lora-modules", "bloom-student=/content/rl_out/adapter",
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
timeout 900 colab exec -s "$S" -f /tmp/colab_serve_rl_v1.py --timeout 600

tun=0
for i in 1 2 3 4; do
  ssh -v -N -L "127.0.0.1:${PORT}:127.0.0.1:8000" -i "$K" \
    -o "ProxyCommand=colab ssh --proxy-mode --force -s $S -i $K" \
    -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
    -o ServerAliveInterval=30 -o ConnectTimeout=180 root@colab > "$RL_RUN/eval_tunnel.log" 2>&1 &
  TP=$!
  for j in $(seq 1 40); do
    grep -q 'Entering interactive session' "$RL_RUN/eval_tunnel.log" && { tun=1; break 2; }
    kill -0 "$TP" 2>/dev/null || break
    sleep 3
  done
  kill "$TP" 2>/dev/null || true
  sleep 10
done
[ "$tun" = 1 ] || { echo "EVAL_TUNNEL_NEVER_UP"; exit 5; }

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
echo "=== V8_RL_ALL29_DONE $(date +%H:%M) ==="
