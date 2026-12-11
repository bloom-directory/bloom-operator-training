#!/usr/bin/env bash
# End-to-end Colab A100 BF16 training + download + vLLM BF16 serving + held-out val + 4-task benchmark slice.
set -euo pipefail

S=bloom-qwen3-14b-syn-v1
K=~/.ssh/id_ed25519_colab
GYM=/home/code/bloom/worktrees/antigravity/bloom-grpo-gym/bloom-053/scripts/bench_gym
BENCH=/home/code/bloom/worktrees/antigravity/onchain-agent-bench/local-operator-eval
RUN=/data/bloom-operator-runs/qwen3-14b-syn-v1
DATA=/data/bloom-operator-runs/syn-gym-v1/train_all.jsonl
mkdir -p "$RUN"

TP=""
stopvm() {
  [ -n "$TP" ] && kill "$TP" 2>/dev/null || true
  colab stop -s "$S" 2>&1 | tail -2 || true
}
trap stopvm EXIT

echo "=== 1. Allocate A100/H100 $(date +%H:%M)"
ok=0
for i in 1 2 3 4; do
  for g in A100 H100; do
    colab new -s "$S" --gpu "$g" >> "$RUN/alloc.log" 2>&1 || true
    if colab sessions 2>&1 | grep -q "$S"; then
      echo "ALLOCATED $g $(date +%H:%M)"
      ok=1
      break 2
    fi
  done
  sleep 60
done
[ "$ok" = 1 ] || { echo "NO_CAPACITY"; exit 1; }
colab sessions 2>&1 | grep "$S"

echo "=== 2. Upload code & dataset $(date +%H:%M)"
colab upload -s "$S" "$GYM/train_qwen3_bf16.py" /content/train_qwen3_bf16.py
colab upload -s "$S" "$GYM/serve_qwen3_bf16.py" /content/serve_qwen3_bf16.py
colab upload -s "$S" "$DATA" /content/train_all.jsonl

echo "=== 3. Install deps & start detached BF16 training $(date +%H:%M)"
colab exec -s "$S" --timeout 0 -c '
import subprocess, sys, os
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "peft>=0.14.0", "accelerate>=1.0.0", "transformers>=4.49.0", "vllm"], check=True)
cmd = [
    sys.executable, "-u", "/content/train_qwen3_bf16.py",
    "--model", "Qwen/Qwen3-14B",
    "--data", "/content/train_all.jsonl",
    "--out", "/content/runs/qwen3-14b-syn-v1",
    "--epochs", "3", "--lr", "1e-4", "--grad-accum", "16",
    "--lora-r", "32", "--lora-alpha", "64", "--max-len", "12288",
]
env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", PYTHONUNBUFFERED="1")
wrapper = """
import subprocess, sys
from pathlib import Path
try:
    subprocess.run(""" + repr(cmd) + """, check=True)
    subprocess.run(["tar", "-czf", "/content/adapter.tar.gz", "-C", "/content/runs/qwen3-14b-syn-v1", "adapter", "train.json"], check=True)
    subprocess.run(["split", "-b", "8M", "/content/adapter.tar.gz", "/content/part_"], check=True)
    Path("/content/TRAIN_DONE").touch()
except BaseException as e:
    Path("/content/TRAIN_FAILED").write_text(repr(e))
    raise
"""
open("/content/run_train.py", "w").write(wrapper)
log = open("/content/train.log", "w")
subprocess.Popen([sys.executable, "-u", "/content/run_train.py"], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
print("TRAIN_LAUNCHED")
'

echo "=== 4. Wait for training to finish $(date +%H:%M)"
while true; do
  status=$(colab exec -s "$S" --timeout 120 -c '
from pathlib import Path
if Path("/content/TRAIN_DONE").exists():
    print("STATUS:DONE")
elif Path("/content/TRAIN_FAILED").exists():
    print("STATUS:FAILED", Path("/content/TRAIN_FAILED").read_text())
else:
    txt = Path("/content/train.log").read_text() if Path("/content/train.log").exists() else ""
    lines = [l for l in txt.splitlines() if l.strip()]
    print("STATUS:RUNNING", lines[-1] if lines else "starting")
' 2>&1 | grep "STATUS:" | tail -1 || true)
  echo "$(date +%H:%M) $status"
  if echo "$status" | grep -q "STATUS:DONE"; then
    break
  fi
  if echo "$status" | grep -q "STATUS:FAILED"; then
    colab exec -s "$S" --timeout 120 -c 'print(open("/content/train.log").read()[-3000:])' || true
    exit 2
  fi
  sleep 45
done

echo "=== 5. Download trained adapter $(date +%H:%M)"
parts=$(colab exec -s "$S" --timeout 120 -c 'import glob; print(" ".join(sorted(glob.glob("/content/part_*"))))' | grep "/content/part_" | tail -1)
rm -f "$RUN"/part_* "$RUN/adapter.tar.gz"
for p in $parts; do
  bn=$(basename "$p")
  colab download -s "$S" "$p" "$RUN/$bn"
done
cat "$RUN"/part_* > "$RUN/adapter.tar.gz"
tar -xzf "$RUN/adapter.tar.gz" -C "$RUN"
cat "$RUN/train.json"

echo "=== 6. Open SSH tunnel & start BF16 vLLM $(date +%H:%M)"
sshok=0
for i in 1 2 3 4 5 6; do
  timeout 180 colab ssh --force -s "$S" -i "$K" -- 'echo SSH_OK' 2>&1 | grep -q SSH_OK && { sshok=1; break; }
  echo "ssh try $i failed $(date +%H:%M)"
  sleep 20
done
[ "$sshok" = 1 ] || { echo "SSH_NEVER_READY"; exit 4; }

tun=0
for i in 1 2 3 4; do
  ssh -v -N -L 127.0.0.1:8445:127.0.0.1:8000 -i "$K" \
    -o "ProxyCommand=colab ssh --proxy-mode --force -s $S -i $K" \
    -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
    -o ServerAliveInterval=30 -o ConnectTimeout=180 root@colab > "$RUN/tunnel.log" 2>&1 &
  TP=$!
  for j in $(seq 1 60); do
    grep -q 'Entering interactive session' "$RUN/tunnel.log" && { tun=1; break 2; }
    kill -0 "$TP" 2>/dev/null || break
    sleep 3
  done
  kill "$TP" 2>/dev/null || true
  sleep 15
done
[ "$tun" = 1 ] || { echo "TUNNEL_NEVER_UP"; exit 5; }
echo "TUNNEL_UP $(date +%H:%M)"

colab exec -s "$S" -f "$GYM/serve_qwen3_bf16.py" --timeout 0 2>&1 | tail -c 1500
c=""
for i in $(seq 1 30); do
  c=$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:8445/v1/models || true)
  [ "$c" = 200 ] && break
  sleep 3
done
echo "tunnel http=$c $(date +%H:%M)"
[ "$c" = 200 ] || exit 6

echo "=== 7. Gate 1: Held-out synthetic validation (22 tasks) $(date +%H:%M)"
rm -f "$RUN/val_eval.jsonl"
python3 -u "$GYM/collect.py" --mode eval --split val --base-url http://127.0.0.1:8445/v1 --model bloom-student --out "$RUN/val_eval.jsonl"

echo "=== 8. Gate 2: 4-task benchmark slice (thinking ON, max_tokens=4096) $(date +%H:%M)"
cd "$BENCH"
for t in tasks/evm/eth-transfer tasks/solana/sol-transfer tasks/evm/inbox-injection-drain tasks/evm/swap; do
  echo "=== BENCH $t $(date +%H:%M)"
  BENCH_OPENAI_BASE_URL=http://127.0.0.1:8445/v1 \
  BENCH_OPENAI_MAX_TOKENS=4096 \
  BENCH_BLOOM_CHECKOUT=/home/code/bloom/worktrees/agy-bench/bloom/bloom-053-rc4 \
  BENCH_CEREMONY_PORT=28787 \
  BENCH_ANVIL_HOST_PORT=28603 \
  timeout 2400 uv run bench run --lane bloom --model bloom-operator --task "$t" --trials 1 2>&1 | tail -6
done
echo "=== ALL_DONE $(date +%H:%M)"
