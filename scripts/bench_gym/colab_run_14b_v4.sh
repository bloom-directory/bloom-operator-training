#!/usr/bin/env bash
# Qwen3-14B v4 (pure BF16, all 24 families, rebalanced traps, quote-free ENDJSON) on A100:
# Train + download + 31-task held-out validation.
set -euo pipefail

S=bloom-qwen3-14b-syn-v4
K=~/.ssh/id_ed25519_colab
GYM=/home/code/bloom/worktrees/antigravity/bloom-grpo-gym/bloom-053/scripts/bench_gym
RUN=/data/bloom-operator-runs/qwen3-14b-syn-v4
DATA=/data/bloom-operator-runs/syn-gym-v4/train_v4.jsonl
mkdir -p "$RUN"

TP=""
stopvm() {
  [ -n "$TP" ] && kill "$TP" 2>/dev/null || true
  colab stop -s "$S" 2>&1 | tail -2 || true
}
trap stopvm EXIT

echo "=== 1. Allocate A100/G4/H100 $(date +%H:%M)"
ok=0
for i in 1 2 3 4 5 6 7 8; do
  for g in A100 G4 H100; do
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

echo "=== 2. Upload code & dataset $(date +%H:%M)"
colab upload -s "$S" "$GYM/train_qwen3_bf16.py" /content/train_qwen3_bf16.py
colab upload -s "$S" "$GYM/serve_qwen3_14b_v4.py" /content/serve_qwen3_14b_v4.py
colab upload -s "$S" "$DATA" /content/train_v4.jsonl

echo "=== 3. Install deps & start detached BF16 Qwen3-14B v4 training $(date +%H:%M)"
colab exec -s "$S" -f "$GYM/colab_launch_14b_v4.py" --timeout 0

echo "=== 4. Wait for training to finish $(date +%H:%M)"
while true; do
  out=$(timeout 120 colab exec -s "$S" -f "$GYM/colab_poll_train.py" --timeout 90 2>&1 || true)
  status=$(echo "$out" | grep "STATUS:" | tail -1 || true)
  echo "$(date +%H:%M) $status"
  if echo "$status" | grep -q "STATUS:DONE"; then
    break
  fi
  if echo "$status" | grep -q "STATUS:FAILED"; then
    echo "$out" | tail -40
    exit 2
  fi
  sleep 45
done

echo "=== 5. Download trained adapter $(date +%H:%M)"
parts=$(timeout 120 colab exec -s "$S" -f "$GYM/colab_list_parts.py" --timeout 90 2>&1 | grep "^PARTS:" | tail -1 | sed 's/^PARTS://')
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

colab exec -s "$S" -f "$GYM/serve_qwen3_14b_v4.py" --timeout 0 2>&1 | tail -c 1500
c=""
for i in $(seq 1 30); do
  c=$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:8445/v1/models || true)
  [ "$c" = 200 ] && break
  sleep 3
done
echo "tunnel http=$c $(date +%H:%M)"
[ "$c" = 200 ] || exit 6

echo "=== 7. Gate 1: Full 31-task held-out synthetic validation $(date +%H:%M)"
rm -f "$RUN/val_eval.jsonl"
python3 -u "$GYM/collect.py" --mode eval --split val --base-url http://127.0.0.1:8445/v1 --model bloom-student --out "$RUN/val_eval.jsonl"
echo "=== V4_TRAIN_VAL_DONE $(date +%H:%M)"
