#!/usr/bin/env bash
# Qwen3-14B v5 (pure BF16, all 26 families, single-quote-free cast/ENDJSON) on G4/A100:
# Train + download + stop VM cleanly (ready for fresh-VM full 29-task benchmark run).
set -euo pipefail

S=bloom-qwen3-14b-syn-v5
GYM=/home/code/bloom/worktrees/antigravity/bloom-grpo-gym/bloom-053/scripts/bench_gym
RUN=/data/bloom-operator-runs/qwen3-14b-syn-v5
DATA=/data/bloom-operator-runs/syn-gym-v5/train_v5.jsonl
mkdir -p "$RUN"

stopvm() {
  colab stop -s "$S" 2>&1 | tail -2 || true
}
trap stopvm EXIT

echo "=== 1. Allocate G4/A100/H100 $(date +%H:%M)"
ok=0
for i in 1 2 3 4 5 6 7 8; do
  for g in G4 A100 H100; do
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
colab upload -s "$S" "$DATA" /content/train_v5.jsonl

echo "=== 3. Install deps & start detached BF16 Qwen3-14B v5 training $(date +%H:%M)"
timeout 900 colab exec -s "$S" -f "$GYM/colab_launch_14b_v5.py" --timeout 600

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
  for try in 1 2 3; do
    timeout 120 colab download -s "$S" "$p" "$RUN/$bn" && break
    sleep 5
  done
done
cat "$RUN"/part_* > "$RUN/adapter.tar.gz"
tar -xzf "$RUN/adapter.tar.gz" -C "$RUN"
cat "$RUN/train.json"
echo "=== V5_TRAIN_DONE $(date +%H:%M)"
