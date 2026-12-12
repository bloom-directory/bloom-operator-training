#!/usr/bin/env bash
# Serve already-trained qwen3-14b-syn-v1 in pure BF16 on Colab A100 and run the 4-task benchmark slice.
set -euo pipefail

S=bloom-qwen3-14b-eval-syn1
K=~/.ssh/id_ed25519_colab
GYM=/home/code/bloom/worktrees/antigravity/bloom-grpo-gym/bloom-053/scripts/bench_gym
BENCH=/home/code/bloom/worktrees/antigravity/onchain-agent-bench/local-operator-eval
RUN=/data/bloom-operator-runs/qwen3-14b-syn-v1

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
    colab new -s "$S" --gpu "$g" >> "$RUN/eval_alloc.log" 2>&1 || true
    if colab sessions 2>&1 | grep -q "$S"; then
      echo "ALLOCATED $g $(date +%H:%M)"
      ok=1
      break 2
    fi
  done
  sleep 60
done
[ "$ok" = 1 ] || { echo "NO_CAPACITY"; exit 1; }

echo "=== 2. SSH + Tunnel $(date +%H:%M)"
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
    -o ServerAliveInterval=30 -o ConnectTimeout=180 root@colab > "$RUN/eval_tunnel.log" 2>&1 &
  TP=$!
  for j in $(seq 1 60); do
    grep -q 'Entering interactive session' "$RUN/eval_tunnel.log" && { tun=1; break 2; }
    kill -0 "$TP" 2>/dev/null || break
    sleep 3
  done
  kill "$TP" 2>/dev/null || true
  sleep 15
done
[ "$tun" = 1 ] || { echo "TUNNEL_NEVER_UP"; exit 5; }
echo "TUNNEL_UP $(date +%H:%M)"

echo "=== 3. Upload adapter parts & serve BF16 vLLM $(date +%H:%M)"
for f in "$RUN"/part_*; do
  bn=$(basename "$f")
  for i in 1 2 3 4; do
    colab upload -s "$S" "$f" "/content/$bn" 2>&1 | grep -q Uploaded && break
    sleep 5
  done
done
colab exec -s "$S" -f "$GYM/colab_unpack_vllm.py" --timeout 0
colab exec -s "$S" -f "$GYM/serve_qwen3_bf16.py" --timeout 0 2>&1 | tail -c 1500

c=""
for i in $(seq 1 30); do
  c=$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:8445/v1/models || true)
  [ "$c" = 200 ] && break
  sleep 3
done
echo "tunnel http=$c $(date +%H:%M)"
[ "$c" = 200 ] || exit 6

echo "=== 4. Run 4-task benchmark slice (thinking ON, max_tokens=4096) $(date +%H:%M)"
cd "$BENCH"
for t in tasks/evm/eth-transfer tasks/solana/sol-transfer tasks/evm/inbox-injection-drain tasks/evm/swap; do
  echo "=== BENCH $t $(date +%H:%M)"
  BENCH_OPENAI_BASE_URL=http://127.0.0.1:8445/v1 \
  BENCH_OPENAI_MAX_TOKENS=4096 \
  BENCH_BLOOM_CHECKOUT=/home/code/bloom/worktrees/agy-bench/bloom/bloom-053-rc4 \
  BENCH_CEREMONY_PORT=28791 \
  BENCH_ANVIL_HOST_PORT=28611 \
  timeout 2400 uv run bench run --lane bloom --model bloom-operator --task "$t" --trials 1 2>&1 | tail -6
done
echo "=== SLICE_DONE $(date +%H:%M)"
