#!/usr/bin/env bash
# Fresh Colab G4/A100 VM: serve qwen3-14b-syn-v7 at 32k context and run ALL 29 Bloom benchmark tasks
# using the fixed openai_agent.py (Hermes fallback recovery + sliding-window compaction + 600s timeout).
set -euo pipefail

S=bloom-qwen3-14b-all29-v7
K=~/.ssh/id_ed25519_colab
GYM=/home/code/bloom/worktrees/antigravity/bloom-grpo-gym/bloom-053/scripts/bench_gym
BENCH=/home/code/bloom/worktrees/antigravity/onchain-agent-bench/local-operator-eval
RUN=/data/bloom-operator-runs/qwen3-14b-syn-v7

TP=""
stopvm() {
  [ -n "$TP" ] && kill "$TP" 2>/dev/null || true
  colab stop -s "$S" 2>&1 | tail -2 || true
}
trap stopvm EXIT

echo "=== 1. Allocate G4/A100/H100 $(date +%H:%M)"
ok=0
for i in 1 2 3 4 5 6 7 8; do
  for g in G4 A100 H100; do
    colab new -s "$S" --gpu "$g" >> "$RUN/all29_alloc.log" 2>&1 || true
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
    -o ServerAliveInterval=30 -o ConnectTimeout=180 root@colab > "$RUN/all29_tunnel.log" 2>&1 &
  TP=$!
  for j in $(seq 1 60); do
    grep -q 'Entering interactive session' "$RUN/all29_tunnel.log" && { tun=1; break 2; }
    kill -0 "$TP" 2>/dev/null || break
    sleep 3
  done
  kill "$TP" 2>/dev/null || true
  sleep 15
done
[ "$tun" = 1 ] || { echo "TUNNEL_NEVER_UP"; exit 5; }
echo "TUNNEL_UP $(date +%H:%M)"

echo "=== 3. Upload qwen3-14b-syn-v7 adapter & serve BF16 vLLM at 32k context $(date +%H:%M)"
for f in "$RUN"/part_*; do
  bn=$(basename "$f")
  for i in 1 2 3 4; do
    timeout 120 colab upload -s "$S" "$f" "/content/$bn" 2>&1 | grep -q Uploaded && break
    sleep 5
  done
done
timeout 900 colab exec -s "$S" -f "$GYM/colab_unpack_v7.py" --timeout 600
timeout 900 colab exec -s "$S" -f "$GYM/serve_qwen3_14b_v7.py" --timeout 600 2>&1 | tail -c 1500

c=""
for i in $(seq 1 30); do
  c=$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:8445/v1/models || true)
  [ "$c" = 200 ] && break
  sleep 3
done
echo "tunnel http=$c $(date +%H:%M)"
[ "$c" = 200 ] || exit 6

echo "=== 4. Run ALL 29 Bloom benchmark tasks at 32k context with fixed harness $(date +%H:%M)"
cd "$BENCH"
idx=0
for t in tasks/evm/* tasks/solana/*; do
  [ -d "$t" ] || continue
  idx=$((idx + 1))
  cport=$((28900 + idx))
  aport=$((28720 + idx))
  echo "=== BENCH [$idx/29] $t $(date +%H:%M)"
  BENCH_OPENAI_BASE_URL=http://127.0.0.1:8445/v1 \
  BENCH_OPENAI_MAX_TOKENS=4096 \
  BENCH_BLOOM_CHECKOUT=/home/code/bloom/worktrees/antigravity/bloom/bloom-053-pinned \
  BENCH_CEREMONY_PORT="$cport" \
  BENCH_ANVIL_HOST_PORT="$aport" \
  timeout 2400 .venv/bin/bench run --lane bloom --model bloom-operator --task "$t" --trials 1 2>&1 | tail -6 || true
done
echo "=== ALL29_V7_DONE $(date +%H:%M)"
