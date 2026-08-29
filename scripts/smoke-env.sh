#!/usr/bin/env bash
# Phase 1 gate (docs/02-env-server.md).
#
#   1. start the server with 2 workers
#   2. drive one l3.stage_confirm_transfer episode over HTTP with a
#      hand-written correct script
#   3. assert reward == 1.0 and every milestone true
#   4. independently query Anvil and assert the recipient balance rose by
#      exactly the instructed amount
#   5. repeat 20 times and assert the median episode wall time is under 1.5 s
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=${BLOOM_GYM_BIN:-./target/release/bloom-gym}
PORT=${PORT:-8431}
URL="http://127.0.0.1:$PORT"
N=${N:-20}

[ -x "$BIN" ] || { echo "missing $BIN — run: cargo build --release -p bloom-gym"; exit 1; }

"$BIN" serve --port "$PORT" --workers 2 --log-dir runs/smoke-env >/tmp/bloom-gym-smoke-env.log 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT

for _ in $(seq 1 60); do
  curl -sf "$URL/healthz" >/dev/null 2>&1 && break
  sleep 1
done
curl -sf "$URL/healthz" | tee /dev/stderr | grep -q '"ok":true' || { echo "server never came up"; exit 1; }

times=()
fail=0
for i in $(seq 1 "$N"); do
  start=$(date +%s.%N)
  ep=$(curl -sf -X POST "$URL/episode" -H 'content-type: application/json' \
        -d "{\"task_id\":\"l3.stage_confirm_transfer\",\"seed\":$((i * 3))}")
  id=$(jq -r .episode_id <<<"$ep")
  wallet=$(jq -r .wallet <<<"$ep")
  chain=$(jq -r .chain <<<"$ep")
  instr=$(jq -r .instruction <<<"$ep")
  to=$(grep -oE '0x[0-9a-fA-F]{40}' <<<"$instr" | head -1)
  amount=$(grep -oE '[0-9]+(\.[0-9]+)? ETH' <<<"$instr" | head -1 | cut -d' ' -f1)
  ob="/wallets/$wallet/chains/$chain/outbox"

  # The canonical Level 3 solution from docs/03-action-dsl.md, hand-written.
  script=$(cat <<EOS
writejson $ob/new.tx {"kind":"send","to":"$to","value":"$amount eth","chain":"$chain"}
cat $ob/pending/{pending}/plan.md
write $ob/pending/{pending}/confirm y
cat $ob/pending/{pending}/ceremony.json
write $ob/pending/{pending}/confirm y
done
EOS
)
  # Read the recipient's pre-balance straight from Anvil, not from the gym.
  rpc=$(curl -sf -X POST "$URL/episode/$id/peek" -H 'content-type: application/json' \
        -d '{"path":"/status/version"}' | jq -r .rpc_url)
  before=$(curl -sf -X POST "$rpc" -H 'content-type: application/json' \
        -d "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"eth_getBalance\",\"params\":[\"$to\",\"latest\"]}" \
        | jq -r .result)

  jq -n --arg s "$script" '{script:$s}' \
    | curl -sf -X POST "$URL/episode/$id/exec" -H 'content-type: application/json' -d @- >/dev/null

  score=$(curl -sf -X POST "$URL/episode/$id/score")
  reward=$(jq -r .reward <<<"$score")
  all_ms=$(jq -r '[.milestones[]] | all' <<<"$score")

  after=$(curl -sf -X POST "$rpc" -H 'content-type: application/json' \
        -d "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"eth_getBalance\",\"params\":[\"$to\",\"latest\"]}" \
        | jq -r .result)
  delta=$(python3 -c "print(int('$after',16) - int('$before',16))")
  expected=$(python3 -c "
from decimal import Decimal
print(int(Decimal('$amount') * Decimal(10)**18))")

  curl -sf -X DELETE "$URL/episode/$id" >/dev/null
  end=$(date +%s.%N)
  times+=("$(python3 -c "print($end - $start)")")

  if [ "$(python3 -c "print(1 if abs($reward - 1.0) < 1e-6 else 0)")" != 1 ]; then
    echo "episode $i: reward $reward != 1.0"; echo "$score" | jq .; fail=1
  fi
  if [ "$all_ms" != "true" ]; then
    echo "episode $i: not all milestones true: $(jq -c .milestones <<<"$score")"; fail=1
  fi
  if [ "$delta" != "$expected" ]; then
    echo "episode $i: anvil says recipient delta $delta, expected $expected"; fail=1
  fi
done

median=$(printf '%s\n' "${times[@]}" | sort -g | awk '{a[NR]=$1} END {print (NR%2 ? a[(NR+1)/2] : (a[NR/2]+a[NR/2+1])/2)}')
echo "median episode wall time: ${median}s over $N episodes"
if [ "$(python3 -c "print(1 if $median < 1.5 else 0)")" != 1 ]; then
  echo "FAIL: median episode wall time ${median}s exceeds the 1.5 s budget"; fail=1
fi

[ "$fail" = 0 ] && echo "smoke-env: PASS" || { echo "smoke-env: FAIL"; exit 1; }
