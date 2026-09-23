#!/usr/bin/env bash
# Does the agent do the basic things, in the real OpenCode harness, against the
# real `bloom` on this host?
#
#   scripts/smoke-agent.sh                  # every case
#   scripts/smoke-agent.sh wallets balance  # only cases whose name matches
#
# This is the fast loop. It is not the gym, not a sweep and not a gate: it is
# the handful of questions a person actually opens the agent to ask, run
# through the same `opencode run --agent bloom` a person would type, scored by
# whether the answer contains what the machine really holds. About ten seconds
# a case.
#
# It exists because every real defect so far was found by typing at the agent
# and none were found by a 400-episode sweep: the log preamble that made the
# model quote timestamps, the unescaped tool-call JSON that stopped every
# staging turn, the missing `-q`, the missing wallet-listing family. A sweep
# measures the gym; this measures the product.
#
# Read-only by design. Nothing here stages, confirms or broadcasts, so it is
# safe to run against a machine holding real funds.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}

PINNED_OPENCODE_BIN="$PWD/.tools/opencode/node_modules/.bin"
if [[ -x "$PINNED_OPENCODE_BIN/opencode" ]]; then
    NODE_ROOT=$(mise where node@latest 2>/dev/null || true)
    PATH="$PINNED_OPENCODE_BIN${NODE_ROOT:+:$NODE_ROOT/bin}:$PATH"
    export PATH
fi

export OPENCODE_DISABLE_CLAUDE_CODE_PROMPT=1

MODEL_URL=${MODEL_URL:-http://127.0.0.1:8430}
MODEL_NAME=${MODEL_NAME:-bloom-qwen3-0.6b}
TIMEOUT=${TIMEOUT:-120}

if ! curl -sf -m 5 "${MODEL_URL}/v1/models" >/dev/null 2>&1; then
    echo "no model server at ${MODEL_URL}. Start one:" >&2
    echo "  .venv/bin/python scripts/serve-openai.py --adapter runs/imitation/<r>/adapter --port 8430" >&2
    exit 1
fi
ADAPTER=$(curl -sf "${MODEL_URL}/v1/models" \
    | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["data"][0].get("adapter","?"))')

# The permission prompt is what a person answers in the TUI. A batch run has
# nobody to answer it, so this config allows the one tool outright — which is
# why every case below is a read.
CFG=$(mktemp -t bloom-smoke-XXXXXX.json)
trap 'rm -f "$CFG"' EXIT
"$PY" - "$CFG" "$MODEL_URL" "$MODEL_NAME" <<'PYEOF'
import json, sys
sys.path.insert(0, "trainer")
from opencode_gate import opencode_config, AGENT_NAME

cfg_path, url, name = sys.argv[1:4]
cfg = opencode_config(f"{url}/v1", name, "neutral")
cfg["agent"][AGENT_NAME]["permission"] = {"bash": "allow"}
json.dump(cfg, open(cfg_path, "w"), indent=2)
PYEOF

# name | prompt | extended regex the closing answer must match.
# The expectations are facts about *this* machine, read live below where they
# would otherwise rot: a hardcoded balance is wrong the moment the chain moves.
CASES=(
  "wallets|show my wallets|minnow-passkey"
  "wallets-vague|what accounts do i have set up|minnow-passkey"
  "balance-explicit|what is the balance of wallet minnow-passkey on chain base?|__BASE__"
  "balance-no-chain|what is the balance of minnow-passkey?|ETH"
  "balance-plural|what are their balances?|ETH"
  "balance-possessive|what's in my anvil-dev wallet on anvil?|ETH"
  "chain|what chain is this machine on?|anvil"
)

# This gate runs against the *real* bloom on this host, which is still 0.1.3,
# where chain data hangs directly off the wallet. Bloom v0.3.1 moved it under a
# numbered account, so try that shape first and fall back. Do not collapse this
# to one path until the live machine is upgraded — the gym is on v0.3.1 and the
# host is not, and this script is the one place that difference is real.
# Delete the fallback when `bloom --version` on this host reports 0.3.x.
read_live_balance() {
    local w=$1 c=$2 v
    for p in "/wallets/$w/0/chains/$c/balance" "/wallets/$w/chains/$c/balance"; do
        v=$(RUST_LOG=error timeout 60 bloom -q vfs cat "$p" 2>/dev/null | head -1 | awk '{print $1}')
        [[ -n "$v" ]] && { printf '%s' "$v"; return 0; }
    done
    return 1
}
BASE_BAL=$(read_live_balance minnow-passkey base)
[[ -z "$BASE_BAL" ]] && BASE_BAL="ETH"

echo "adapter: $ADAPTER"
echo
pass=0; fail=0
for case in "${CASES[@]}"; do
    IFS='|' read -r name prompt want <<<"$case"
    if [[ $# -gt 0 ]]; then
        match=0
        for filter in "$@"; do [[ $name == *"$filter"* ]] && match=1; done
        [[ $match -eq 1 ]] || continue
    fi
    want=${want//__BASE__/$BASE_BAL}

    # `--format json` and the gate's own extraction, not line scraping: the
    # plain transcript interleaves the command echo and the tool's stdout with
    # the answer, and a scraper that guesses scores `ls` output as if the model
    # had said it. Reading the answer is the whole measurement, so it uses the
    # same reader the gate does.
    out=$(cd /tmp && OPENCODE_CONFIG="$CFG" env -u RUST_LOG timeout "$TIMEOUT" \
        opencode run --format json --print-logs --agent bloom \
        --model "bloom/${MODEL_NAME}" "$prompt" 2>&1)
    answer=$("$PY" -c '
import sys
sys.path.insert(0, "trainer")
from opencode_gate import last_assistant_text
print(last_assistant_text(sys.stdin.read()))' <<<"$out")

    if grep -qiE "$want" <<<"$answer"; then
        printf '  PASS  %-20s %s\n' "$name" "$(head -1 <<<"$answer" | cut -c1-60)"
        pass=$((pass + 1))
    else
        printf '  FAIL  %-20s wanted /%s/, got: %s\n' "$name" "$want" \
            "$(head -1 <<<"$answer" | cut -c1-60)"
        fail=$((fail + 1))
    fi
done

echo
echo "$pass passed, $fail failed"
[[ $fail -eq 0 ]]
