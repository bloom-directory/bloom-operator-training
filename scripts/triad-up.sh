#!/usr/bin/env bash
# Bring up a Bloom triad this gym owns, beside whatever else is on the machine.
#
# Only one thing makes triads collide: the Broker's ceremony listener, which is
# also the WebAuthn origin and so cannot simply be moved. `bloom@codex/pr196-rebase`
# makes it `BLOOM_TRIAD_DEV_CEREMONY_PORT`, and `bloom-broker@codex/eval-isolation`
# teaches the Broker to accept it (0a3216b). Both halves are required: with a
# broker built from any other branch this dies with "inherited ceremony listener
# is not the canonical listener". Verified 2026-09-02 on port 18740.
#
# `--services-only` means no kernel mount and therefore no sudo rule, which is
# what Bloom's own DEVELOPMENT.md prescribes for Linux. The model never needs a
# mount: `bloom vfs` paths are rooted at the machine.
#
#   scripts/triad-up.sh              # start, print the env file to source
#   PORT=18741 scripts/triad-up.sh   # a second one, beside the first
set -euo pipefail
cd "$(dirname "$0")/.."

BLOOM_REPO=${BLOOM_REPO:-/home/user/code/bloom/pr196}
BROKER_BIN=${BROKER_BIN:-/home/user/code/bloom/broker-eval-isolation/target/debug/bloom-broker}
SIGNER_BIN=${SIGNER_BIN:-/home/user/code/bloom/bloom-signer/target/debug/bloom-signer}
MACHINE_BIN=${MACHINE_BIN:-$BLOOM_REPO/target/debug/bloom}
PORT=${PORT:-18740}
ROOT=${ROOT:-/tmp/gym-triad}

for b in "$MACHINE_BIN" "$BROKER_BIN" "$SIGNER_BIN"; do
  [ -x "$b" ] || { echo "missing binary: $b" >&2; exit 1; }
done
# The broker half is not optional and its absence is otherwise a confusing
# runtime failure several minutes later.
# grep the file directly: `strings | grep -q` exits early, and under
# `pipefail` the resulting SIGPIPE looks like a failed check.
if ! grep -qa BLOOM_TRIAD_DEV_CEREMONY_PORT "$BROKER_BIN"; then
  echo "broker at $BROKER_BIN predates the isolated-ceremony-port change" >&2
  echo "(bloom-broker 0a3216b, branch codex/eval-isolation) — rebuild it" >&2
  exit 1
fi

rm -rf "$ROOT"; mkdir -p "$ROOT/developer/machine-home" "$ROOT/logs"
BLOOM_INTEGRATION_MACHINE_BIN="$MACHINE_BIN" \
BLOOM_INTEGRATION_BROKER_BIN="$BROKER_BIN" \
BLOOM_INTEGRATION_SIGNER_BIN="$SIGNER_BIN" \
BLOOM_TRIAD_DEV_BUILD_PETALS=0 \
BLOOM_TRIAD_DEV_CEREMONY_PORT="$PORT" \
nohup "$BLOOM_REPO/scripts/triad-dev-launch.sh" --services-only \
  --developer-root "$ROOT/developer" \
  --machine-home "$ROOT/developer/machine-home" \
  --machine-socket "$ROOT/machine.sock" \
  --log-dir "$ROOT/logs" \
  --ready-file "$ROOT/ready" > "$ROOT/launch.log" 2>&1 &

for _ in $(seq 1 120); do [ -f "$ROOT/ready" ] && break; sleep 2; done
[ -f "$ROOT/ready" ] || { echo "triad did not become ready:" >&2; tail -5 "$ROOT/launch.log" >&2; exit 1; }

# Absolute rule 1 (docs/08-risks.md): the gym never touches a live chain.
python3 - "$ROOT/developer/machine-home/config.toml" <<'PY'
import re, sys, pathlib
p = pathlib.Path(sys.argv[1])
s = p.read_text()
p.write_text(re.sub(r'"https?://(?!127\.0\.0\.1|localhost)[^"]*"', '"http://127.0.0.1:8545"', s))
PY

source "$ROOT/logs/triad.env"
nohup bloom -q serve --endpoint "$BLOOM_RPC_ENDPOINT" > "$ROOT/machine.log" 2>&1 &
for _ in $(seq 1 60); do [ -S "$ROOT/machine.sock" ] && break; sleep 2; done
[ -S "$ROOT/machine.sock" ] || { echo "Machine did not start:" >&2; tail -5 "$ROOT/machine.log" >&2; exit 1; }

echo "triad ready on ceremony port $PORT"
echo "source $ROOT/logs/triad.env"
