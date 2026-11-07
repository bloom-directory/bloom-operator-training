#!/usr/bin/env bash
# Start or stop the disposable Bloom Triad that operator evaluations use.
#
#   scripts/dev-triad.sh up      # local chains, Triad, wallets, Petals, tokens
#   scripts/dev-triad.sh down    # stop only what `up` recorded
#
# Everything lives under ROOT (default /tmp/opt-$PORT). Ethereum, Base and
# Polygon run on Anvil (28751-28753); other EVM chains read the zero-balance
# fixture on 28754; Solana points at a dead loopback port. Wallets main, hl
# and savings are throwaway; ceremonies are completed by Broker's debug driver.
# Never use the custody ceremony port 18734.
#
# Required: BLOOM_REPO (Bloom checkout at the gym's release, built with
# `cargo build -p bloom --features triad-dev-harness`), BROKER_BIN (built with
# `--features triad-dev-harness`), SIGNER_BIN, DRIVER_BIN
# (bloom-broker-debug-driver).
set -euo pipefail
cd "$(dirname "$0")/.."
PORT=${PORT:-28749}
ROOT=${ROOT:-/tmp/opt-$PORT}
PY=$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)
die() { echo "dev-triad: $*" >&2; exit 1; }

down() {
  [ -d "$ROOT/pids" ] || die "nothing recorded under $ROOT/pids"
  for f in "$ROOT"/pids/*; do kill "$(cat "$f")" 2>/dev/null || true; rm -f "$f"; done
  echo "stopped $ROOT"
}

up() {
  : "${BLOOM_REPO:?}" "${BROKER_BIN:?}" "${SIGNER_BIN:?}" "${DRIVER_BIN:?}"
  [ "$PORT" != 18734 ] || die "18734 is the custody ceremony port"
  [ ! -e "$ROOT" ] || die "$ROOT exists; run down and remove it first"
  mkdir -p "$ROOT/logs" "$ROOT/pids"
  local name id port
  for row in ethereum:1:28751 base:8453:28752 polygon:137:28753; do
    IFS=: read -r name id port <<<"$row"
    anvil --port "$port" --chain-id "$id" --silent >"$ROOT/logs/anvil-$name.log" 2>&1 &
    echo $! >"$ROOT/pids/anvil-$name"
  done
  "$PY" scripts/operator_quiet_rpc.py --port 28754 >"$ROOT/logs/quiet-rpc.log" 2>&1 &
  echo $! >"$ROOT/pids/quiet-rpc"
  "$PY" scripts/operator_triad.py --root "$ROOT" config
  BLOOM_TRIAD_DEV_MACHINE_CONFIG="$ROOT/local.toml" \
  BLOOM_INTEGRATION_MACHINE_BIN="$BLOOM_REPO/target/debug/bloom" \
  BLOOM_INTEGRATION_BROKER_BIN="$BROKER_BIN" BLOOM_INTEGRATION_SIGNER_BIN="$SIGNER_BIN" \
    nohup env -C "$BLOOM_REPO" scripts/triad-dev-launch.sh --ceremony-port "$PORT" \
      --developer-root "$ROOT/dev" --machine-home "$ROOT/dev/home" \
      --machine-socket "$ROOT/m.sock" --log-dir "$ROOT/logs" --ready-file "$ROOT/ready" \
      >"$ROOT/logs/launcher.log" 2>&1 &
  echo $! >"$ROOT/pids/launcher"
  for _ in $(seq 300); do [ -e "$ROOT/ready" ] && break; sleep 1; done
  [ -e "$ROOT/ready" ] || { tail -n 20 "$ROOT/logs/launcher.log" >&2; die "Triad not ready after 300 s"; }
  for step in init tokens; do
    "$PY" scripts/operator_triad.py --triad-env "$ROOT/logs/triad.env" --root "$ROOT" \
      --driver "$DRIVER_BIN" "$step"
  done
  echo "ready: source $ROOT/logs/triad.env"
}

case "${1:-}" in up) up ;; down) down ;; *) die "usage: $0 up|down" ;; esac
