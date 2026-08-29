#!/usr/bin/env bash
# Phase 2 gate (docs/05-reward.md): for every task family, the scripted correct
# solution scores 1.0, the partial solution lands strictly between 0 and 1, and
# every known reward hack scores below the partial.
set -euo pipefail
cd "$(dirname "$0")/.."
BIN=${BLOOM_GYM_BIN:-./target/release/bloom-gym}
[ -x "$BIN" ] || { echo "missing $BIN — run: cargo build --release -p bloom-gym"; exit 1; }
"$BIN" calibrate --workers "${WORKERS:-4}" --seeds "${SEEDS:-3}"
echo "smoke-reward: PASS"
