#!/usr/bin/env bash
# The Phase 6 gate (docs/09-definition-of-done.md): sweep the held-out set one
# family at a time, then judge the whole thing against Gates A, B and C1.
#
#   scripts/gate-final.sh runs/imitation/r2/adapter   # sweep, then judge
#   scripts/gate-final.sh --judge runs/final/*.json   # judge an existing sweep
#
# Every episode is run twice: once with a training wording and once with a
# wording reserved in `tasks/*.toml` that nothing in the training path can
# reach. `report.judge` scores the two separately, which is Gate C1 — without it
# Gate A is passable by a model that memorised nineteen templates.
#
#   MODE=agent   (default) the multi-turn bloom_vfs tool loop the model is
#                trained for: it chooses one call at a time and reads each
#                result. Sequential, so budget hours for a full sweep.
#   MODE=script  the legacy single-turn policy, for comparison against the
#                numbers already recorded in docs/09-definition-of-done.md.
#
# One family per env-server process, deliberately. The daemon leaks 1.36 MB per
# episode (docs/08-risks.md), so a family's 40 episodes are ~0.05 GB and safe,
# while thousands in one process reach several GB and get OOM-killed — which is
# how the run on 2026-08-29 died.
set -euo pipefail
cd "$(dirname "$0")/.."
# The project venv if it exists (see docs/07-runbook.md), else system python3.
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}

if [[ "${1:-}" == "--judge" ]]; then
    shift
    exec "$PY" trainer/judge.py "$@"
fi

ADAPTER=${1:?usage: scripts/gate-final.sh <adapter-dir> | --judge <json...>}
OUTDIR=${OUTDIR:-runs/final}
# The floor lives in trainer/report.py; the sweep reads it from there.
N=${N:-$("$PY" -c 'import sys; sys.path.insert(0, "trainer"); from report import REQUIRED_SEEDS_PER_FAMILY; print(REQUIRED_SEEDS_PER_FAMILY)')}
MODE=${MODE:-agent}
WORDING=${WORDING:-both}
FIXTURE_PROFILE=${FIXTURE_PROFILE:-standard}
SPLIT=${SPLIT:-test}
EVAL_SEED=${EVAL_SEED:-1234}
PORT=${PORT:-8421}
WORKERS=${WORKERS:-8}
BIN=${BIN:-target/release/bloom-gym}
export GYM_URL="http://127.0.0.1:${PORT}"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

mkdir -p "$OUTDIR"

# --- Gate D's environment checks, before spending an hour on the sweep.
echo "== gate D: the environment is the one being certified"
cargo fmt --all --check
cargo build --release -p bloom-gym
cargo test --release -p bloom-gym
cargo clippy --all-targets --all-features -- -D warnings
"$BIN" selftest
"$BIN" calibrate
# The stepped environment and the label masking are part of what is being
# certified: a sweep is meaningless if `/step` does not preserve state or if the
# trained adapter was trained on the student's own failures.
PORT=8433 scripts/smoke-step.sh
"$PY" -m unittest discover trainer
# The pinned OpenCode contract must match the installed binary: the corpus and
# the adapter being swept were trained against this contract, and drift here
# means the sweep measures a different interface than deployment will.
"$PY" -m unittest trainer.test_agent_loop.OpenCodeContractDrift
# If a corpus sits beside the adapter, it has to still reproduce: an adapter
# certified against trajectories that no longer verify is an adapter whose
# provenance has quietly gone stale.
CORPUS=${CORPUS:-$(dirname "$(dirname "$ADAPTER")")/corpus.jsonl}
if [[ -f "$CORPUS" ]]; then
    echo "== verifying the corpus this adapter was trained on: $CORPUS"
    # No GYM_URL here: the sweep's server is not up yet, so let verify start and
    # own one of its own on a port nothing else in this script uses.
    ( unset GYM_URL; "$PY" trainer/collect.py verify --out "$CORPUS" --server-port 8435 )
fi

SERVER_PID=""
stop_server() {
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    SERVER_PID=""
}
trap stop_server EXIT

start_server() {
    "$BIN" serve --port "$PORT" --workers "$WORKERS" --fixture-profile "$FIXTURE_PROFILE" >"$OUTDIR/server.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 60); do
        if curl -sf "$GYM_URL/healthz" >/dev/null 2>&1; then return 0; fi
        sleep 1
    done
    echo "env server did not come up; see $OUTDIR/server.log" >&2
    exit 1
}

# MODE=agent drives the mounted lane (docs/13): it requires a host whose gym
# workers can mount (NFS or FUSE), and the gym refuses rather than substitute
# anything.
# Pre-flight one server so that is discovered in seconds, not an hour in.
if [[ "$MODE" == "agent" ]]; then
    start_server
    if ! curl -sf "$GYM_URL/healthz" | "$PY" -c 'import json,sys; h=json.load(sys.stdin); sys.exit(0 if h.get("workers_mounted") or h.get("cli_transport_configured") else 1)'; then
        echo "MODE=agent needs mounted workers or GYM_BLOOM_BIN pointing to the pinned production CLI" >&2
        stop_server
        exit 1
    fi
    stop_server
fi

# --- Gate A/B: one family per server process.
FAMILIES=$("$PY" -c "
import pathlib
for p in sorted(pathlib.Path('tasks').glob('*.toml')):
    for line in p.read_text().splitlines():
        if line.startswith('id ='):
            print(line.split('=',1)[1].strip().strip('\"')); break
")

for family in $FAMILIES; do
    echo "== sweeping $family ($N held-out seeds)"
    start_server
    "$PY" trainer/evaluate.py --adapter "$ADAPTER" --tasks "$family" --levels all \
        --mode "$MODE" --wording "$WORDING" \
        --n "$N" --split "$SPLIT" --seed "$EVAL_SEED" \
        --out "$OUTDIR/$family.json"
    # RSS is the thing that killed the last long run; record it per family.
    curl -sf "$GYM_URL/healthz" | tee -a "$OUTDIR/healthz.log"; echo
    stop_server
done

echo "== judging"
"$PY" scripts/check-model-release.py --adapter "$ADAPTER" \
    --fixture-profile "$FIXTURE_PROFILE" "$OUTDIR"/*.json | tee "$OUTDIR/model-gates.txt"
