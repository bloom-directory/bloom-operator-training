#!/usr/bin/env bash
# Manage the stack opencode's `bloom` provider points at:
#   1. bloom-gym            (Rust env server, 8420) — the tool the model calls
#   2. scripts/serve-openai.py (OpenAI-compatible chat endpoint, 8430)
#
# The model server runs in tool mode: an ordinary tool-calling chat endpoint
# with no keyword router and no knowledge of the gym. The *client* executes
# `bloom_vfs` calls against the gym, which is how `trainer/blackbox.py` measures
# it (docs/12-minimal-verified-imitation-plan.md). SERVE_MODE=router restores the
# retired keyword bridge for poking a checkpoint by hand; no gate may run
# through it.
#
#   scripts/serve-bloom.sh            # start whatever is down, wait for health
#   scripts/serve-bloom.sh status     # what is up?
#   scripts/serve-bloom.sh stop       # kill both
#   scripts/serve-bloom.sh restart    # stop, then start
set -euo pipefail
cd "$(dirname "$0")/.."

BLOOM_SERVE_URL=${BLOOM_SERVE_URL:-http://127.0.0.1:8430}
GYM_URL=${GYM_URL:-http://127.0.0.1:8420}
GYM_PORT=${GYM_PORT:-8420}
# Eight workers, not two. This server backs collection and evaluation, both of
# which run many episodes; a worker is an Anvil node plus a daemon plus its
# mount, and the host is 12 cores / 46 GiB (PLAN.md, "Hardware budget"), so two
# left the environment side idle while the sweep waited on it. The gym's own
# `acquire` still bounds concurrency, so asking for more episodes than workers
# backs off rather than thrashing.
GYM_WORKERS=${GYM_WORKERS:-8}
GYM_BIN=target/release/bloom-gym

PIDDIR=runs/serve
GYM_PIDFILE=$PIDDIR/gym.pid
GYM_LOGFILE=$PIDDIR/gym.log
MODEL_PIDFILE=$PIDDIR/server.pid
MODEL_LOGFILE=$PIDDIR/server.log
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}

mkdir -p "$PIDDIR"

# --max-time: a wedged (e.g. SIGSTOPped) server must fail fast, not hang the
# script's health loop.
healthy() { curl -sf --max-time 3 "$1" >/dev/null 2>&1; }

# Stop by pidfile plus pgrep pattern: covers servers started by hand too. The
# port only fits one of them either way.
stop_one() {
  local pidfile=$1 pattern=$2 p
  p="$( [ -f "$pidfile" ] && cat "$pidfile" 2>/dev/null || true )"
  p="$p $(pgrep -f "$pattern" || true)"
  p=$(echo $p | tr ' ' '\n' | sort -u | grep . || true)
  if [ -n "$p" ]; then
    kill $p 2>/dev/null || true
    for _ in $(seq 1 50); do kill -0 $p 2>/dev/null || break; sleep 0.2; done
    kill -0 $p 2>/dev/null && kill -9 $p 2>/dev/null || true
    rm -f "$pidfile"
    echo "stopped $pattern (pid $p)"
  else
    rm -f "$pidfile"
    echo "$pattern not running"
  fi
}

gym_start() {
  if healthy "$GYM_URL/healthz"; then
    echo "gym already running at $GYM_URL"
    return
  fi
  if ! [ -x "$GYM_BIN" ]; then
    echo "no $GYM_BIN — build it first: cargo build --release -p bloom-gym" >&2
    exit 1
  fi
  nohup "$GYM_BIN" serve --port "$GYM_PORT" --workers "$GYM_WORKERS" \
    >"$GYM_LOGFILE" 2>&1 &
  echo $! >"$GYM_PIDFILE"
  # Worker startup spawns anvil per slot; give it room.
  for _ in $(seq 1 120); do
    healthy "$GYM_URL/healthz" && { echo "gym at $GYM_URL (pid $(cat "$GYM_PIDFILE"), log $GYM_LOGFILE)"; return; }
    sleep 1
  done
  echo "gym did not become healthy within 120s — last log lines:" >&2
  tail -20 "$GYM_LOGFILE" >&2 || true
  exit 1
}

model_start() {
  if healthy "$BLOOM_SERVE_URL/v1/models"; then
    echo "model server already running at $BLOOM_SERVE_URL"
    return
  fi
  # ADAPTER names what to serve. Default to the newest verified-imitation
  # round, not the old single-turn ceremony2 checkpoint: that model was trained
  # to emit a script, and this server's release path speaks OpenCode's bash tool.
  ADAPTER=${ADAPTER:-$(ls -d runs/imitation/r*/adapter 2>/dev/null | sort -V | tail -1)}
  if [ -n "$ADAPTER" ] && [ -f "$ADAPTER/adapter_config.json" ]; then
    # serve-openai.py takes the base weights from the adapter's own config and
    # refuses a --model that disagrees, so the served model is always the model
    # that was trained.
    MODEL_ARGS=(--adapter "$ADAPTER")
    echo "serving adapter $ADAPTER"
  elif [ -f runs/ceremony2/merged/config.json ]; then
    MODEL_ARGS=(--model runs/ceremony2/merged)
    echo "WARNING: no runs/imitation/r*/adapter found; falling back to the old" >&2
    echo "         single-turn ceremony2 checkpoint, which was never trained on" >&2
    echo "         the bloom_vfs tool. Set ADAPTER=... to serve a real one." >&2
  else
    echo "no trained model found: set ADAPTER=<dir>, or train with trainer/cycle.py" >&2
    exit 1
  fi
  # Tool mode is the release path: an ordinary tool-calling chat endpoint, no
  # keyword router (docs/12-minimal-verified-imitation-plan.md).
  nohup "$PY" scripts/serve-openai.py --mode "${SERVE_MODE:-tools}" \
      "${MODEL_ARGS[@]}" >"$MODEL_LOGFILE" 2>&1 &
  echo $! >"$MODEL_PIDFILE"
  # Model load takes a few seconds; block until /v1/models answers or we give up.
  for _ in $(seq 1 120); do
    healthy "$BLOOM_SERVE_URL/v1/models" && { echo "serving bloom-qwen3-0.6b at $BLOOM_SERVE_URL (pid $(cat "$MODEL_PIDFILE"), log $MODEL_LOGFILE)"; return; }
    sleep 1
  done
  echo "server did not become healthy within 120s — last log lines:" >&2
  tail -20 "$MODEL_LOGFILE" >&2 || true
  exit 1
}

case "${1:-start}" in
  start) gym_start; model_start ;;
  stop) stop_one "$MODEL_PIDFILE" "scripts/serve-openai.py"
  # Scoped to our port: another bloom-gym may be running (e.g. a trainer's
  # eval server) and must not be caught by this script's pgrep.
  stop_one "$GYM_PIDFILE" "bloom-gym serve --port $GYM_PORT" ;;
  restart) "$0" stop; "$0" start ;;
  status) healthy "$GYM_URL/healthz" && echo "gym up at $GYM_URL" || echo "gym down"
          healthy "$BLOOM_SERVE_URL/v1/models" && echo "model server up at $BLOOM_SERVE_URL" || echo "model server down" ;;
  *) echo "usage: $0 [start|stop|restart|status]" >&2; exit 2 ;;
esac
