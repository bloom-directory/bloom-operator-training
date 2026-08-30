#!/usr/bin/env bash
# Phase 4 gate: mean reward on the held-out set must improve by at least 0.15
# absolute over the recorded untrained baseline.
set -euo pipefail
cd "$(dirname "$0")/.."
BASE=${BASE:-runs/baseline.json}
EVAL=${EVAL:-runs/eval.json}
python3 - "$BASE" "$EVAL" <<'PY'
import json, sys
base = json.load(open(sys.argv[1]))["summary"]
ev   = json.load(open(sys.argv[2]))["summary"]
# The curriculum stage sets the level mix, so a mismatch silently compares two
# different task distributions.
for k in ("split", "levels", "n", "eval_seed", "stage"):
    if base[k] != ev[k]:
        raise SystemExit(f"FAIL: baseline and eval disagree on {k}: {base[k]!r} vs {ev[k]!r}")
delta = ev["mean_reward"] - base["mean_reward"]
print(f"baseline mean {base['mean_reward']:.4f} -> trained mean {ev['mean_reward']:.4f}"
      f"  (delta {delta:+.4f}, gate is +0.15)")
print("per level:", {k: f"{base['by_level'].get(k,0):.3f} -> {ev['by_level'].get(k,0):.3f}"
                     for k in ev["by_level"]})
print("solved fraction:", f"{base['solved_frac']:.3f} -> {ev['solved_frac']:.3f}")
raise SystemExit(0 if delta >= 0.15 else "FAIL: improvement below the 0.15 gate")
PY
echo "gate-phase4: PASS"
