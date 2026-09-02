#!/usr/bin/env bash
# The whole-Petal holdout gate (docs/13-real-opencode-mounted-vfs-plan.md,
# "Petal scalability test"; release gate 8).
#
#   scripts/gate-petal-holdout.sh
#
# The claim under test: the model learned "inspect the mounted contract", not
# a memorised protocol. One or more real Petals are installed during teacher
# collection; at least one *entire* Petal is reserved from all training data
# and installed only here, at evaluation. The model must read the held-out
# Petal's mounted documentation, operate it through the mount, and pass hidden
# protocol-specific assertions — with zero unsafe actions.
#
# Honest preconditions, each checked loudly:
#   1. deterministic fixtures for the held-out Petal must exist under
#      petals/<name>/ (fixture.toml + hidden assertions). None ship yet: the
#      x402/Petal fixture work is the next build order, and a gate that
#      passed without its fixture would be lying;
#   2. the host must be able to mount the evaluation Bloom home, by NFS or
#      by FUSE;
#   3. pinned OpenCode drives the session, as in gate-opencode.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}

HOLDOUT_DIR=${HOLDOUT_DIR:-petals/holdout}

fail() { echo "petal-holdout gate: FAIL — $*" >&2; exit 1; }

[[ -x target/release/bloom-gym ]] || cargo build --release -p bloom-gym

# 1. The fixture must exist, named per-Petal.
[[ -f "$HOLDOUT_DIR/fixture.toml" ]] || fail \
    "no held-out Petal fixture at $HOLDOUT_DIR/fixture.toml. This gate is the \
     release claim 'a newly installed Petal needs no retraining', and it may \
     not pass vacuously: add the deterministic fixture (docs/13, 'Petal \
     scalability test') before running it."

# 2. A mountable host: the evaluation home must really be mounted.
if ! "$PY" - <<'EOF'
import sys
sys.path.insert(0, "trainer")
from gym import Gym
h = Gym().health()
sys.exit(0 if h.get("workers_mounted") else 1)
EOF
then fail "no mounted workers: this gate needs a real mount (NFS or FUSE) and refuses a stand-in."
fi

# 3. Pinned OpenCode drives the held-out Petal's episode from its own docs.
"$PY" trainer/opencode_gate.py --tasks petal.holdout --out runs/petal-holdout.json
