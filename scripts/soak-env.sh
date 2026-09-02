#!/usr/bin/env bash
# Rung 1's evidence: does the supervisor keep the env server bounded over a run
# longer than the one that died?
#
# Two runs, and the control is the important one — a managed run that stays flat
# proves nothing unless the unmanaged one climbs.
#
#   scripts/soak-env.sh              # control 1500, managed 5000
#   EPISODES=8000 scripts/soak-env.sh
set -euo pipefail
cd "$(dirname "$0")/.."

CONTROL_EPISODES=${CONTROL_EPISODES:-1500}
EPISODES=${EPISODES:-5000}
THRESHOLD=${THRESHOLD:-2500}
OUT=${OUT:-runs/soak}
# The project venv if it exists (see docs/07-runbook.md), else system python3.
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}
mkdir -p "$OUT"

echo "== control: $CONTROL_EPISODES episodes, no recycling"
echo "   (expect ~1.36 MB/episode — the slope docs/08-risks.md measured)"
$PY trainer/soak.py --episodes "$CONTROL_EPISODES" --no-recycle \
    --port 8422 --out "$OUT/control.json"

echo
echo "== managed: $EPISODES episodes, recycling above $THRESHOLD MiB"
echo "   (the run that was OOM-killed died at 3,648 episodes)"
$PY trainer/soak.py --episodes "$EPISODES" --threshold-mib "$THRESHOLD" \
    --port 8423 --out "$OUT/managed.json"

$PY - "$OUT/control.json" "$OUT/managed.json" <<'PYEOF'
import json, sys
control, managed = (json.load(open(p)) for p in sys.argv[1:3])
slope = control["kib_per_episode_before_first_recycle"]
print()
print(f"control: {control['episodes']} episodes, peak {control['peak_rss_mib']} MiB, "
      f"{slope} KiB/episode")
print(f"managed: {managed['episodes']} episodes, peak {managed['peak_rss_mib']} MiB, "
      f"{managed['recycles']} recycles, {managed['episode_failures']} failures")
fail = []
if slope is None or slope < 200:
    fail.append(f"control slope {slope} KiB/episode — the leak did not reproduce, "
                "so this run proves nothing about the fix")
if managed["peak_rss_mib"] > managed["threshold_mib"] * 2:
    fail.append(f"managed peak {managed['peak_rss_mib']} MiB is over twice the threshold")
if managed["episode_failures"]:
    fail.append(f"{managed['episode_failures']} episode(s) failed across recycles")
if managed["episodes"] <= 3648:
    fail.append("managed run did not exceed the 3,648 episodes that OOM-killed the last one")
print()
for f in fail:
    print("FAIL:", f)
raise SystemExit(1 if fail else 0)
PYEOF
echo "soak-env: PASS"
