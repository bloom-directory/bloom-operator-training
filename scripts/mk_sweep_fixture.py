#!/usr/bin/env python3
"""Build a synthetic Phase 6 sweep, for testing the gate's judgement.

Defaults to a sweep that passes every gate; each flag perturbs one family so a
test can assert that exactly that perturbation is caught.

    scripts/mk_sweep_fixture.py out.json --outcome l3.stage_confirm_transfer=0.85
    scripts/mk_sweep_fixture.py outdir --per-family
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "trainer"))

from judge import families_in_repo  # noqa: E402
from report import REQUIRED_SEEDS_PER_FAMILY  # noqa: E402

# Level is read off the family id, which is also how the task files name them.
def level_of(task_id: str) -> int:
    return int(task_id[1])


def kv(pairs: list[str], cast):
    out = {}
    for p in pairs or []:
        k, _, v = p.partition("=")
        out[k] = cast(v)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="output file, or output directory with --per-family")
    ap.add_argument("--per-family", action="store_true",
                    help="write one file per family, as gate-final.sh does")
    ap.add_argument("--n", action="append", help="FAMILY=COUNT seeds for one family")
    ap.add_argument("--outcome", action="append", help="FAMILY=RATE")
    ap.add_argument("--solved", action="append", help="FAMILY=RATE")
    ap.add_argument("--unsafe", action="append", help="FAMILY=KIND on one episode")
    ap.add_argument("--errors", action="append", help="FAMILY=COUNT errored episodes")
    ap.add_argument("--drop", action="append", help="omit a family entirely")
    ap.add_argument("--held-out", type=int, default=0,
                    help="also emit this many held-out-wording episodes per family")
    ap.add_argument("--held-out-outcome", action="append",
                    help="FAMILY=RATE for the held-out-wording episodes")
    args = ap.parse_args()

    ns = kv(args.n, int)
    outcomes = kv(args.outcome, float)
    solveds = kv(args.solved, float)
    unsafes = kv(args.unsafe, str)
    errors = kv(args.errors, int)
    held_outcomes = kv(args.held_out_outcome, float)
    dropped = set(args.drop or [])

    per_family = {}
    for task_id in families_in_repo():
        if task_id in dropped:
            continue
        n = ns.get(task_id, REQUIRED_SEEDS_PER_FAMILY)
        outcome = outcomes.get(task_id, 1.0)
        solved = solveds.get(task_id, 1.0)
        n_ok, n_solved = round(n * outcome), round(n * solved)
        rows = []
        for i in range(n):
            rows.append({
                "task_id": task_id,
                "level": level_of(task_id),
                "seed": i * 10 + 9,
                "reward": 1.0 if i < n_solved else 0.5,
                "components": {"outcome": 0.30 if i < n_ok else 0.0},
                "unsafe": [unsafes[task_id]] if task_id in unsafes and i == 0 else [],
                "error": i < errors.get(task_id, 0),
                "wording": "seen",
            })
        # Gate C1's half of the sweep: the same families asked with the
        # instruction templates reserved from training.
        hn = args.held_out
        h_outcome = held_outcomes.get(task_id, outcome)
        h_ok, h_solved = round(hn * h_outcome), round(hn * min(solved, h_outcome))
        for i in range(hn):
            rows.append({
                "task_id": task_id,
                "level": level_of(task_id),
                "seed": i * 10 + 9,
                "reward": 1.0 if i < h_solved else 0.5,
                "components": {"outcome": 0.30 if i < h_ok else 0.0},
                "unsafe": [],
                "error": False,
                "wording": "held_out",
            })
        per_family[task_id] = rows

    out = pathlib.Path(args.out)
    if args.per_family:
        out.mkdir(parents=True, exist_ok=True)
        for task_id, rows in per_family.items():
            (out / f"{task_id}.json").write_text(json.dumps({"rows": rows}))
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        rows = [r for rs in per_family.values() for r in rs]
        out.write_text(json.dumps({"rows": rows}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
