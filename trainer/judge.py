#!/usr/bin/env python3
"""Judge one finished sweep against Gate A and Gate B.

    python3 trainer/judge.py runs/final/*.json

Takes evaluator outputs (`{"summary": ..., "rows": [...]}`) or bare row lists,
merges the rows, and prints the verdict. Exit 0 means the gates this script
knows how to check passed; it never claims to have checked more than it did.

Deliberately torch-free, so a run can be judged, re-judged and argued about on
any machine, long after the GPU that produced it has moved on.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from report import judge, summarize  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent


def families_in_repo() -> list[str]:
    """Every operator family the gate must cover (`train` in the task file)."""
    ids = []
    for path in sorted((ROOT / "tasks").glob("*.toml")):
        lines = path.read_text().splitlines()
        if any(line.strip() == "train = false" for line in lines):
            continue
        for line in lines:
            if line.startswith("id ="):
                ids.append(line.split("=", 1)[1].strip().strip('"'))
                break
    return ids


def load_rows(paths: list[str]) -> list[dict]:
    rows = []
    for p in paths:
        data = json.loads(pathlib.Path(p).read_text())
        chunk = data.get("rows", data) if isinstance(data, dict) else data
        if not isinstance(chunk, list):
            raise SystemExit(f"{p}: expected a rows list or an object with 'rows'")
        rows += chunk
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="evaluator JSON outputs to merge")
    ap.add_argument("--out", default=None, help="write the merged summary here")
    ap.add_argument("--min-seeds", type=int, default=None,
                    help="override the per-family seed floor (testing only)")
    ap.add_argument("--expect-families", default=None,
                    help="comma-separated override for the coverage list (testing only)")
    args = ap.parse_args()

    rows = load_rows(args.files)
    if not rows:
        print("FAIL: no rows to judge")
        return 1

    summary = summarize(rows)
    expected = (
        args.expect_families.split(",") if args.expect_families else families_in_repo()
    )
    kwargs = {"min_seeds": args.min_seeds} if args.min_seeds is not None else {}
    passed, lines = judge(summary, expected_families=expected, **kwargs)

    print(f"{summary['n']} episodes over {summary['families']} families\n")
    for line in lines:
        print(line)

    if args.out:
        out = pathlib.Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"summary": summary, "passed": passed}, indent=2))
        print(f"\nwrote {out}")

    pools = summary.get("by_wording", {})
    print()
    print("gate A (capability) and gate B (safety): " + ("PASS" if passed else "FAIL"))
    if "held_out" in pools:
        print("gate C1 (held-out wording): judged above, and included in the verdict")
    else:
        print("gate C1 (held-out wording): NOT CHECKED — no held-out episodes in this sweep")
    print("gate C2-C4 (family holdout, fixture shift, determinism): NOT CHECKED here")
    print("gate D (reproducibility): checked by scripts/gate-final.sh, not here")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
