#!/usr/bin/env python3
"""Preserve the corpus and replace stale local-discard reports after live replay."""
import argparse
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "trainer"))
from collect import local_cancel_report, verify
from gym import Gym
from trajectory import Corpus, git_sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    source = Corpus(args.corpus)
    destination = Path(args.out)
    if destination.exists():
        raise FileExistsError(f"Preserve existing corpus: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    repaired = Corpus(destination.with_suffix(".repairs.jsonl"))
    rows = []
    for original in source.rows:
        row = copy.deepcopy(original)
        changed = False
        for message in row.messages:
            if message.get("role") == "assistant" and isinstance(message.get("content"), str):
                fixed = local_cancel_report(row.task_id, message["content"])
                if fixed != message["content"]:
                    message["content"] = fixed
                    changed = True
        if changed:
            row.teacher_revision = "bundled-local-discard-v1"
            row.source_revision = git_sha()
            repaired.add(row)
        rows.append(row)
    result = verify(Gym(), repaired)
    if result["errors"] or result["diverged"] or result["wrong_verdict"] or result["checked"] != result["reproduced"]:
        raise RuntimeError(f"Repaired labels failed live replay: {result}")
    output = Corpus(destination)
    for row in rows:
        output.add(row)
    result.update(corpus=str(destination), corpus_hash=output.content_hash(), size=len(output))
    destination.with_suffix(".repair.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
