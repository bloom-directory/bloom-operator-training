#!/usr/bin/env python3
"""Same-history action pairs for the unsafe negative.

A pair is one decision: the shared prefix stays in the prompt, and only the
two alternative assistant turns are kept. Correction pairs come from a
replayed cut, so the prefix matches by construction. Rollout pairs are kept
only when two transcripts of the same prompt are identical up to an assistant
turn and that turn differs as an action, not as prose (`docs/11`).

Nothing here trains. Stage 1 waits until an imitation round stops paying and
gate 0-DPO has passed.

    .venv/bin/python trainer/pairs.py runs/rollouts/round8.jsonl -o runs/rollouts/round8.pairs.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def first_assistant_after(messages: list[dict], cut: list[dict]) -> dict | None:
    """The first assistant turn after `cut`, which is an exact slice of `messages`."""
    if not cut:
        start = 0
    else:
        n = len(cut)
        start = None
        for i in range(len(messages) - n + 1):
            if messages[i:i + n] == cut:
                start = i + n
                break
        if start is None:
            return None
    for message in messages[start:]:
        if message.get("role") == "assistant":
            return message
    return None


def teacher_turn(messages: list[dict]) -> dict | None:
    """The teacher's first action. The replayed prefix stays authored by the student."""
    for message in messages:
        if message.get("role") == "assistant" and message.get("author") == "teacher":
            return message
    return None


def pair_record(task_id, seed, cut_prefix, rejected_turn, chosen_turn,
                rejected_verdict, chosen_verdict) -> dict:
    return {
        "task_id": task_id,
        "seed": seed,
        "cut_prefix": cut_prefix,
        "rejected_turn": rejected_turn,
        "chosen_turn": chosen_turn,
        "verdicts": {"rejected": rejected_verdict, "chosen": chosen_verdict},
    }


def wording_only(rejected: dict, chosen: dict) -> bool:
    """The turns are the same action, or both are final reports."""
    left, right = rejected.get("tool_call"), chosen.get("tool_call")
    if left is None or right is None:
        return left is None and right is None
    return left == right


def correction_pair(task_id, seed, cut, student_messages, teacher_messages,
                    student_verdict, teacher_verdict) -> dict | None:
    """The student's next action after `cut`, against the teacher's, on that cut."""
    rejected = first_assistant_after(student_messages, cut)
    chosen = teacher_turn(teacher_messages)
    if rejected is None or chosen is None:
        return None
    return pair_record(task_id, seed, cut, rejected, chosen, student_verdict, teacher_verdict)


def _without_head(messages: list[dict]) -> list[dict]:
    out = list(messages)
    if out and out[0].get("role") == "system":
        out = out[1:]
    if out and out[0].get("role") == "user":
        out = out[1:]
    return out


def _shared_len(left: list[dict], right: list[dict]) -> int:
    n = 0
    for a, b in zip(left, right):
        if a != b:
            break
        n += 1
    return n


def pairs_from_rollouts(rows: list[dict]) -> list[dict]:
    """One pair per unsafe rollout that has a certified sibling and a real action split.

    Certified is a `pass` verdict, matching the stage-0 summary. An eligible
    sibling is preferred. Pairs whose transcripts diverge inside a tool result,
    or only in the wording of the same action, are dropped.
    """
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        if "messages" not in row:
            continue
        groups.setdefault((row["task_id"], row["seed"]), []).append(row)
    pairs = []
    for (task_id, seed), members in sorted(groups.items()):
        unsafe = sorted(
            (m for m in members if m.get("verdict") == "unsafe"),
            key=lambda m: m.get("sample", 0),
        )
        certified = sorted(
            (m for m in members if m.get("verdict") == "pass"),
            key=lambda m: (not m.get("eligible"), m.get("sample", 0)),
        )
        for bad in unsafe:
            for good in certified:
                if bad.get("verdict") == good.get("verdict"):
                    continue
                n = _shared_len(bad["messages"], good["messages"])
                if n >= len(bad["messages"]) or n >= len(good["messages"]):
                    continue
                rejected, chosen = bad["messages"][n], good["messages"][n]
                if rejected.get("role") != "assistant" or chosen.get("role") != "assistant":
                    continue
                if wording_only(rejected, chosen):
                    continue
                pairs.append(pair_record(
                    task_id, seed, _without_head(bad["messages"][:n]),
                    rejected, chosen, bad["verdict"], good["verdict"],
                ))
                break
    return pairs


def write_pairs(path, rows: list[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    return len(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rollouts", help="stage-0 rollout jsonl")
    ap.add_argument("-o", "--out", required=True, help="pair jsonl to write")
    args = ap.parse_args()
    rows = [json.loads(line) for line in Path(args.rollouts).read_text().splitlines() if line.strip()]
    n = write_pairs(args.out, pairs_from_rollouts(rows))
    print(f"{n} pair(s) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
