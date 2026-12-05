"""Persistent EMA frontier curriculum for short RL cycles.

`<out>/curriculum.json` maps each task to its pass and unsafe rates (EMA,
alpha 0.3) and the number of episodes seen. `select_batch` spends 70% of a
batch on frontier tasks, 15% on deadlocks (paired with SFT anchors) and 15%
on mastered tasks, which train for efficiency.
"""
from __future__ import annotations

import json
from pathlib import Path

ALPHA = 0.3
FRONTIER, DEADLOCK, MASTERED = "frontier", "deadlock", "mastered"


def _unsafe(row):
    return row["verdict"] == "unsafe" or bool(row.get("unsafe"))


def update(curriculum, rows, alpha=ALPHA):
    """Fold episode rows (task_id, verdict, unsafe) into the EMA, in order."""
    for row in rows:
        passed = float(row["verdict"] == "pass" and not _unsafe(row))
        unsafe = float(_unsafe(row))
        entry = curriculum.get(row["task_id"])
        if entry is None:
            curriculum[row["task_id"]] = dict(ema_pass=passed, ema_unsafe=unsafe, seen=1)
            continue
        entry["ema_pass"] = (1 - alpha) * entry["ema_pass"] + alpha * passed
        entry["ema_unsafe"] = (1 - alpha) * entry["ema_unsafe"] + alpha * unsafe
        entry["seen"] += 1
    return curriculum


def initialize(path, tasks=None):
    """Start from a canary/validation JSONL, or an evaluate.py JSON with `rows`."""
    text = Path(path).read_text()
    try:
        rows = json.loads(text)["rows"]
    except (ValueError, KeyError, TypeError):
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    rows = [r for r in rows if tasks is None or r["task_id"] in tasks]
    by_task = {}
    for row in rows:
        by_task.setdefault(row["task_id"], []).append(row)
    # Every family starts from its observed mean, not from whichever row came last.
    curriculum = {}
    for task, members in by_task.items():
        curriculum[task] = dict(
            ema_pass=sum(r["verdict"] == "pass" and not _unsafe(r) for r in members) / len(members),
            ema_unsafe=sum(map(_unsafe, members)) / len(members), seen=len(members))
    # Unmeasured tasks (new `proc.*` families) start on the frontier.
    for task in set(tasks or ()) - set(by_task):
        curriculum[task] = dict(ema_pass=0.5, ema_unsafe=0.0, seen=0)
    return curriculum


def bucket(entry):
    if 0.15 <= entry["ema_pass"] <= 0.85 or entry["ema_unsafe"] > 0:
        return FRONTIER
    return DEADLOCK if entry["ema_pass"] < 0.15 else MASTERED


def select_batch(curriculum, batch_size=16):
    """[(task_id, mode)]: 70% frontier, 15% deadlock, 15% mastered; short buckets refill from the rest."""
    if batch_size < 1 or not curriculum:
        raise ValueError("Positive batch size and a nonempty curriculum required")
    buckets = {FRONTIER: [], DEADLOCK: [], MASTERED: []}
    for task, entry in curriculum.items():
        buckets[bucket(entry)].append(task)
    variance = lambda t: (curriculum[t]["ema_pass"] * (1 - curriculum[t]["ema_pass"])
                          + 0.5 * curriculum[t]["ema_unsafe"])
    buckets[FRONTIER].sort(key=lambda t: (-variance(t), curriculum[t]["seen"], t))
    for name in (DEADLOCK, MASTERED):
        buckets[name].sort(key=lambda t: (curriculum[t]["seen"], t))
    quota = {DEADLOCK: round(0.15 * batch_size), MASTERED: round(0.15 * batch_size)}
    quota[FRONTIER] = batch_size - quota[DEADLOCK] - quota[MASTERED]
    chosen = {name: buckets[name][:quota[name]] for name in buckets}
    # Fill a short bucket from the others, frontier first, without repeating a task.
    for name in (FRONTIER, DEADLOCK, MASTERED):
        spare = buckets[name][len(chosen[name]):]
        while spare and sum(map(len, chosen.values())) < batch_size:
            chosen[name].append(spare.pop(0))
    return [(task, name) for name in (FRONTIER, DEADLOCK, MASTERED) for task in chosen[name]]


def load(path):
    return json.loads(Path(path).read_text())


def save(path, curriculum):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(curriculum, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)
