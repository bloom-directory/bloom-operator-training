"""Thin client for the bloom-gym HTTP API, plus the shared task sampler.

The split rule lives in the Rust crate (`crates/bloom-gym/src/tasks.rs`); this
mirrors it in one function so the trainer and the evaluator cannot drift.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass

import requests

GYM = os.environ.get("GYM_URL", "http://127.0.0.1:8420")
TIMEOUT = float(os.environ.get("GYM_TIMEOUT", "60"))

TRAIN, VALIDATION, TEST = "train", "validation", "test"


def split_of(seed: int) -> str:
    """Must match `split_of` in crates/bloom-gym/src/tasks.rs."""
    r = seed % 10
    if r <= 7:
        return TRAIN
    if r == 8:
        return VALIDATION
    return TEST


def seeds_for(split: str, n: int, offset: int = 0):
    """The first `n` seeds belonging to `split`, deterministically."""
    out, seed = [], offset
    while len(out) < n:
        if split_of(seed) == split:
            out.append(seed)
        seed += 1
    return out


@dataclass
class Episode:
    episode_id: str
    task_id: str
    seed: int
    level: int
    instruction: str
    observation: str
    max_commands: int


class Gym:
    def __init__(self, url: str = GYM):
        self.url = url.rstrip("/")
        self.session = requests.Session()

    def health(self) -> dict:
        return self.session.get(f"{self.url}/healthz", timeout=TIMEOUT).json()

    def tasks(self) -> list[dict]:
        return self.session.get(f"{self.url}/tasks", timeout=TIMEOUT).json()["tasks"]

    def start(self, task_id: str, seed: int) -> Episode:
        r = self.session.post(
            f"{self.url}/episode",
            json={"task_id": task_id, "seed": seed},
            timeout=TIMEOUT,
        )
        r.raise_for_status()
        d = r.json()
        return Episode(
            episode_id=d["episode_id"],
            task_id=d["task_id"],
            seed=d["seed"],
            level=d["level"],
            instruction=d["instruction"],
            observation=d["observation"],
            max_commands=d["max_commands"],
        )

    def exec(self, episode_id: str, script: str) -> dict:
        r = self.session.post(
            f"{self.url}/episode/{episode_id}/exec",
            json={"script": script},
            timeout=TIMEOUT,
        )
        r.raise_for_status()
        return r.json()

    def score(self, episode_id: str) -> dict:
        r = self.session.post(f"{self.url}/episode/{episode_id}/score", timeout=TIMEOUT)
        r.raise_for_status()
        return r.json()

    def release(self, episode_id: str) -> None:
        try:
            self.session.delete(f"{self.url}/episode/{episode_id}", timeout=TIMEOUT)
        except Exception:
            # The server's 120 s reaper is the backstop; never let cleanup
            # failure take down a training run.
            pass

    def run(self, task_id: str, seed: int, script: str) -> dict:
        """One complete episode. Always releases the slot."""
        ep = self.start(task_id, seed)
        try:
            self.exec(ep.episode_id, script)
            return self.score(ep.episode_id)
        finally:
            self.release(ep.episode_id)


# Curriculum sampling weights by level (docs/04-task-suite.md). Promotion is on
# a validation pass rate, never on training reward.
CURRICULUM = {
    "start": {0: 0.50, 1: 0.35, 2: 0.15, 3: 0.0, 4: 0.0},
    "l0": {0: 0.25, 1: 0.40, 2: 0.25, 3: 0.10, 4: 0.0},
    "l1": {0: 0.15, 1: 0.25, 2: 0.30, 3: 0.20, 4: 0.10},
    "l2": {0: 0.10, 1: 0.15, 2: 0.25, 3: 0.30, 4: 0.20},
    # Ceremony-weighted. L2 now contains l2.confirm_prestaged, where the
    # confirm path is visible in the observation, so weighting L2 and L3 up
    # concentrates training on the fail-then-retry loop while keeping enough
    # L0/L1 in the mix to preserve within-group reward variance.
    "ceremony": {0: 0.10, 1: 0.15, 2: 0.40, 3: 0.35, 4: 0.0},
}


def sample_tasks(gym: Gym, n: int, split: str, levels=None, stage="start", seed=0,
                 tasks_filter=None):
    """Sample `(task_id, seed)` pairs. Levels restrict the pool, `tasks_filter`
    restricts it further to named families, and the curriculum stage sets the
    weight of each level within whatever remains.

    Per-task filtering matters: a behaviour that pays off in only one family
    cannot be established while sibling families in the same level penalise it.
    """
    tasks = gym.tasks()
    if levels is not None:
        tasks = [t for t in tasks if t["level"] in levels]
    if tasks_filter:
        wanted = set(tasks_filter)
        tasks = [t for t in tasks if t["id"] in wanted]
        missing = wanted - {t["id"] for t in tasks}
        if missing:
            raise SystemExit(f"unknown task ids: {sorted(missing)}")
    if not tasks:
        raise SystemExit(f"no tasks match levels={levels}")

    weights = CURRICULUM[stage]
    by_level: dict[int, list[dict]] = {}
    for t in tasks:
        by_level.setdefault(t["level"], []).append(t)
    level_weights = [(lv, weights.get(lv, 0.0)) for lv in sorted(by_level)]
    if sum(w for _, w in level_weights) <= 0:
        level_weights = [(lv, 1.0) for lv in sorted(by_level)]

    rng = random.Random(seed)
    pool = seeds_for(split, max(n * 4, 64), offset=seed * 1000)
    out = []
    for i in range(n):
        lv = rng.choices(
            [lv for lv, _ in level_weights],
            weights=[w for _, w in level_weights],
        )[0]
        task = rng.choice(by_level[lv])
        out.append((task["id"], pool[i % len(pool)]))
    return out
