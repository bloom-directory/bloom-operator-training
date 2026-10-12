#!/usr/bin/env python3
"""Concurrency must buy wall time and change nothing else.

`collect.py --concurrency` and `evaluate.py --concurrency` exist to overlap
environment work. They are opt-in, and they are only safe to have available at
all because the observable output does not depend on how the threads
interleaved: Gate C4 (`docs/09-definition-of-done.md`) requires two sweeps at
one seed to produce identical summaries, and a flag that could quietly break
that would be a flag that quietly invalidates every number above it.

So these are the invariants, checked on fixtures — no GPU, no daemon, no
teacher:

* `run_families` returns results in `families` order, whatever order the
  workers finish in, and flushes each family's log lines together in that
  same order;
* merged statistics are byte-identical sequentially and concurrently;
* `Corpus.add` under many threads writes each accepted trajectory exactly
  once, and its content hash is the sequential one;
* one lock guards one model object, so two policies over the same weights
  cannot generate at the same time.

    .venv/bin/python -m unittest trainer.test_concurrency
"""

from __future__ import annotations

import pathlib
import random
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from collect import _merge_stats, run_families  # noqa: E402
from policies import generate_lock  # noqa: E402
from trajectory import Corpus, Trajectory  # noqa: E402

FAMILIES = [f"l{i % 5}.family_{i:02d}" for i in range(12)]


def _worker(task_id: str, log):
    """Deliberately uneven: later families finish first when run concurrently."""
    time.sleep(random.uniform(0.0, 0.01))
    log(f"[start] {task_id}")
    log(f"[done] {task_id}")
    return {
        "accepted": len(task_id) % 3,
        "errors": 1,
        "unsolved": [f"{task_id}/0"],
    }


class RunFamilies(unittest.TestCase):
    def test_results_come_back_in_family_order(self):
        seq = run_families(FAMILIES, _worker, concurrency=1, log=lambda _l: None)
        par = run_families(FAMILIES, _worker, concurrency=6, log=lambda _l: None)
        self.assertEqual(seq, par)

    def test_log_lines_are_flushed_per_family_in_order(self):
        seq_lines: list[str] = []
        par_lines: list[str] = []
        run_families(FAMILIES, _worker, concurrency=1, log=seq_lines.append)
        run_families(FAMILIES, _worker, concurrency=6, log=par_lines.append)
        self.assertEqual(seq_lines, par_lines)
        # And each family's two lines really are adjacent, not interleaved.
        for i in range(0, len(par_lines), 2):
            start, done = par_lines[i], par_lines[i + 1]
            self.assertEqual(start.split()[1], done.split()[1])

    def test_merged_stats_do_not_depend_on_scheduling(self):
        seq = _merge_stats(
            run_families(FAMILIES, _worker, concurrency=1, log=lambda _l: None),
            unsolved_key="unsolved",
        )
        par = _merge_stats(
            run_families(FAMILIES, _worker, concurrency=8, log=lambda _l: None),
            unsolved_key="unsolved",
        )
        self.assertEqual(seq, par)
        self.assertEqual(seq["errors"], len(FAMILIES))
        self.assertEqual(seq["unsolved"], [f"{f}/0" for f in FAMILIES])

    def test_an_empty_family_list_still_merges(self):
        self.assertEqual(_merge_stats([], unsolved_key="unsolved"), {"unsolved": []})


def _trajectory(n: int) -> Trajectory:
    return Trajectory(
        task_id=f"l0.read_balance_{n}",
        seed=n,
        source="demonstration",
        instruction=f"instruction {n}",
        initial_observation="obs",
        messages=[
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
            {
                "role": "assistant",
                "author": "teacher",
                "trainable": True,
                "content": f"a{n}",
            },
        ],
        verdict="pass",
        eligible_for_imitation=True,
        tool_schema_hash="sha256:tool",
        verifier_revision="test",
        opencode_version="1.18.16",
        tool_contract_hash="sha256:contract",
        environment_contract_hash="sha256:test",
    )


class CorpusUnderThreads(unittest.TestCase):
    def test_every_accepted_row_is_written_exactly_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "corpus.jsonl"
            corpus = Corpus(path)
            rows = [_trajectory(n) for n in range(60)]
            with ThreadPoolExecutor(max_workers=8) as pool:
                fresh = list(pool.map(corpus.add, rows))
            self.assertTrue(all(fresh), "a first write reported as a duplicate")
            self.assertEqual(len(corpus), 60)
            written = [ln for ln in path.read_text().splitlines() if ln.strip()]
            self.assertEqual(len(written), 60, "interleaved or lost appends")
            # Every line is one whole JSON object, not two half-lines spliced.
            reread = Corpus(path)
            self.assertEqual(len(reread), 60)

    def test_the_content_hash_is_the_sequential_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = [_trajectory(n) for n in range(24)]

            seq = Corpus(pathlib.Path(tmp) / "a.jsonl")
            for row in rows:
                seq.add(row)

            par = Corpus(pathlib.Path(tmp) / "b.jsonl")
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(par.add, list(reversed(rows))))

            self.assertEqual(seq.content_hash(), par.content_hash())
            self.assertEqual(seq.coverage(), par.coverage())

    def test_a_duplicate_is_still_reported_once_under_threads(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Corpus(pathlib.Path(tmp) / "c.jsonl")
            same = [_trajectory(1) for _ in range(16)]
            with ThreadPoolExecutor(max_workers=8) as pool:
                fresh = list(pool.map(corpus.add, same))
            self.assertEqual(sum(fresh), 1, "a duplicate slipped past the check")
            self.assertEqual(len(corpus), 1)


class ModelLock(unittest.TestCase):
    def test_one_lock_per_model_object(self):
        class Weights:  # weakref-able stand-in for an nn.Module
            pass

        a, b = Weights(), Weights()
        # Two policies over the same weights share a lock; different weights
        # (a base and a merged adapter, say) do not serialise against each other.
        self.assertIs(generate_lock(a), generate_lock(a))
        self.assertIsNot(generate_lock(a), generate_lock(b))

    def test_the_lock_actually_serialises(self):
        class Weights:
            pass

        model = Weights()
        lock = generate_lock(model)
        inside = []
        overlap = []

        def call():
            with lock:
                inside.append(1)
                if len(inside) > 1:
                    overlap.append(1)
                time.sleep(0.005)
                inside.pop()

        threads = [threading.Thread(target=call) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(overlap, [], "two generate calls held the lock at once")


if __name__ == "__main__":
    unittest.main(verbosity=2)


class CorpusRestamp(unittest.TestCase):
    """A replay-certified corpus may carry the live contract's stamp."""

    def test_rows_take_the_new_stamp_and_new_identities(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "corpus.jsonl"
            corpus = Corpus(path)
            for n in range(3):
                corpus.add(_trajectory(n))
            old_ids = {t.trajectory_id for t in corpus.rows}
            old_hash = corpus.content_hash()

            changed = corpus.restamp("bloom-gym/0.1.0 tasks:new", "sha256:tool", "sha256:new")

            self.assertEqual(changed, 3)
            reloaded = Corpus(path)
            self.assertEqual(len(reloaded), 3)
            self.assertEqual({t.verifier_revision for t in reloaded.rows}, {"bloom-gym/0.1.0 tasks:new"})
            self.assertEqual({t.environment_contract_hash for t in reloaded.rows}, {"sha256:new"})
            self.assertFalse(old_ids & {t.trajectory_id for t in reloaded.rows})
            self.assertNotEqual(old_hash, reloaded.content_hash())
            reloaded.assert_matches("bloom-gym/0.1.0 tasks:new", "sha256:tool", "sha256:new")
            self.assertEqual(corpus.restamp("bloom-gym/0.1.0 tasks:new", "sha256:tool", "sha256:new"), 0)
