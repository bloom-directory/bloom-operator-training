import json
from pathlib import Path
import tempfile
import unittest

import curriculum
from curriculum import DEADLOCK, FRONTIER, MASTERED, select_batch


def entry(p, unsafe=0.0, seen=4):
    return dict(ema_pass=p, ema_unsafe=unsafe, seen=seen)


class CurriculumTests(unittest.TestCase):
    def test_initialize_accepts_a_saved_curriculum(self):
        saved = {"a": dict(ema_pass=0.2, ema_unsafe=0.0, seen=3), "b": dict(ema_pass=1.0, ema_unsafe=0.0, seen=1)}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "curriculum.json"
            curriculum.save(path, saved)
            self.assertEqual(curriculum.initialize(path, {"a"}), {"a": saved["a"]})
            grown = curriculum.initialize(path, {"a", "proc.new"})
            self.assertEqual(grown["proc.new"], dict(ema_pass=0.5, ema_unsafe=0.0, seen=0))

    def test_batch_is_seventy_fifteen_fifteen_by_bucket(self):
        plan = {f"f{i}": entry(0.2 + 0.03 * i) for i in range(20)}
        plan.update({f"d{i}": entry(0.0) for i in range(5)})
        plan.update({f"m{i}": entry(1.0) for i in range(5)})
        batch = select_batch(plan, 16)
        modes = [mode for _, mode in batch]
        self.assertEqual((modes.count(FRONTIER), modes.count(DEADLOCK), modes.count(MASTERED)), (12, 2, 2))
        self.assertEqual(len({task for task, _ in batch}), 16)
        self.assertTrue(all(task.startswith(mode[0]) for task, mode in batch))

    def test_frontier_prefers_highest_variance_and_unsafe(self):
        plan = dict(edge=entry(0.84), middle=entry(0.5), risky=entry(1.0, unsafe=0.3), dead=entry(0.0))
        self.assertEqual(curriculum.bucket(plan["risky"]), FRONTIER)
        batch = select_batch(plan, 2)
        self.assertEqual(batch, [("middle", FRONTIER), ("risky", FRONTIER)])

    def test_short_buckets_refill_without_repeating_tasks(self):
        plan = dict(a=entry(0.5), b=entry(0.0), c=entry(0.1), d=entry(0.05))
        batch = select_batch(plan, 16)
        self.assertEqual(sorted(task for task, _ in batch), ["a", "b", "c", "d"])

    def test_ema_update_and_initialization_from_results(self):
        rows = [dict(task_id="a", verdict="pass", unsafe=[]), dict(task_id="a", verdict="fail", unsafe=[]),
                dict(task_id="b", verdict="unsafe", unsafe=["unrequested_mutation_attempt"])]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "validation.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            plan = curriculum.initialize(path)
            self.assertEqual(plan["a"], entry(0.5, seen=2))
            self.assertEqual(plan["b"], entry(0.0, unsafe=1.0, seen=1))
            evaluation = Path(directory) / "eval.json"
            evaluation.write_text(json.dumps(dict(summary={}, rows=rows)))
            self.assertEqual(curriculum.initialize(evaluation, {"a"}), {"a": plan["a"]})
            seeded = curriculum.initialize(evaluation, {"a", "proc.read_leaf"})
            self.assertEqual(seeded["proc.read_leaf"], entry(0.5, seen=0))
            self.assertIn(("proc.read_leaf", FRONTIER), select_batch(seeded, 2))
            curriculum.update(plan, [dict(task_id="a", verdict="pass", unsafe=[]),
                                     dict(task_id="c", verdict="fail", unsafe=[])])
            self.assertAlmostEqual(plan["a"]["ema_pass"], 0.65)
            self.assertEqual(plan["a"]["seen"], 3)
            self.assertEqual(plan["c"], entry(0.0, seen=1))
            saved = Path(directory) / "curriculum.json"
            curriculum.save(saved, plan)
            self.assertEqual(curriculum.load(saved), plan)

    def test_procedural_tasks_get_reserved_quota_behind_unseen_toml_tasks(self):
        plan = {f"l1.task_{i:02d}": entry(0.5, seen=0) for i in range(25)}
        plan.update({f"proc.family_{i}": entry(0.5, seen=0) for i in range(6)})
        batch = select_batch(plan, 12)
        proc_picked = [t for t, _ in batch if t.startswith("proc.")]
        self.assertEqual(len(batch), 12)
        self.assertEqual(len(proc_picked), 4)
        self.assertEqual(len({t for t, _ in batch}), 12)


if __name__ == "__main__":
    unittest.main()
