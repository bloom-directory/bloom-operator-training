"""Regression coverage for biased correction probes and repeated memory work."""
from types import SimpleNamespace
import unittest

from collect import correction_seeds
from gym import TRAIN, split_of, training_wordings, wording_index
from sft import memory_check_batches, _count_steps


class CorrectionSelection(unittest.TestCase):
    def test_explicit_failures_are_corrected_without_replacing_their_instances(self):
        task = 'l1.checksum_address'
        plan = {task: [6100013, 6100025]}
        self.assertEqual(correction_seeds(task, 99, 0, plan), plan[task])
        self.assertEqual(correction_seeds('l0.read_balance', 99, 0, plan), [])
        for seeds in ([74018], [1240019], [6100013, 6100013], [-1]):
            with self.assertRaises(ValueError):
                correction_seeds(task, 1, 0, {task: seeds})

    def test_small_probes_reach_later_wordings_and_stay_reproducible(self):
        task = 'l1.checksum_address'
        pool = len(training_wordings(task))
        reached = set()
        for offset in range(4200000, 4200010):
            seeds = correction_seeds(task, 4, offset)
            self.assertEqual(seeds, correction_seeds(task, 4, offset))
            self.assertTrue(all(split_of(seed) == TRAIN for seed in seeds))
            wordings = {wording_index(task, seed, pool) for seed in seeds}
            self.assertEqual(len(wordings), 4)
            reached.update(wordings)
        self.assertEqual(reached, set(range(pool)))

    def test_a_full_round_covers_each_wording_before_repeating(self):
        task = 'l1.find_policy'
        pool = len(training_wordings(task))
        seeds = correction_seeds(task, pool + 3, 4300000)
        self.assertEqual(len(seeds), pool + 3)
        self.assertEqual(len(set(seeds)), len(seeds))
        self.assertEqual({wording_index(task, seed, pool) for seed in seeds[:pool]}, set(range(pool)))


class MemoryWork(unittest.TestCase):
    def test_long_trajectory_needs_one_batch_per_probe_epoch(self):
        examples = [SimpleNamespace(input_ids=[1] * 8000, n_label_tokens=1200, votes=20)]
        batches = memory_check_batches(examples, [[0]], 8, 9216)
        self.assertEqual(batches, [[0]])
        self.assertEqual(_count_steps(batches, 8, examples), 1)

    def test_probe_keeps_context_and_completion_extremes_and_accumulates(self):
        examples = [SimpleNamespace(input_ids=[1] * n, n_label_tokens=labels, votes=1)
                    for n, labels in [(100, 1), (80, 2), (80, 2), (30, 20)]]
        batches = memory_check_batches(examples, [[0], [1, 2], [3]], 8, 100)
        self.assertTrue(all(batch in batches for batch in [[0], [1, 2], [3]]))
        self.assertGreaterEqual(sum(len(batch) for batch in batches), 8)
        self.assertEqual(_count_steps(batches, 8, examples), 1)
