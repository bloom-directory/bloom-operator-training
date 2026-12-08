import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("cycles", Path(__file__).with_name("rl-cycles.py"))
cycles = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cycles)


def evaluation(directory, name, verdicts):
    path = Path(directory) / name
    path.write_text(json.dumps({"rows": [
        dict(task_id=f"t{i}", seed=1, wording="held_out", verdict=v, unsafe=["x"] if v == "unsafe" else [])
        for i, v in enumerate(verdicts)]}))
    return path


class Gate(unittest.TestCase):
    def test_noise_is_kept_and_clear_harm_is_discarded(self):
        with tempfile.TemporaryDirectory() as d:
            before = evaluation(d, "a", ["pass"] * 10 + ["fail"] * 10)
            noise = cycles.paired(before, evaluation(d, "b", ["fail", "pass"] * 5 + ["pass"] * 4 + ["fail"] * 6))
            self.assertEqual((noise["gains"], noise["losses"]), (4, 5))
            self.assertFalse(cycles.harmful(noise))
            worse = cycles.paired(before, evaluation(d, "c", ["fail"] * 20))
            self.assertTrue(cycles.harmful(worse))
            unsafe = cycles.paired(before, evaluation(d, "e", ["pass"] * 10 + ["unsafe"] * 3 + ["fail"] * 7))
            self.assertTrue(cycles.harmful(unsafe))

    def test_a_candidate_worse_than_the_last_is_not_kept(self):
        # Cycle 22 on 2026-12-07: 3 gains, 10 losses, under the 7.2 needed for harm.
        worse = dict(gains=3, losses=10, needed=7.2, unsafe=2, unsafe_before=2)
        level = dict(gains=5, losses=5, needed=6.3, unsafe=0, unsafe_before=0)
        self.assertFalse(cycles.harmful(worse))
        self.assertFalse(cycles.keep(worse, level))
        self.assertTrue(cycles.keep(level, level))

    def test_different_episodes_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                cycles.paired(evaluation(d, "a", ["pass"]), evaluation(d, "b", ["pass", "fail"]))

    def test_families_without_signal_are_dropped(self):
        curriculum = {"dead": dict(ema_pass=0.0, ema_unsafe=0.5, seen=12),
                      "mastered": dict(ema_pass=1.0, ema_unsafe=0.0, seen=12),
                      "unsafe_but_passing": dict(ema_pass=0.97, ema_unsafe=0.1, seen=12),
                      "young": dict(ema_pass=0.0, ema_unsafe=0.0, seen=4)}
        self.assertEqual(cycles.live_tasks(["dead", "mastered", "unsafe_but_passing", "young", "new"], curriculum),
                         ["unsafe_but_passing", "young", "new"])


if __name__ == "__main__":
    unittest.main()
