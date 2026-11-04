import copy
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import threading

spec = importlib.util.spec_from_file_location("baseline", Path(__file__).with_name("run-operator-baseline.py"))
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)


class FrozenComparison(unittest.TestCase):
    def test_agent_rows_keep_metrics_without_becoming_environment_errors(self):
        import evaluate
        episode = SimpleNamespace(episode_id="ep", task_id="read", seed=9, level=1, wording="held_out")
        gym = SimpleNamespace(start=lambda *args: episode, release=lambda *args: None)
        policy = SimpleNamespace(usage=threading.local())
        def run(*args, **kwargs):
            policy.usage.input_tokens, policy.usage.output_tokens = 100, 20
            return SimpleNamespace(infrastructure_failed=False, score={"reward": 1, "verdict": "pass"},
                                   messages=[], steps=1, stopped="final")
        with patch.object(evaluate, "run_episode", side_effect=run):
            rows = evaluate.run_agent_mode(gym, [("read", 9)], ["held_out"], policy,
                                          SimpleNamespace(max_turns=0), log=lambda *args: None)
        self.assertFalse(rows[0]["error"])
        self.assertEqual((rows[0]["input_tokens"], rows[0]["output_tokens"]), (100, 20))

    def test_a_new_adapter_keeps_the_original_measurement(self):
        original = dict(source_commit="frozen", gym_sha256="original", operator={"prompt": "old"},
                        services={"machine": "0.4.2"}, adapter="rl-003")
        baseline.paired_inputs({**original, "adapter": "rl-005"}, original)
        for key in ("source_commit", "gym_sha256", "operator", "services"):
            changed = copy.deepcopy(original)
            changed[key] = "changed"
            with self.subTest(key=key), self.assertRaises(ValueError):
                baseline.paired_inputs(changed, original)


if __name__ == "__main__":
    unittest.main()
