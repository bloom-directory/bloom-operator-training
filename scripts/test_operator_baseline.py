import copy
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("baseline", Path(__file__).with_name("run-operator-baseline.py"))
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)


class FrozenComparison(unittest.TestCase):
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
