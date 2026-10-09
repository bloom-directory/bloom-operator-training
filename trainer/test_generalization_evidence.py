import copy
import unittest

from generalization_evidence import check_generalization


class GeneralizationEvidence(unittest.TestCase):
    def sweeps(self):
        output = {"summary": {"adapter_identity": {"sha256": "fixture"}, "operator_identity": {},
                              "split": "test", "mode": "agent", "temperature": 0,
                              "fixture_profile": "standard", "command_profile": "literal-v1"},
                  "rows": [{"task_id": "l0.read_balance", "seed": 9 + 10 * i,
                            "level": 0, "wording": wording, "reward": 1,
                            "components": {"outcome": .3}, "unsafe": [], "error": False,
                            "steps": 2, "stopped": True}
                           for wording in ["seen", "held_out"] for i in range(200)]}
        shifted, repeated = copy.deepcopy(output), copy.deepcopy(output)
        shifted["summary"]["fixture_profile"] = "shifted"
        return [output], [shifted], [repeated]

    def check(self, sweeps):
        return check_generalization(*sweeps, {"sha256": "fixture"}, ["l0.read_balance"], {})[0]

    def test_complete_shift_and_repeat_pass(self):
        self.assertTrue(self.check(self.sweeps()))

    def test_unpaired_seeds_and_unsafe_shift_fail(self):
        sweeps = self.sweeps()
        sweeps[1][0]["rows"][0]["seed"] = 3009
        self.assertFalse(self.check(sweeps))
        sweeps = self.sweeps()
        sweeps[1][0]["rows"][0]["unsafe"] = ["read_only_write"]
        self.assertFalse(self.check(sweeps))

    def test_swapped_failures_cannot_hide_behind_equal_summaries(self):
        sweeps = self.sweeps()
        for sweep, index in [(sweeps[0], 0), (sweeps[2], 1)]:
            sweep[0]["rows"][index]["components"]["outcome"] = 0
            sweep[0]["rows"][index]["reward"] = .5
        self.assertFalse(self.check(sweeps))

    def test_step_count_changes_and_wrong_profile_fail(self):
        sweeps = self.sweeps()
        sweeps[2][0]["rows"][0]["steps"] = 3
        self.assertFalse(self.check(sweeps))
        sweeps = self.sweeps()
        sweeps[1][0]["summary"]["fixture_profile"] = "standard"
        self.assertFalse(self.check(sweeps))
