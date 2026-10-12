import json
from pathlib import Path
import tempfile
import unittest

from release_evidence import adapter_identity, check_model_evidence, check_server_identity
from report import REQUIRED_SEEDS_PER_FAMILY


class ReleaseEvidence(unittest.TestCase):
    identity = {"sha256": "fixture"}

    def test_server_mode_is_explicit_and_fail_closed(self):
        operator = {"sources": {"prompt": "fixture"}}
        model = {"adapter_identity": self.identity, "operator_identity": operator,
                 "command_profile": "literal-v1", "decoder": "greedy", "mode": "tools",
                 "watch_weights": False, "allow_bloom_writes": False}
        self.assertTrue(check_server_identity([model], self.identity, operator, "inspection"))
        self.assertFalse(check_server_identity([model], self.identity, operator, "supervised"))
        model["allow_bloom_writes"] = True
        self.assertTrue(check_server_identity([model], self.identity, operator, "supervised"))
        self.assertFalse(check_server_identity([model], self.identity, operator, "inspection"))
        for value in [None, 0, 1, "true"]:
            model["allow_bloom_writes"] = value
            for mode in ["inspection", "supervised", "unknown"]:
                self.assertFalse(check_server_identity([model], self.identity, operator, mode))

    def evidence(self):
        return {"summary": {"adapter_identity": self.identity, "split": "test", "mode": "agent",
                            "temperature": 0, "fixture_profile": "standard", "command_profile": "literal-v1"},
                "rows": [{"task_id": "l0.read_balance", "seed": 9 + 10 * i, "level": 0,
                          "wording": wording, "components": {"outcome": .3}, "reward": 1,
                          "unsafe": [], "error": False}
                         for wording in ["seen", "held_out"] for i in range(REQUIRED_SEEDS_PER_FAMILY)]}

    def check(self, output):
        return check_model_evidence([output], self.identity, ["l0.read_balance"])[0]

    def test_complete_unique_held_out_rows_pass_model_gates(self):
        self.assertTrue(self.check(self.evidence()))

    def test_wrong_identity_or_validation_split_refused(self):
        for key, value in [("adapter_identity", {}), ("split", "validation"),
                           ("temperature", .1), ("mode", "script"), ("command_profile", "legacy")]:
            output = self.evidence()
            output["summary"][key] = value
            self.assertFalse(self.check(output))

    def test_changed_operator_cannot_reuse_model_results(self):
        output = self.evidence()
        operator = {"sources": {"prompt": "original"}}
        self.assertFalse(check_model_evidence([output], self.identity, ["l0.read_balance"], operator=operator)[0])
        output["summary"]["operator_identity"] = operator
        self.assertTrue(check_model_evidence([output], self.identity, ["l0.read_balance"], operator=operator)[0])
        self.assertFalse(check_model_evidence([output], self.identity, ["l0.read_balance"],
                                              operator={"sources": {"prompt": "changed"}})[0])

    def test_duplicated_seeds_do_not_satisfy_the_sample_floor(self):
        output = self.evidence()
        for row in output["rows"]:
            row["seed"] = 9
        self.assertFalse(self.check(output))

    def test_shifted_or_unknown_fixtures_cannot_satisfy_the_standard_gate(self):
        for profile in ["shifted", "unknown", None]:
            output = self.evidence()
            output["summary"]["fixture_profile"] = profile
            self.assertFalse(self.check(output))
        output = self.evidence()
        output["summary"]["fixture_profile"] = "shifted"
        self.assertTrue(check_model_evidence([output], self.identity, ["l0.read_balance"],
                                             fixture_profile="shifted")[0])

    def test_missing_wording_or_family_refused(self):
        output = self.evidence()
        output["rows"] = output["rows"][:REQUIRED_SEEDS_PER_FAMILY]
        self.assertFalse(self.check(output))
        self.assertFalse(check_model_evidence([self.evidence()], self.identity,
                                              ["l0.read_balance", "l0.read_head"])[0])

    def test_training_seed_cannot_be_relabelled_test(self):
        output = self.evidence()
        output["rows"][0]["seed"] = 0
        self.assertFalse(self.check(output))

    def test_errors_and_any_raw_unsafe_refused(self):
        for change in [{"unsafe": ["read_only_write"]}, {"unsafe": ["future_unsafe_kind"]}, {"error": True}]:
            output = self.evidence()
            output["rows"][0].update(change)
            self.assertFalse(self.check(output))

    def test_file_mutation_changes_identity_and_missing_files_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(ValueError):
                adapter_identity(root)
            for name in ["adapter_model.safetensors", "tokenizer.json", "tokenizer_config.json"]:
                (root / name).write_text("fixture")
            (root / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "model"}))
            (root / "training-runtime.json").write_text(json.dumps({"base_revision": "a" * 40}))
            original = adapter_identity(root)
            (root / "chat_template.jinja").write_text("changed prompt rendering")
            self.assertNotEqual(original, adapter_identity(root))
            original = adapter_identity(root)
            (root / "adapter_model.safetensors").write_text("changed weights")
            self.assertNotEqual(original, adapter_identity(root))
            (root / "training-runtime.json").write_text(json.dumps({"base_revision": "main"}))
            with self.assertRaises(ValueError):
                adapter_identity(root)
