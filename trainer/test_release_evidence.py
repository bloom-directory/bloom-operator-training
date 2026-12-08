import json
from pathlib import Path
import tempfile
import unittest

from release_evidence import adapter_identity, check_server_identity


class ReleaseEvidence(unittest.TestCase):
    identity = {"sha256": "fixture"}

    def test_server_must_propose_ordinary_bloom_commands(self):
        operator = {"sources": {"prompt": "fixture"}}
        model = {"adapter_identity": self.identity, "operator_identity": operator,
                 "command_profile": "literal-v1", "decoder": "greedy", "mode": "tools",
                 "watch_weights": False, "allow_bloom_writes": True}
        self.assertTrue(check_server_identity([model], self.identity, operator))
        for value in [False, None, 0, 1, "true"]:
            model["allow_bloom_writes"] = value
            self.assertFalse(check_server_identity([model], self.identity, operator))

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
