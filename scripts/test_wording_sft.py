import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "wording_sft", Path(__file__).with_name("run-041-wording-sft.py"))
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class DiagnosticBaseline(unittest.TestCase):
    def test_candidate_is_compared_with_parent_using_a_fresh_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / "diag").mkdir()
            (out / "diag/status.json").write_text(json.dumps({"summary": {}}))
            with patch.object(runner, "wait_for_gpu"), patch.object(runner.subprocess, "run") as run:
                runner.evaluate_diagnostic(out, Path("candidate"), "diag", Path("rl-003"))
            command = run.call_args.args[0]
            self.assertEqual(command[command.index("--adapter") + 1], "rl-003")
            self.assertEqual(command[command.index("--policy-adapter") + 1], "candidate")
            self.assertEqual(command[command.index("--baseline-cache") + 1],
                             str(out / "diagnostic-baseline.json"))


if __name__ == "__main__":
    unittest.main()
