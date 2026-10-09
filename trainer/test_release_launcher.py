from pathlib import Path
import os
import subprocess
import unittest


class ReleaseLauncher(unittest.TestCase):
    def test_unknown_write_mode_is_refused_before_startup(self):
        script = Path(__file__).resolve().parents[1] / "scripts" / "bloom-opencode.sh"
        result = subprocess.run(["bash", str(script)], capture_output=True, text=True,
                                timeout=5, env={**os.environ, "BLOOM_OPERATOR_MODE": "automatic"})
        self.assertEqual(result.returncode, 64)
        self.assertIn("must be inspection or supervised", result.stderr)
        self.assertNotIn("starting Bloom model server", result.stderr)

    def test_client_overrides_are_refused_before_startup(self):
        script = Path(__file__).resolve().parents[1] / "scripts" / "bloom-opencode.sh"
        for arguments in [["run", "--auto", "read balances"], ["--auto=true"],
                          ["--model", "other/model"], ["-mother/model"],
                          ["--agent=other"], ["run", "--attach=http://example.invalid"],
                          ["attach", "http://example.invalid"], ["run", "--share", "balances"]]:
            with self.subTest(arguments=arguments):
                result = subprocess.run(["bash", str(script), *arguments], capture_output=True,
                                        text=True, timeout=5)
                self.assertEqual(result.returncode, 64, result.stderr)
                self.assertNotIn("starting Bloom model server", result.stderr)
