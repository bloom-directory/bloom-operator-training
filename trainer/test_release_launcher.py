from pathlib import Path
import subprocess
import unittest


class ReleaseLauncher(unittest.TestCase):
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
