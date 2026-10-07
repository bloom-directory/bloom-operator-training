"""A failed evaluation must not steer another training round."""

import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cycle


class CycleEvaluationFailures(unittest.TestCase):
    def test_failed_or_missing_evaluation_stops_before_correction(self):
        for result in ({"failed": True}, {}, {"summary": {}},
                       {"summary": {"errors": 1, "macro_outcome_ok": 1.0}}):
            with self.subTest(result=result), tempfile.TemporaryDirectory() as tmp:
                server = Mock()
                with patch.object(sys, "argv", ["cycle.py", "--out", tmp]), \
                     patch.object(cycle, "attach_or_start", return_value=("http://unused", server)), \
                     patch.object(cycle, "run", return_value=0) as run, \
                     patch.object(cycle, "read_json", return_value={}), \
                     patch.object(cycle, "evaluate", return_value=result) as evaluate, \
                     contextlib.redirect_stdout(io.StringIO()), \
                     contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(cycle.main(), 1)
                # Demonstration collection and SFT ran; no correction or
                # second SFT may run after the failed evaluation.
                self.assertEqual(run.call_count, 2)
                evaluate.assert_called_once()
                server.stop.assert_called_once()
                self.assertFalse((Path(tmp) / "cycle.json").exists())

    def test_training_cannot_steer_on_final_test_or_training_split(self):
        for split in ("test", "train"):
            with self.subTest(split=split), \
                 patch.object(sys, "argv", ["cycle.py", "--split", split]), \
                 patch.object(cycle, "attach_or_start") as start, \
                 contextlib.redirect_stderr(io.StringIO()), \
                 self.assertRaises(SystemExit) as raised:
                cycle.main()
            self.assertEqual(raised.exception.code, 2)
            start.assert_not_called()


if __name__ == "__main__":
    unittest.main()
