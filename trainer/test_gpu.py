"""GPU ownership checks run without allocating device memory."""
import os
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest
from unittest.mock import patch

from gpu import gpu_lease


class GpuLeaseTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"GRPO_GPU_LOCK": str(Path(directory) / "gpu.lock")}))

    def test_other_job_keeps_its_lock(self):
        with gpu_lease(enabled=False):
            with self.assertRaises(BlockingIOError), patch("gpu.subprocess.check_output") as query:
                with gpu_lease():
                    self.fail("second job acquired GPU")
            query.assert_not_called()

    def test_graphics_or_combined_small_jobs_are_counted(self):
        with patch("gpu.subprocess.check_output", return_value="1800\n") as query:
            with self.assertRaisesRegex(RuntimeError, "leaving other workloads untouched"):
                with gpu_lease():
                    self.fail("busy GPU accepted")
        self.assertIn("--query-gpu=memory.used", query.call_args.args[0])
        # Refusal releases ownership so a later idle run can proceed.
        with patch("gpu.subprocess.check_output", return_value="700\n"), gpu_lease():
            pass

    def test_query_failure_releases_lock(self):
        for reply in ("", "[N/A]\n"):
            with self.subTest(reply=reply), patch("gpu.subprocess.check_output", return_value=reply):
                with self.assertRaises((RuntimeError, ValueError)):
                    with gpu_lease():
                        self.fail("unknown occupancy accepted")
            with gpu_lease(enabled=False):
                pass

    def test_exception_releases_lock(self):
        with self.assertRaisesRegex(RuntimeError, "job failed"):
            with gpu_lease(enabled=False):
                raise RuntimeError("job failed")
        with gpu_lease(enabled=False):
            pass

    def test_model_server_refuses_training_lock_before_loading_weights(self):
        root = Path(__file__).resolve().parents[1]
        with gpu_lease(enabled=False), patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
            result = subprocess.run(
                [sys.executable, str(root / "scripts/serve-openai.py"), "--model", "unused"],
                capture_output=True, text=True, timeout=30,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("BlockingIOError", result.stderr)
        self.assertNotIn("huggingface.co", result.stderr)
