import json
from pathlib import Path
import random
import tempfile
import unittest

import torch

from checkpoint import read_checkpoint, restore_checkpoint, save_checkpoint


class CheckpointTests(unittest.TestCase):
    def test_interrupted_adam_and_schedule_match_uninterrupted_updates(self):
        random.seed(42)
        torch.manual_seed(42)
        parameter = torch.nn.Parameter(torch.randn(4))
        opt = torch.optim.AdamW([parameter], lr=0.01)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.01, total_steps=12)
        scaler = torch.amp.GradScaler("cuda", enabled=False)

        def update(p, optimizer, scheduler):
            optimizer.zero_grad()
            (p * torch.randn(4) * random.random()).sum().backward()
            optimizer.step()
            scheduler.step()

        for _ in range(4):
            update(parameter, opt, sched)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            def save_adapter(path):
                torch.save(parameter.detach(), path / "weights.pt")
            checkpoint = save_checkpoint(out, 1, save_adapter, opt, sched, scaler,
                                         identity="same", step=4, losses=[0.1], origin_adapter=None)
            self.assertEqual((out / "adapter").resolve(), checkpoint / "adapter")
            state = read_checkpoint(checkpoint)
            for _ in range(8):
                update(parameter, opt, sched)
            expected = parameter.detach().clone()
            restored = torch.nn.Parameter(torch.load(checkpoint / "adapter/weights.pt", weights_only=True))
            resumed_opt = torch.optim.AdamW([restored], lr=0.01)
            resumed_sched = torch.optim.lr_scheduler.OneCycleLR(resumed_opt, max_lr=0.01, total_steps=12)
            restore_checkpoint(state, "same", resumed_opt, resumed_sched, scaler)
            for _ in range(8):
                update(restored, resumed_opt, resumed_sched)
            torch.testing.assert_close(restored, expected, rtol=0, atol=0)
            self.assertEqual(sched.state_dict(), resumed_sched.state_dict())
            with self.assertRaisesRegex(ValueError, "changed"):
                restore_checkpoint(state, "different", resumed_opt, resumed_sched, scaler)

    def test_failed_save_preserves_published_checkpoint(self):
        p = torch.nn.Parameter(torch.ones(1))
        opt = torch.optim.AdamW([p])
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            first = save_checkpoint(out, 1, lambda path: (path / "ok").write_text("ok"),
                                    opt, sched, scaler, identity="x", step=1, losses=[1], origin_adapter=None)
            def interrupted(path):
                (path / "partial").write_text("partial")
                raise RuntimeError("interrupted")
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                save_checkpoint(out, 2, interrupted, opt, sched, scaler,
                                identity="x", step=2, losses=[1, 0.5], origin_adapter=None)
            self.assertEqual((out / "adapter").resolve(), first / "adapter")
            self.assertFalse((out / "checkpoints/epoch-002").exists())
            metadata = json.loads((first / "complete.json").read_text())
            metadata["step"] += 1
            (first / "complete.json").write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                read_checkpoint(first)
