#!/usr/bin/env python3
"""The gate's two silent failure modes, pinned.

Both of these made the gate report 0/16 for reasons that had nothing to do
with the model (measured 2026-09-02):

* the sandbox shim was prepended to `PATH` only on the neutral lane, so
  mounted episodes ran the host's real `bloom` against the user's real Bloom
  home and every command failed `wallet 'alice' not found`;
* the model's closing prose was replaced with the literal string "opencode
  session ended" before scoring, so every task whose reward depends on what
  the model told the user failed by construction.

Neither raised anything. Both are cheap to assert.

    .venv/bin/python -m unittest trainer.test_opencode_gate
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import opencode_gate as gate


def _event(part: dict) -> str:
    return json.dumps({"properties": {"part": part}})


class ShimAlwaysWinsPath(unittest.TestCase):
    """`<mount>/bin` goes first on PATH on every lane, not just the neutral one."""

    def _path_used(self, mount: str) -> str:
        captured = {}

        def fake_run(cmd, **kw):
            captured["env"] = kw["env"]
            return mock.Mock(stdout="", stderr="", returncode=0)

        with mock.patch.object(gate.subprocess, "run", fake_run):
            gate.run_opencode(mount, "go", "/cfg.json", "m",
                              continue_session=False, timeout=1)
        return captured["env"]["PATH"]

    def test_the_sandbox_shim_precedes_the_host_bloom(self):
        path = self._path_used("/tmp/scratch")
        self.assertTrue(
            path.startswith("/tmp/scratch/bin:"),
            f"the shim must be found before any host bloom; got {path!r}",
        )

    def test_the_rest_of_the_host_path_survives(self):
        # Prepended, not replaced: OpenCode needs its own tooling.
        self.assertIn(":", self._path_used("/tmp/scratch").rstrip(":"))


class TheClosingMessageIsScored(unittest.TestCase):
    """The report gate must see what the model actually said."""

    def test_the_last_text_part_is_the_closing_message(self):
        raw = "\n".join([
            _event({"type": "text", "text": "Let me read the balance."}),
            _event({"type": "tool", "tool": "bash",
                    "state": {"input": {"command": "bloom vfs cat /b"}}}),
            _event({"type": "text", "text": "ops holds 7 ETH on anvil."}),
        ])
        self.assertEqual(gate.last_assistant_text(raw), "ops holds 7 ETH on anvil.")

    def test_a_transcript_with_no_prose_reports_nothing(self):
        raw = _event({"type": "tool", "tool": "bash",
                      "state": {"input": {"command": "bloom vfs ls /"}}})
        self.assertEqual(gate.last_assistant_text(raw), "")

    def test_noise_and_blank_turns_are_ignored(self):
        raw = "\n".join([
            "not json at all",
            _event({"type": "text", "text": "7 ETH."}),
            _event({"type": "text", "text": "   "}),
        ])
        self.assertEqual(gate.last_assistant_text(raw), "7 ETH.")

    def test_the_placeholder_is_never_scored_when_the_model_spoke(self):
        # The regression itself: a real closing message must reach `finish`.
        raw = _event({"type": "text", "text": "treasury holds 21 ETH."})
        self.assertNotEqual(gate.last_assistant_text(raw), "opencode session ended")


if __name__ == "__main__":
    unittest.main()
