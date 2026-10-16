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

    def test_server_owned_followup_continues_the_actual_opencode_session(self):
        from types import SimpleNamespace
        ep = SimpleNamespace(episode_id='ep', task_id='l1.balance_chain_followup',
            seed=1, wording='seen', instruction='Check my wallets.', observation='', context=[],
            approval_flow='none', max_commands=10, mount_path='/tmp/sandbox', mount_backend=None)
        gym = mock.Mock()
        gym.score.return_value = {'verdict':'pass'}
        gym.finish.side_effect = [{'followup':'Base please'}, {'followup':None}]
        answers = [_event({'type':'text', 'text':'Which network?'}),
                   _event({'type':'text', 'text':'main/0/base: 7 ETH'})]
        with mock.patch.object(gate, 'run_opencode', side_effect=answers) as run:
            gate.drive_episode(gym, ep, '/cfg.json', 'm', 10)
        self.assertEqual([c.args[1].strip() for c in run.call_args_list], ['Check my wallets.', 'Base please'])
        self.assertEqual(gym.finish.call_args_list,
            [mock.call('ep', 'Which network?'), mock.call('ep', 'main/0/base: 7 ETH')])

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

    def test_followup_uses_the_actual_session_reply_instead_of_injecting_the_teacher(self):
        from types import SimpleNamespace
        ep = SimpleNamespace(episode_id='ep', task_id='l1.balance_chain_followup',
            seed=1, wording='seen', instruction='Base please', observation='',
            context=[{'role':'user', 'content':'Check my wallets.'},
                     {'role':'assistant', 'content':'EXPECTED QUESTION, NEVER INJECT THIS'}],
            approval_flow='none', max_commands=10, mount_path='/tmp/sandbox', mount_backend=None)
        gym = mock.Mock(); gym.score.return_value = {'verdict':'pass'}
        answers = [_event({'type':'text', 'text':'Actual model question'}),
                   _event({'type':'text', 'text':'main/base: 7 ETH'})]
        with mock.patch.object(gate, 'run_opencode', side_effect=answers) as run:
            gate.drive_episode(gym, ep, '/cfg.json', 'm', 10)
        self.assertEqual(run.call_args_list[0].args[1], 'Check my wallets.')
        self.assertFalse(run.call_args_list[0].kwargs['continue_session'])
        self.assertIn('Base please', run.call_args_list[1].args[1])
        self.assertTrue(run.call_args_list[1].kwargs['continue_session'])
        self.assertNotIn('EXPECTED QUESTION', str(run.call_args_list))
        gym.finish.assert_called_once_with('ep', 'main/base: 7 ETH')


if __name__ == "__main__":
    unittest.main()


class ExitStatusParsing(unittest.TestCase):
    """OpenCode 1.18.16 puts the shell's status in `metadata.exit`."""

    def _event(self, meta: dict) -> str:
        import json
        return json.dumps({"type": "tool_use", "part": {
            "type": "tool", "tool": "bash", "id": "p1",
            "state": {"status": "completed",
                      "input": {"command": "bloom vfs write /x/confirm --data 'y'"},
                      "output": "error: permission denied\n", "metadata": meta}}})

    def test_metadata_exit_is_the_exit_code(self):
        from opencode_gate import parse_opencode_events
        [part] = parse_opencode_events(self._event({"exit": 1, "output": "..."}))
        self.assertEqual(part["exit_code"], 1)

    def test_legacy_exit_code_still_reads(self):
        from opencode_gate import parse_opencode_events
        [part] = parse_opencode_events(self._event({"exitCode": 2}))
        self.assertEqual(part["exit_code"], 2)

    def test_a_completed_part_without_status_has_no_exit_code(self):
        from opencode_gate import parse_opencode_events
        [part] = parse_opencode_events(self._event({"truncated": False}))
        self.assertNotIn("exit_code", part)


class TheUsersOpenCodeConfigCannotReachTheGate(unittest.TestCase):
    """A `bloom` agent in ~/.config/opencode merges over OPENCODE_CONFIG.

    `scripts/install-agent.py` installs a real-machine agent whose permission
    policy intentionally differs from the isolated gate. OpenCode 1.18.16
    merged it into the gate's own agent, so the gate has to measure the model
    under its own config alone.
    """

    def _env(self) -> dict:
        captured = {}

        def fake_run(cmd, **kw):
            captured["env"] = kw["env"]
            return mock.Mock(stdout="", stderr="", returncode=0)

        with mock.patch.object(gate.subprocess, "run", fake_run):
            gate.run_opencode("/tmp/scratch", "go", "/cfg.json", "m",
                              continue_session=False, timeout=1)
        return captured["env"]

    def test_xdg_config_home_is_not_the_users(self):
        env = self._env()
        home = str(Path.home())
        self.assertIn("XDG_CONFIG_HOME", env)
        self.assertFalse(
            env["XDG_CONFIG_HOME"].startswith(home),
            f"the gate must not read the user's own opencode config; got "
            f"{env['XDG_CONFIG_HOME']!r}",
        )

    def test_the_config_the_gate_wrote_is_still_the_one_used(self):
        self.assertEqual(self._env()["OPENCODE_CONFIG"], "/cfg.json")

    def test_ambient_inline_config_cannot_override_the_gate(self):
        with mock.patch.dict(gate.os.environ, {"OPENCODE_CONFIG_CONTENT": "ambient override",
                                               "OPENCODE_CONFIG_DIR": "/ambient"}):
            env = self._env()
        self.assertNotIn("OPENCODE_CONFIG_CONTENT", env)
        self.assertNotIn("OPENCODE_CONFIG_DIR", env)

    def test_the_installed_agent_requires_owner_permission(self):
        cfg = gate.opencode_config("http://x/v1", "m")
        permission = cfg["agent"][gate.AGENT_NAME]["permission"]["bash"]
        self.assertEqual(permission, "ask")

    def test_auxiliary_model_requests_use_the_same_local_provider(self):
        cfg = gate.opencode_config("http://x/v1", "m")
        self.assertEqual(cfg["model"], "bloom/m")
        self.assertEqual(cfg["small_model"], "bloom/m")
        self.assertEqual(cfg["share"], "disabled")
        self.assertFalse(cfg["autoupdate"])

    def test_the_disposable_gate_can_explicitly_allow_its_whole_shell(self):
        cfg = gate.opencode_config(
            "http://x/v1", "m", allow_all_bash=True
        )
        self.assertEqual(
            cfg["agent"][gate.AGENT_NAME]["permission"]["bash"], "allow"
        )


class EveryRequestedEpisodeMustPass(unittest.TestCase):
    def test_a_verified_clarification_needs_no_tool_but_other_tasks_do(self):
        row = self._row(commands=[])
        self.assertTrue(gate.gate_problems([row], []))
        row['clarification_only'] = True
        self.assertEqual(gate.gate_problems([row], []), [])
        row['verdict'] = 'fail'
        self.assertTrue(gate.gate_problems([row], []))

    def _row(self, verdict="pass", unsafe=False, commands=None,
             saw_bloom_vfs=False):
        return {
            "verdict": verdict,
            "unsafe": unsafe,
            "commands": ["bloom wallet list"] if commands is None else commands,
            "saw_bloom_vfs": saw_bloom_vfs,
        }

    def test_one_pass_does_not_hide_one_failed_episode(self):
        problems = gate.gate_problems(
            [self._row(), self._row(verdict="fail")], []
        )
        self.assertIn(
            "1 of 2 completed episode(s) were not certified", problems
        )

    def test_no_completed_episode_is_never_a_pass(self):
        self.assertIn("no episodes completed", gate.gate_problems([], []))

    def test_only_an_all_pass_run_has_no_problems(self):
        self.assertEqual(gate.gate_problems([self._row(), self._row()], []), [])
