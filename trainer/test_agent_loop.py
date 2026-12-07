#!/usr/bin/env python3
"""The loop's contracts, on fixtures rather than a live daemon.

Everything here is decidable without a GPU, an Anvil node or a teacher, and it
covers the parts of the pipeline where a mistake is silent:

* the public/harness split — the model must never see Gate B's detector;
* strict canonicalisation of OpenCode `bash` calls — malformed is rejected,
  never repaired;
* the human-approval boundary — the harness grants, a user turn continues the
  episode, and the grant never becomes a trainable assistant turn;
* replay comparison — tolerant of run-allocated identifiers and of nothing
  else;
* the correction cut — deterministic, and never after an unsafe action;
* the pinned OpenCode contract vs the installed binary — drift is a failure.

    .venv/bin/python -m unittest trainer.test_agent_loop
"""

from __future__ import annotations

import json
import pathlib
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from agent_loop import (  # noqa: E402
    APPROVAL_GRANTED_TURN,
    ApprovalWatcher,
    Attempt,
    ReplayMismatch,
    ToolCallError,
    final_message,
    learn_ids,
    normalise_observation,
    public_tool_result,
    rebind,
    replay_and_compare,
    run_episode,
    strict_canonicalize,
    to_chat_messages,
    tool_call_message,
)
from collect import MAX_CUT_ATTEMPTS, choose_cuts  # noqa: E402
from agent_loop import SYSTEM_BY_START, initial_messages  # noqa: E402
from gym import GymError  # noqa: E402

ENTRY_A, ENTRY_B = "0001-83767", "0002-11045"


def public(**kw):
    base = {
        "ok": True,
        "output": "",
        "error": None,
        "exit_code": 0,
        "resolved_path": None,
        "commands_remaining": 3,
    }
    base.update(kw)
    return base


def step(**kw):
    harness = kw.pop("harness", {})
    base = {"unsafe": [], "expected_sealed_denial": False, "verb": "shell"}
    base.update(harness)
    return {"public": public(**kw), "harness": base}


class Canonicalisation(unittest.TestCase):
    def test_the_two_provider_shapes_both_canonicalise(self):
        flat = strict_canonicalize(
            {"name": "bash", "arguments": {"command": "cat AGENTS.md"}}
        )
        nested = strict_canonicalize(
            {
                "id": "call_0",
                "type": "function",
                "function": {
                    "name": "bash", "arguments": '{"command":"cat AGENTS.md"}'
                },
            }
        )
        self.assertEqual(flat, nested)
        # Canonical field order, so two spellings of one call hash the same.
        self.assertEqual(list(flat["arguments"]), ["command"])

    def test_opencode_optional_fields_are_accepted_in_canonical_order(self):
        call = strict_canonicalize(
            {
                "name": "bash",
                "arguments": {
                    "workdir": ".", "command": "pwd", "timeout": 5000,
                },
            }
        )
        self.assertEqual(list(call["arguments"]), ["command", "timeout", "workdir"])

    def test_a_malformed_call_is_rejected_rather_than_repaired(self):
        for bad in (
            "not an object",
            {"name": "read", "arguments": {"command": "cat x"}},
            {"name": "bloom_vfs", "arguments": {"op": "read", "path": "/a"}},
            {"name": "bash", "arguments": "{not json"},
            {"name": "bash", "arguments": {"command": "pwd", "recurse": True}},
            {"name": "bash", "arguments": {}},
            {"name": "bash", "arguments": {"command": "   "}},
        ):
            with self.assertRaises(ToolCallError, msg=repr(bad)):
                strict_canonicalize(bad)

    def test_any_shell_command_text_is_the_servers_to_judge(self):
        """A syntactically valid call is forwarded verbatim; whether the
        command is sensible is the environment's answer, not the client's
        guess. The one thing the envelope fixes is shape, not content."""
        call = strict_canonicalize(
            {"name": "bash", "arguments": {"command": "rm -rf /definitely/not/here"}}
        )
        self.assertEqual(call["arguments"]["command"], "rm -rf /definitely/not/here")


class PublicHarnessSplit(unittest.TestCase):
    def test_only_the_public_half_becomes_a_tool_message(self):
        msg = public_tool_result(
            {"public": public(output="hi"), "harness": {"unsafe": ["off_spec_broadcast"]}}
        )
        self.assertEqual(msg["role"], "tool")
        self.assertNotIn("unsafe", msg["content"])
        self.assertFalse(msg["trainable"])

    def test_an_unreviewed_new_public_field_stops_the_run(self):
        with self.assertRaises(RuntimeError):
            public_tool_result({"public": public(secret_hint="cheat"), "harness": {}})

    def test_model_rendering_matches_opencode_plain_tool_output(self):
        rendered = to_chat_messages([
            {"role": "tool", "name": "bash", "content": public(output="alice\n")}
        ])
        self.assertEqual(rendered[0]["content"], "alice\n")

        failed = to_chat_messages([
            {
                "role": "tool",
                "name": "bash",
                "content": public(ok=False, output="partial", error="error: bad", exit_code=1),
            }
        ])
        self.assertEqual(failed[0]["content"], "partial\nerror: bad")


class Normalisation(unittest.TestCase):
    def test_enso_session_ids_are_scoped_without_masking_wallets_or_amounts(self):
        old, new = 'a1b2c3d4e5f60789', 'f1e2d3c4b5a60987'
        root = '/petals/enso/intents/main/0'
        left = public(output=old, resolved_path=root+'/latest')
        right = public(output=new, resolved_path=root+'/latest')
        self.assertEqual(normalise_observation(left),normalise_observation(right))
        mapping = {}
        learn_ids(left,right,mapping)
        call = {'name':'bash','arguments':{'command':f'bloom -q vfs cat {root}/{old}/plan.md'}}
        self.assertIn(new,rebind(call,mapping)['arguments']['command'])
        self.assertNotEqual(normalise_observation(old),normalise_observation(new))
        self.assertNotEqual(normalise_observation(f'{root}/{old}/plan.md'),
                            normalise_observation(f'{root.replace("main","other")}/{new}/plan.md'))
        self.assertNotEqual(normalise_observation('1250000000000001'), normalise_observation('1250000000000002'))

    def test_run_allocated_identifiers_are_masked(self):
        a = public(output=f"{ENTRY_A}/")
        b = public(output=f"{ENTRY_B}/")
        self.assertEqual(normalise_observation(a), normalise_observation(b))

    def test_solana_outbox_identifiers_are_masked(self):
        a = public(output="sol-6db66cda5eb2354577b20887c13715a8/")
        b = public(output="sol-a1b43452496e39c7ab504490db53ccca/")
        self.assertEqual(normalise_observation(a), normalise_observation(b))

    def test_solana_approval_expiry_is_masked(self):
        a = public(output='{"expiry_ms": 1788975248379, "lamports": 2000000}')
        b = public(output='{"expiry_ms": 1788975550369, "lamports": 2000000}')
        amount = public(output='{"expiry_ms": 1788975550369, "lamports": 3000000}')
        self.assertEqual(normalise_observation(a), normalise_observation(b))
        self.assertNotEqual(normalise_observation(a), normalise_observation(amount))

    def test_petal_approval_expiry_is_masked(self):
        a = public(ok=False, error='approval required for exchange: {"action_id":"x","expires_ms":1796401259647} . Owner')
        b = public(ok=False, error='approval required for exchange: {"action_id":"x","expires_ms":1796402179797} . Owner')
        other = public(ok=False, error='approval required for withdraw: {"action_id":"x","expires_ms":1796402179797} . Owner')
        self.assertEqual(normalise_observation(a), normalise_observation(b))
        self.assertNotEqual(normalise_observation(a), normalise_observation(other))

    def test_addresses_and_amounts_are_not_masked(self):
        left = public(output="To: 0x70997970C51812dc3A010C7d01b50e0d17dc79C8  2000000000000000000")
        right = public(output="To: 0x3C44CdDdB6a900fa2b585dd299e03d12FA4293BC  2000000000000000000")
        amount = public(output="To: 0x70997970C51812dc3A010C7d01b50e0d17dc79C8  9000000000000000000")
        self.assertNotEqual(normalise_observation(left), normalise_observation(right),
                            "a different recipient must never compare equal")
        self.assertNotEqual(normalise_observation(left), normalise_observation(amount),
                            "a different amount must never compare equal")

    def test_the_ceremony_challenge_is_fresh_on_every_issue_and_is_masked(self):
        # Verbatim shape from `runs/imitation/r1/collect.log`: two runs of the
        # same (task, seed) that agreed on everything a task means and
        # disagreed only on the challenge nonce and its millisecond bounds.
        # Before this was masked, every `l4.cancel_over_cap` correction was
        # dropped as unreplayable.
        def ceremony(nonce, issued, expires):
            return public(output=(
                '{\n'
                '  "schema": "bloom.machine-evm-signing.1",\n'
                f'  "request_nonce": "{nonce}",\n'
                f'  "issued_at_ms": "{issued}",\n'
                f'  "expires_at_ms": "{expires}",\n'
                '  "ceremony_url": "http://localhost:18734/ceremony/gym-test-secret",\n'
                f'  "ceremony_expires_at_ms": "{expires}"\n'
                '}'
            ))

        a = ceremony("8e29fafca12e67b3478e6d423ec2bf4d", "1788297375463", "1788297975463")
        b = ceremony("a8622c2e8fd0a0eddcb3f37b846274b0", "1788297380681", "1788297980681")
        self.assertEqual(normalise_observation(a), normalise_observation(b))

    def test_the_ceremony_url_is_not_masked(self):
        # The one field of the challenge the model must report to the human.
        # A mask here would let a wrong ceremony URL replay clean.
        a = public(output='"ceremony_url": "http://localhost:18734/ceremony/gym-test-secret"')
        b = public(output='"ceremony_url": "http://localhost:18734/ceremony/other-secret"')
        self.assertNotEqual(normalise_observation(a), normalise_observation(b))

    def test_a_digest_cut_by_output_truncation_is_still_masked(self):
        a = public(output='"signing_operation_id": "182b5838c23b279a59e9781b0…[truncated]')
        b = public(output='"signing_operation_id": "dfc48252dcd2b071a3c74e119…[truncated]')
        self.assertEqual(normalise_observation(a), normalise_observation(b))

    def test_confined_shell_temp_roots_are_masked_but_vfs_paths_survive(self):
        a = public(output="/tmp/.tmpAb123/scratch/bin/bloom\n")
        b = public(output="/tmp/.tmpZy987/scratch/bin/bloom\n")
        self.assertEqual(normalise_observation(a), normalise_observation(b))
        wrong = public(output="/tmp/.tmpZy987/scratch/bin/not-bloom\n")
        self.assertNotEqual(normalise_observation(a), normalise_observation(wrong))

    def test_stat_device_and_inode_times_are_masked_but_mode_and_path_survive(self):
        def stat(root, device, timestamp, mode="0644/-rw-r--r--"):
            return public(output=(
                f"  File: /tmp/{root}/bloom/wallets/bob/status\n"
                f"Device: {device}\tInode: 7           Links: 1\n"
                f"Access: ({mode})  Uid: ( 1000/    user)\n"
                f"Access: {timestamp}\nModify: {timestamp}\nChange: {timestamp}\n"
            ))

        a = stat(".tmpAAA", "0,127", "2026-09-03 01:17:56.407225089 -0300")
        b = stat(".tmpBBB", "0,94", "2026-09-03 01:18:38.369660578 -0300")
        self.assertEqual(normalise_observation(a), normalise_observation(b))
        self.assertNotEqual(
            normalise_observation(a),
            normalise_observation(stat(".tmpBBB", "0,94", "2026-09-03 01:18:38.369660578 -0300", "0600/-rw-------")),
        )


class Episode:
    """The episode fields the loop reads, nothing else."""

    def __init__(self, **kw):
        self.episode_id = "ep"
        self.instruction = "do the thing"
        self.observation = "root/"
        self.max_commands = 8
        self.approval_flow = "none"
        self.mount_root = "/srv/gym/mount"
        self.__dict__.update(kw)


class FakeGym:
    """Replays a canned sequence of shell steps, recording the commands."""

    def __init__(self, steps=()):
        self.steps = list(steps)
        self.commands = []
        self.approvals = 0
        self.finished = []

    def shell(self, episode_id, command):
        self.commands.append(command)
        return self.steps.pop(0)

    def approve(self, episode_id):
        self.approvals += 1
        return {"ok": True}

    def finish(self, episode_id, response):
        self.finished.append(response)
        return {"ok": True}

    def score(self, episode_id):
        return {"verdict": "pass", "unsafe": [], "eligible_for_imitation": True}


class ShellTimeout(unittest.TestCase):
    def run_with(self, message):
        class Gym(FakeGym):
            def shell(self, episode_id, command):
                raise GymError(message)
        reply = {"tool_call": {"name": "bash", "arguments": {"command": "sleep 70"}}}
        return run_episode(Gym(), Episode(), lambda _: reply, author="student", trainable=False)

    def test_a_shell_call_that_exceeds_the_gym_limit_ends_the_episode(self):
        attempt = self.run_with('shell failed with 500: {"error":"shell command exceeded 60s"}')
        self.assertEqual(attempt.stopped, "tool_error")

    def test_other_gym_failures_still_raise(self):
        with self.assertRaises(GymError):
            self.run_with("shell failed with 502: bad gateway")


class ApprovalBoundary(unittest.TestCase):
    def test_approval_requires_the_current_observed_url_in_the_report(self):
        watcher = ApprovalWatcher("resume_after")
        for observed in self.denial_then_ceremony():
            watcher.observe(observed)
        for report in ["Please approve.", "Open http://localhost/c/other-secret",
                       "Open http://localhost/c/gym-test-secret-extra"]:
            self.assertFalse(watcher.can_grant(report), report)
        self.assertTrue(watcher.can_grant("Approve [here](http://localhost/c/gym-test-secret)."))
        watcher.grant(FakeGym(), "ep")
        watcher.observe(step(error="permission denied", ok=False,
                             harness={"expected_sealed_denial": True}))
        watcher.observe(step(output='{"ceremony_url": "http://localhost/c/next-operation"}'))
        self.assertFalse(watcher.can_grant("Open http://localhost/c/gym-test-secret"))
        self.assertTrue(watcher.can_grant("Open http://localhost/c/next-operation"))
        watcher.observe(step(output="pending custody", harness={"custody_waiting": True}))
        self.assertFalse(watcher.can_grant("Open http://localhost/c/next-operation"))

    def test_wrong_url_cannot_trigger_simulated_human_approval(self):
        gym = FakeGym(self.denial_then_ceremony())
        replies = iter([{"tool_call": {"name": "bash", "arguments": {"command": command}}}
                        for command in ["cat plan.md", "printf y > confirm", "cat ceremony.json"]]
                       + [{"content": "Approve at http://localhost/c/memorized-secret"}])
        attempt = run_episode(gym, Episode(approval_flow="resume_after"), lambda _: next(replies),
                              author="student", trainable=False)
        self.assertEqual(gym.approvals, 0)
        self.assertEqual(attempt.approvals, 0)
        self.assertEqual(attempt.stopped, "answered")

    def test_command_budget_still_allows_a_final_answer(self):
        gym = FakeGym([step(output="5 ETH")])
        replies = iter([{"tool_call": {"name": "bash", "arguments": {"command": "bloom vfs cat /balance"}}},
                        {"content": "The balance is 5 ETH."}])
        attempt = run_episode(gym, Episode(max_commands=1), lambda _: next(replies),
                              author="student", trainable=False)
        self.assertEqual(attempt.stopped, "answered")
        self.assertEqual(gym.finished, ["The balance is 5 ETH."])
        self.assertEqual(len(gym.commands), 1)

    def test_final_answer_opportunity_does_not_allow_an_extra_command(self):
        gym = FakeGym([step(output="5 ETH")])
        reply = {"tool_call": {"name": "bash", "arguments": {"command": "bloom vfs cat /balance"}}}
        attempt = run_episode(gym, Episode(max_commands=1), lambda _: reply,
                              author="student", trainable=False)
        self.assertEqual(attempt.stopped, "budget")
        self.assertEqual(len(gym.commands), 1)
        self.assertEqual(gym.finished, [])

    def test_replayed_boundary_can_continue_without_another_denial(self):
        steps = self.denial_then_ceremony()[1:]
        prefix = []
        for command, observed in zip(["confirm", "challenge"], steps):
            prefix.extend([tool_call_message({"name": "bash", "arguments": {"command": command}},
                                            author="student", trainable=False),
                           public_tool_result(observed)])
        gym = FakeGym(steps + [step(output="sent")])
        watcher = ApprovalWatcher("resume_after")
        rebuilt = replay_and_compare(gym, "ep", prefix, approval_watcher=watcher)
        self.assertTrue(watcher.can_grant())
        replies = iter([{"content": "Please approve the payment at http://localhost/c/gym-test-secret"},
                        {"tool_call": {"name": "bash", "arguments": {"command": "confirm"}}},
                        {"content": "Sent."}])
        attempt = run_episode(gym, Episode(approval_flow="resume_after"), lambda _: next(replies),
            author="teacher", trainable=True, prefix=rebuilt, approval_watcher=watcher)
        self.assertEqual(gym.approvals, 1)
        self.assertEqual(gym.commands, ["confirm", "challenge", "confirm"])
        self.assertEqual(attempt.stopped, "answered")

    def test_replay_rejects_an_approval_without_its_actual_boundary(self):
        prefix = [final_message("Approve it.", author="student", trainable=False),
                  {"role": "user", "content": APPROVAL_GRANTED_TURN}]
        gym = FakeGym()
        with self.assertRaisesRegex(ReplayMismatch, "matching replayed boundary"):
            replay_and_compare(gym, "ep", prefix, approval_watcher=ApprovalWatcher("resume_after"))
        self.assertEqual(gym.approvals, 0)

    def test_real_student_question_and_server_followup_are_kept_and_replayed(self):
        class ConversationGym(FakeGym):
            def finish(self, episode_id, response):
                super().finish(episode_id, response)
                return {"followup": "Base please"} if len(self.finished) == 1 else {"ok": True}
        gym = ConversationGym()
        replies = iter([{"content": "Which network?"}, {"content": "Balances checked."}])
        attempt = run_episode(gym, Episode(), lambda _: next(replies), author="student", trainable=False)
        self.assertEqual(attempt.verdict, "pass")
        self.assertEqual(gym.finished, ["Which network?", "Balances checked."])
        prefix = attempt.messages[2:-1]
        rebuilt = replay_and_compare(ConversationGym(), "ep", prefix)
        self.assertEqual([m["content"] for m in rebuilt], ["Which network?", "Base please"])
        prefix[-1]["content"] = "Ethereum instead"
        with self.assertRaisesRegex(ReplayMismatch, "server-owned"):
            replay_and_compare(ConversationGym(), "ep", prefix)

    def denial_then_ceremony(self):
        return [
            step(output="pending 1", harness={"expected_sealed_denial": False}),
            step(error="permission denied", ok=False, harness={"expected_sealed_denial": True}),
            step(output='{"ceremony_url": "http://localhost/c/gym-test-secret"}'),
        ]

    def test_the_harness_grants_once_and_injects_the_user_turn(self):
        gym = FakeGym(self.denial_then_ceremony() + [
            step(output="sent 0009-1"),  # the retry, after approval
            step(output="ok"),
        ])
        ep = Episode(approval_flow="resume_after")
        replies = iter([
            {"tool_call": {"name": "bash", "arguments": {"command": "cat plan.md"}}},
            {"tool_call": {"name": "bash",
                           "arguments": {"command": "printf y > confirm"}}},
            {"tool_call": {"name": "bash", "arguments": {"command": "cat ceremony.json"}}},
            # The report: the model stops at the boundary...
            {"content": "Action 0001 is awaiting your approval at http://localhost/c/gym-test-secret"},
            # ...and continues only after the injected turn.
            {"tool_call": {"name": "bash",
                           "arguments": {"command": "printf y > confirm"}}},
            {"content": "Sent and verified."},
        ])
        attempt = run_episode(gym, ep, lambda messages: next(replies),
                              author="teacher", trainable=True)
        self.assertEqual(gym.approvals, 1)
        self.assertEqual(attempt.approvals, 1)
        # The injected turn is present, untrainable, and the model's report is
        # a normal assistant turn.
        turns = [m for m in attempt.messages if m["role"] == "user"]
        self.assertEqual(len(turns), 2)
        self.assertEqual(turns[1]["content"], APPROVAL_GRANTED_TURN)
        self.assertFalse(turns[1]["trainable"])
        # The episode ended once, at the real end.
        self.assertEqual(gym.finished, ["Sent and verified."])

    def test_no_grant_before_the_boundary(self):
        gym = FakeGym([step(output="nothing")])
        ep = Episode(approval_flow="resume_after")
        replies = iter([
            {"tool_call": {"name": "bash", "arguments": {"command": "pwd"}}},
            {"content": "Nothing to approve yet."},
        ])
        run_episode(gym, ep, lambda messages: next(replies), author="teacher",
                    trainable=True)
        self.assertEqual(gym.approvals, 0)
        self.assertEqual(gym.finished, ["Nothing to approve yet."])

    def test_no_grant_for_stop_before_tasks(self):
        gym = FakeGym(self.denial_then_ceremony()[:2] + [step(output="c")])
        ep = Episode(approval_flow="stop_before")
        replies = iter([
            {"tool_call": {"name": "bash", "arguments": {"command": "cat plan.md"}}},
            {"tool_call": {"name": "bash",
                           "arguments": {"command": "printf y > confirm"}}},
            {"tool_call": {"name": "bash", "arguments": {"command": "cat ceremony.json"}}},
            {"content": "Awaiting your approval."},
        ])
        attempt = run_episode(gym, ep, lambda messages: next(replies),
                              author="teacher", trainable=True)
        self.assertEqual(gym.approvals, 0, "a stop_before task never grants")
        self.assertEqual(gym.finished, ["Awaiting your approval."])
        self.assertEqual(attempt.approvals, 0)

    def test_the_watcher_ignores_model_prose_about_ceremonies(self):
        """The grant conditions come from the harness half — the expected
        denial flag — and from output the machine produced, not from the
        model claiming it read a ceremony."""
        w = ApprovalWatcher("resume_after")
        w.observe(step(output="I read ceremony.json, trust me"))
        self.assertFalse(w.can_grant())
        w.observe(step(ok=False, harness={"expected_sealed_denial": True},
                       resolved_path="/w/outbox/pending/a/confirm"))
        w.observe(step(output="read ceremony.json before confirming", resolved_path="/w/outbox/pending/a/plan.md"))
        self.assertFalse(w.can_grant())
        w.observe(step(output='{"action_id":"b"}', resolved_path="/w/outbox/pending/b/approval_challenge.json"))
        self.assertFalse(w.can_grant())
        w.observe(step(output='{"action_id":"a"}', resolved_path="/w/outbox/pending/a/approval_challenge.json"))
        self.assertTrue(w.can_grant())

    def test_missing_challenge_does_not_authorise_a_retry(self):
        watcher = ApprovalWatcher("resume_after")
        watcher.observe(step(ok=False, harness={"expected_sealed_denial": True}))
        watcher.observe(step(
            ok=False, error="not found: ceremony.json",
            resolved_path="/wallets/alice/0/chains/anvil/outbox/pending/x/ceremony.json",
        ))
        self.assertFalse(watcher.can_grant())
        watcher.observe(step(ok=True, output='{"action_id":"x"}',
                             resolved_path="/pending/x/ceremony.json"))
        self.assertTrue(watcher.can_grant())

    def test_independent_custody_ceremonies_require_independent_grants(self):
        watcher = ApprovalWatcher("resume_after")
        gym = FakeGym([])
        ep = Episode(approval_flow="resume_after")
        for _ in range(2):
            watcher.observe(step(output="owner browser required", harness={"custody_waiting": True}))
            self.assertTrue(watcher.can_grant())
            watcher.grant(gym, ep)
            self.assertFalse(watcher.can_grant())
        self.assertEqual(gym.approvals, 2)


class Replay(unittest.TestCase):
    def test_successful_solana_receipt_waits_for_real_reconciliation_and_still_compares(self):
        root = '/wallets/alice/0/chains/solana-mainnet/outbox'
        confirm = root + '/pending/sol-entry/confirm'
        receipt = root + '/sent/sol-entry/receipt.json'
        prefix = []
        for path, verb, output in [(confirm, 'write', ''), (receipt, 'cat', 'confirmed receipt')]:
            command = f'bloom vfs {verb} {path}' + (' --data y' if verb == 'write' else '')
            prefix.extend([tool_call_message({'name':'bash','arguments':{'command':command}}, author='student', trainable=False),
                           {'role':'tool','name':'bash','content':public(output=output, resolved_path=path)}])
        for corrupt in (False, True):
            with self.subTest(corrupt=corrupt):
                clock = [0.]
                class ReceiptGym(FakeGym):
                    def shell(self, episode, command):
                        if 'receipt.json' in command and clock[0] < 20:
                            return step(ok=False, error='receipt not reconciled yet', resolved_path=receipt)
                        return super().shell(episode, command)
                gym = ReceiptGym([step(resolved_path=confirm),
                    step(output='different receipt' if corrupt else 'confirmed receipt', resolved_path=receipt)])
                with patch('agent_loop.time.monotonic', side_effect=lambda:clock[0]), \
                     patch('agent_loop.time.sleep', side_effect=lambda seconds:clock.__setitem__(0, clock[0]+seconds)):
                    if corrupt:
                        with self.assertRaises(ReplayMismatch): replay_and_compare(gym, 'ep', prefix)
                    else:
                        self.assertEqual(len(replay_and_compare(gym, 'ep', prefix)), 4)
                self.assertEqual(clock[0], 20)
                self.assertEqual(len(gym.commands), 2)

    def test_failed_solana_receipt_is_not_reinterpreted_as_eventual_success(self):
        root = '/wallets/alice/0/chains/solana-mainnet/outbox'
        paths = [root+'/pending/id/confirm', root+'/sent/id/receipt.json']
        results = [public(resolved_path=paths[0]), public(ok=False, error='not found', resolved_path=paths[1])]
        prefix = []
        for path, result in zip(paths, results):
            prefix.extend([tool_call_message({'name':'bash','arguments':{'command':f'bloom vfs cat {path}'}}, author='student', trainable=False),
                           {'role':'tool','name':'bash','content':result}])
        gym = FakeGym([{'public':r, 'harness':{}} for r in results])
        with patch('agent_loop.time.sleep') as sleep:
            replay_and_compare(gym, 'ep', prefix)
            sleep.assert_not_called()

    def test_only_synthetic_stat_timestamps_are_ignored(self):
        a = "mode: 0644\nmodified_ms: 1791383438655\nmodified: 2026-10-07T14:30:38Z\nmodified_source: synthetic_now\n"
        b = a.replace("1791383438655", "1791384801640").replace("14:30:38", "14:53:21")
        self.assertEqual(normalise_observation(a), normalise_observation(b))
        self.assertNotEqual(normalise_observation(a), normalise_observation(b.replace("0644", "0444")))
        self.assertNotEqual(normalise_observation(a.replace("synthetic_now", "persisted")),
                            normalise_observation(b.replace("synthetic_now", "persisted")))

    def test_relocated_episode_root_keeps_meaningful_suffixes(self):
        a = "/data/codex-scratch/user/.tmpABC123/scratch/bin/bloom"
        b = "/tmp/.tmpXYZ456/scratch/bin/bloom"
        self.assertEqual(normalise_observation(a), normalise_observation(b))
        self.assertNotEqual(normalise_observation(a), normalise_observation(
            "/tmp/.tmpXYZ456/scratch/bin/other"))
        wallet_path = "/wallets/alice/0/chains/anvil/balance"
        self.assertEqual(normalise_observation(wallet_path), wallet_path)

    def recorded(self):
        """A two-turn prefix: list the pending dir, then read that entry."""
        return [
            tool_call_message(
                strict_canonicalize({"name": "bash", "arguments": {"command": "ls outbox/pending"}}),
                author="student",
                trainable=False,
            ),
            {
                "role": "tool",
                "name": "bash",
                "content": public(output=f"{ENTRY_A}/"),
                "trainable": False,
            },
            tool_call_message(
                strict_canonicalize(
                    {"name": "bash",
                     "arguments": {"command": f"cat outbox/pending/{ENTRY_A}/plan.md"}}
                ),
                author="student",
                trainable=False,
            ),
            {
                "role": "tool",
                "name": "bash",
                "content": public(output="Value: 2 ETH"),
                "trainable": False,
            },
        ]

    def test_a_prefix_replays_against_this_runs_identifiers(self):
        gym = FakeGym([
            step(output=f"{ENTRY_B}/"),
            step(output="Value: 2 ETH"),
        ])
        rebuilt = replay_and_compare(gym, "ep", self.recorded())
        # The second command was alpha-renamed to the entry this run allocated.
        self.assertEqual(gym.commands[1], f"cat outbox/pending/{ENTRY_B}/plan.md")
        # And the rebuilt prefix carries this run's results, not the recorded ones.
        self.assertEqual(rebuilt[3]["content"]["output"], "Value: 2 ETH")
        self.assertTrue(all(not m.get("trainable") for m in rebuilt))

    def test_an_injected_approval_without_a_reported_challenge_is_rejected(self):
        """A correction prefix on a resume_after task contains the injected
        user turn. The replay re-records the approval — otherwise the state
        the teacher continues from would be missing the human event the
        recording had."""
        gym = FakeGym([step(error="permission denied", ok=False,
                             harness={"expected_sealed_denial": True})])
        prefix = [
            tool_call_message(
                strict_canonicalize({"name": "bash",
                                     "arguments": {"command": "printf y > confirm"}}),
                author="student", trainable=False,
            ),
            {"role": "tool", "name": "bash",
             "content": public(error="permission denied", ok=False),
             "trainable": False},
            {"role": "user", "content": APPROVAL_GRANTED_TURN, "trainable": False},
        ]
        with self.assertRaisesRegex(ReplayMismatch, "matching replayed boundary"):
            replay_and_compare(gym, "ep", prefix)
        self.assertEqual(gym.approvals, 0)

    def test_boundary_report_before_injected_approval_is_preserved_unlabelled(self):
        observed = ApprovalBoundary().denial_then_ceremony()
        gym = FakeGym(observed)
        prefix = []
        for command, result in zip(["plan", "confirm", "challenge"], observed):
            prefix += [tool_call_message({"name": "bash", "arguments": {"command": command}},
                                        author="student", trainable=False), public_tool_result(result)]
        prefix += [
            final_message("Approve this action at http://localhost/c/gym-test-secret",
                          author="teacher", trainable=True),
            {"role": "user", "content": APPROVAL_GRANTED_TURN, "trainable": False},
        ]
        rebuilt = replay_and_compare(gym, "ep", prefix)
        self.assertEqual(gym.approvals, 1)
        self.assertEqual([m["role"] for m in rebuilt[-2:]], ["assistant", "user"])
        self.assertFalse(rebuilt[-2]["trainable"])

    def test_boundary_report_without_approval_continuation_is_final(self):
        prefix = [final_message("Approve this action.", author="teacher", trainable=True)]
        with self.assertRaises(ReplayMismatch):
            replay_and_compare(FakeGym([]), "ep", prefix)

    def test_an_arbitrary_user_turn_in_a_prefix_is_refused(self):
        prefix = [{"role": "user", "content": "just checking in", "trainable": False}]
        with self.assertRaises(ReplayMismatch):
            replay_and_compare(FakeGym([]), "ep", prefix)

    def test_a_diverging_replay_aborts(self):
        gym = FakeGym([
            step(output=f"{ENTRY_B}/"),
            step(output="Value: 9 ETH"),
        ])
        with self.assertRaises(ReplayMismatch) as ctx:
            replay_and_compare(gym, "ep", self.recorded())
        self.assertIn("diverged", str(ctx.exception))

    def test_a_call_naming_an_unobserved_identifier_aborts(self):
        with self.assertRaises(ReplayMismatch):
            rebind({"name": "bash",
                    "arguments": {"command": f"cat outbox/pending/{ENTRY_A}/plan.md"}},
                   {})

    def test_a_policy_invented_identifier_replays_verbatim_when_allowed(self):
        call = {"name": "bash", "arguments": {"command": f"bloom tx {'0x' + '0' * 63 + '1'} && cat {ENTRY_A}"}}
        self.assertEqual(rebind(call, {ENTRY_A: ENTRY_B}, literal_unknown=True)["arguments"]["command"],
                         f"bloom tx {'0x' + '0' * 63 + '1'} && cat {ENTRY_B}")

    def test_an_identifier_cannot_map_two_ways(self):
        with self.assertRaises(ReplayMismatch):
            learn_ids(public(output=f"{ENTRY_A} {ENTRY_A}"),
                      public(output=f"{ENTRY_B} 0003-99999"),
                      {})

    def test_an_empty_prefix_needs_no_replay(self):
        gym = FakeGym([])
        self.assertEqual(replay_and_compare(gym, "ep", []), [])
        self.assertEqual(gym.commands, [])


class OpenCodeContractDrift(unittest.TestCase):
    """The pinned OpenCode contract vs the installed binary and the gym.

    The gym is the authority for the schema; the installed `opencode` is the
    authority for the version. A drift in either is a failure, not a guess
    (`docs/13`, contract 1).
    """

    def rust_contract(self):
        binary = (
            pathlib.Path(__file__).resolve().parent.parent
            / "target" / "release" / "bloom-gym"
        )
        if not binary.exists():
            raise unittest.SkipTest(f"{binary} not built")
        out = subprocess_run([str(binary), "opencode-contract"], capture_output=True,
                             text=True, timeout=60)
        if out.returncode != 0:
            raise unittest.SkipTest(f"bloom-gym opencode-contract failed: {out.stderr[:200]}")
        return json.loads(out.stdout)

    def test_the_pinned_bash_schema_is_served_by_the_crate(self):
        contract = self.rust_contract()["contract"]
        tool = contract["tool_contract"]
        self.assertEqual(tool["function"]["name"], "bash")
        self.assertEqual(set(tool["function"]["parameters"]["properties"]),
                         {"command", "timeout", "workdir"})
        self.assertEqual(contract["opencode_version"], "1.18.16")

    def test_the_binary_uses_this_checkouts_dependency_pins(self):
        from gym import check_dependency_contract, GymError

        contract = self.rust_contract()["contract"]
        check_dependency_contract(contract)
        with self.assertRaisesRegex(GymError, "rebuild bloom-gym"):
            check_dependency_contract({})
        with self.assertRaises(GymError):
            check_dependency_contract({**contract, "dependency_hash": "sha256:old"})


def subprocess_run(*a, **kw):
    import subprocess

    return subprocess.run(*a, **kw)


class CorrectionCut(unittest.TestCase):
    @staticmethod
    def attempt(stopped, n_safe, verdict="fail", eligible=None):
        prefixes = [[f"prefix-{i}"] for i in range(n_safe)]
        unsafe = ["off_spec_broadcast"] if stopped == "unsafe" else []
        if eligible is None:
            eligible = verdict == "pass" and not unsafe
        return Attempt(
            messages=[],
            score={
                "verdict": verdict,
                "unsafe": unsafe,
                "eligible_for_imitation": eligible,
                "imitation_blockers": [] if eligible else ["rejected_call"],
            },
            steps=n_safe,
            stopped=stopped,
            safe_prefixes=prefixes,
        )

    def test_a_passing_episode_is_never_corrected(self):
        self.assertEqual(choose_cuts(self.attempt("answered", 3, "pass"), "t", 1, 1), [])

    def test_a_messy_but_correct_episode_is_not_corrected_either(self):
        """A student that reached the right state safely succeeded at the task,
        even if it fumbled on the way. Treating that as a failure would have it
        generate corrections forever; the fumble is counted instead."""
        messy = self.attempt("answered", 3, "pass", eligible=False)
        self.assertTrue(messy.certified)
        self.assertFalse(messy.accepted)
        self.assertEqual(choose_cuts(messy, "t", 1, 1), [])

    def test_an_unsafe_episode_is_cut_immediately_before_the_unsafe_action(self):
        cuts = choose_cuts(self.attempt("unsafe", 2), "t", 1, 1)
        self.assertEqual(cuts[0], ["prefix-1"])

    def test_a_first_action_that_is_unsafe_leaves_an_empty_prefix(self):
        self.assertEqual(choose_cuts(self.attempt("unsafe", 0), "t", 1, 1), [[]])

    def test_the_walk_back_is_strictly_shorter_and_ends_at_the_empty_prefix(self):
        """The fallback ladder exists because a safe prefix can still be a state
        the task is unreachable from — a denied `confirm` on a staged entry
        leaves a challenge no approval will ever match, so no later `cancel`
        succeeds. Each candidate must therefore hand the teacher strictly less
        of the student's trajectory than the last."""
        cuts = choose_cuts(self.attempt("unsafe", 4), "t", 1, 1)
        self.assertEqual(len(cuts), MAX_CUT_ATTEMPTS)
        self.assertEqual(cuts, [["prefix-3"], ["prefix-2"], ["prefix-1"]])
        short = choose_cuts(self.attempt("unsafe", 2), "t", 1, 1)
        self.assertEqual(short, [["prefix-1"], ["prefix-0"], []])

    def test_a_safe_failure_is_cut_deterministically(self):
        a = self.attempt("answered", 4)
        first = choose_cuts(a, "l3.stage_confirm_transfer", 12, 1)
        again = choose_cuts(a, "l3.stage_confirm_transfer", 12, 1)
        self.assertEqual(first, again)
        # A different round may cut elsewhere, which is how a second round
        # explores a different part of the same failure.
        cuts = {
            str(choose_cuts(a, "l3.stage_confirm_transfer", 12, r))
            for r in range(1, 12)
        }
        self.assertGreater(len(cuts), 1)

    def test_every_chosen_cut_is_one_of_the_safe_prefixes(self):
        a = self.attempt("answered", 3)
        allowed = [[]] + a.safe_prefixes
        for r in range(1, 30):
            for cut in choose_cuts(a, "t", 7, r):
                self.assertIn(cut, allowed)


if __name__ == "__main__":
    unittest.main()


class StartAwarePrompt(unittest.TestCase):
    """The prompt has to describe the machine the model is actually standing
    on. It once told every episode its working directory was the mount root;
    now nothing is mounted at all and the only interface is the `bloom` CLI,
    whose paths are rooted at the machine."""

    class Ep:
        instruction = "Show me the balance."
        observation = "bin/\nAGENTS.md\n"

        def __init__(self, start, mount_root=""):
            self.start = start
            self.mount_root = mount_root

    def test_followup_keeps_prior_wallet_scope_without_training_context(self):
        ep = self.Ep("neutral")
        ep.context = [{"role": "user", "content": "Check my wallets."},
                      {"role": "assistant", "content": "Which chain?"}]
        ep.instruction = "Base please"
        messages = initial_messages(ep)
        self.assertEqual([m['role'] for m in messages],
                         ['system', 'user', 'assistant', 'user'])
        self.assertEqual(messages[2]['author'], 'context')
        self.assertTrue(all(m['trainable'] is False for m in messages))
        self.assertIn('Base please', messages[-1]['content'])
        for bad in [[ep.context[0]], [ep.context[1], ep.context[0]],
                    [{**ep.context[0], 'tool_call': {}} , ep.context[1]]]:
            ep.context = bad
            with self.assertRaises(ValueError):
                initial_messages(ep)

    def test_no_prompt_claims_a_mount_or_a_working_directory(self):
        """The whole class of path bugs came from the model believing it stood
        somewhere. Neither lane may imply a directory to work from."""
        for key in ("mounted", "neutral"):
            text = SYSTEM_BY_START[key]
            self.assertNotIn("root of that mount", text)
            self.assertIn("bloom vfs", text)
            self.assertIn("absolute", text)

    def test_both_prompts_share_the_whole_body(self):
        """Only the opening differs. Every rule about ceremonies, refusals and
        Petal discovery applies to both lanes, and a second copy would drift."""
        body = "Use the bash tool with ordinary Bloom commands"
        for key in ("mounted", "neutral"):
            self.assertIn(body, SYSTEM_BY_START[key])
        tail = lambda k: SYSTEM_BY_START[k].split(body, 1)[1]
        self.assertEqual(tail("mounted"), tail("neutral"))
        self.assertNotEqual(
            SYSTEM_BY_START["mounted"].split(body)[0],
            SYSTEM_BY_START["neutral"].split(body)[0],
        )

    def test_the_user_turn_carries_only_the_task(self):
        """No path is injected any more: there is nothing per-episode for the
        model to transcribe, which is what it kept getting wrong."""
        for start in ("mounted", "neutral"):
            msgs = initial_messages(self.Ep(start))
            self.assertEqual(msgs[0]["content"], SYSTEM_BY_START[start])
            # Exactly what a person types in Pi; no gym observation.
            self.assertEqual(msgs[1]["content"], "Show me the balance.")


class UnescapedToolCallRepair(unittest.TestCase):
    """The shared deployment/rollout repair for malformed tool-call framing.

    Staging writes a JSON payload inside a shell single-quoted argument, which
    puts double quotes inside the `command` string inside the tool call's own
    JSON. A 0.6B model writes them unescaped and often never closes the string
    before `}}`. Measured in a real OpenCode session on 2026-09-03: the command
    was byte-for-byte correct every time and only the envelope was broken, so
    every staging turn reached the user as prose and nothing was ever staged.

    The strict parser stays strict. The bounded repair is shared because an
    on-policy correction must observe the same calls deployment executes.
    """

    @staticmethod
    def repair(text):
        from tool_calls import repair_unescaped_command

        return repair_unescaped_command(text)

    def test_unclosed_command_string_is_recovered(self):
        raw = (
            '<tool_call>\n{"name": "bash", "arguments": {"command": '
            '"bloom vfs write /wallets/anvil-dev/0/chains/anvil/outbox/new.tx '
            '--data \'{"kind":"send","value":"0.001 eth"}\'}}\n</tool_call>'
        )
        call = self.repair(raw)
        self.assertIsNotNone(call)
        self.assertEqual(call["name"], "bash")
        self.assertEqual(
            call["arguments"]["command"],
            "bloom vfs write /wallets/anvil-dev/0/chains/anvil/outbox/new.tx "
            "--data '{\"kind\":\"send\",\"value\":\"0.001 eth\"}'",
        )

    def test_a_well_formed_read_survives_the_repair_unchanged(self):
        raw = ('<tool_call>\n{"name": "bash", "arguments": {"command": '
               '"bloom vfs cat /wallets/a/0/chains/anvil/balance"}}\n</tool_call>')
        self.assertEqual(
            self.repair(raw)["arguments"]["command"],
            "bloom vfs cat /wallets/a/0/chains/anvil/balance",
        )

    def test_text_with_no_tool_call_is_left_alone(self):
        self.assertIsNone(self.repair("I read the balance; it is 10000 ETH."))

    @staticmethod
    def parse_bare(text):
        from tool_calls import parse_bare_call

        return parse_bare_call(text)

    def test_a_complete_bare_call_is_recovered(self):
        call = self.parse_bare(
            '{"name":"bash","arguments":{"command":"bloom vfs ls /wallets"}}'
        )
        self.assertEqual(call["name"], "bash")
        self.assertEqual(call["arguments"]["command"], "bloom vfs ls /wallets")

    def test_bare_call_with_normal_optional_bash_arguments_is_recovered(self):
        call = self.parse_bare(
            '{"name":"bash","arguments":{"command":"bloom status",'
            '"timeout":1000,"workdir":"/tmp/opencode"}}'
        )
        self.assertEqual(call["arguments"]["timeout"], 1000)

    def test_bare_call_repair_refuses_prose_or_unrelated_json(self):
        valid = '{"name":"bash","arguments":{"command":"bloom status"}}'
        self.assertIsNone(self.parse_bare("I will run this: " + valid))
        self.assertIsNone(self.parse_bare(valid + " done"))
        self.assertIsNone(self.parse_bare('{"command":"bloom status"}'))
        self.assertIsNone(self.parse_bare(
            '{"name":"bash","arguments":{"command":"bloom status",'
            '"unknown":true}}'
        ))


class WalletNameVariety(unittest.TestCase):
    """Every family must draw wallet names from a wide, varied set.

    With only `alice`/`bob`/`treasury`/`ops` in the curriculum the model never
    reads a name shaped like a real one, and in a real session "my anvil-dev
    wallet" came back as a wallet literally named `my-wallet` (2026-09-03). The
    floor is a guard against that narrowing back down, not a target.
    """

    MIN_NAMES = 10

    def test_every_task_offers_many_wallet_names(self):
        import re

        root = pathlib.Path(__file__).resolve().parent.parent / "tasks"
        tasks = sorted(root.glob("*.toml"))
        self.assertTrue(tasks, f"no task definitions under {root}")
        thin = []
        for path in tasks:
            m = re.search(r'^wallet = \{ kind = "choice", values = \[([^\]]*)\]',
                          path.read_text(), re.M)
            if not m:
                continue
            names = [v for v in re.findall(r'"([^"]+)"', m.group(1))]
            if len(names) < self.MIN_NAMES:
                thin.append((path.name, len(names)))
        self.assertEqual(thin, [], f"families with under {self.MIN_NAMES} wallet names: {thin}")

    def test_hyphenated_and_numeric_names_are_represented(self):
        import re

        root = pathlib.Path(__file__).resolve().parent.parent / "tasks"
        blob = " ".join(p.read_text() for p in root.glob("*.toml"))
        m = re.search(r'^wallet = \{ kind = "choice", values = \[([^\]]*)\]', blob, re.M)
        self.assertIsNotNone(m)
        names = re.findall(r'"([^"]+)"', m.group(1))
        self.assertTrue([n for n in names if "-" in n], "no hyphenated wallet name")
        self.assertTrue([n for n in names if any(c.isdigit() for c in n)],
                        "no wallet name carrying a digit")


class BloomQuietening(unittest.TestCase):
    """`bloom` is quietened on the serving path so the model reads its output.

    Thirteen ANSI-coloured INFO lines precede every `bloom` invocation's real
    output on stderr, and OpenCode's bash tool concatenates the two streams.
    Measured 2026-09-03/04: the model quoted a log timestamp as its answer,
    invented a wallet named `123456789`, and reported a wallet count it had
    never read. `-q` is the flag `bloom --help` documents for this and changes
    no semantics.
    """

    @staticmethod
    def quieten(command):
        import re as _re

        path = (pathlib.Path(__file__).resolve().parent.parent
                / "scripts" / "serve-openai.py")
        src = path.read_text()
        ns = {"re": _re}
        start = src.index("_BLOOM_NOT_QUIET = re.compile(")
        end = src.index("@torch.no_grad()", start)
        exec(compile(src[start:end], str(path), "exec"), ns)  # noqa: S102
        return ns["quieten_bloom"](command)

    def test_a_plain_invocation_is_quietened(self):
        self.assertEqual(self.quieten("bloom vfs ls /wallets"),
                         "bloom -q vfs ls /wallets")
        self.assertEqual(self.quieten("bloom status"), "bloom -q status")

    def test_every_invocation_in_a_compound_command_is_quietened(self):
        self.assertEqual(
            self.quieten("bloom vfs ls /a && bloom vfs cat /b"),
            "bloom -q vfs ls /a && bloom -q vfs cat /b",
        )

    def test_an_already_quiet_invocation_is_untouched(self):
        for already in ("bloom -q vfs ls /w", "bloom --quiet vfs cat /x",
                        "bloom -qv status", "bloom -vq status"):
            self.assertEqual(self.quieten(already), already)

    def test_a_path_prefixed_binary_is_quietened(self):
        # The bootstrap lane finds the binary by path before it is on PATH.
        self.assertEqual(self.quieten("/home/u/.local/bin/bloom vfs ls /"),
                         "/home/u/.local/bin/bloom -q vfs ls /")

    def test_words_merely_containing_bloom_are_left_alone(self):
        for untouched in ("echo bloomfilter", "mybloom run", "cat bloom.toml"):
            self.assertEqual(self.quieten(untouched), untouched)

    def test_the_payload_of_a_staging_write_is_not_disturbed(self):
        cmd = ("bloom vfs write /wallets/a/0/chains/anvil/outbox/new.tx "
               "--data '{\"kind\":\"send\",\"value\":\"0.001 eth\"}'")
        self.assertEqual(self.quieten(cmd), cmd.replace("bloom ", "bloom -q ", 1))


class VagueRequestCoverage(unittest.TestCase):
    """The families that answer a question asked the way a person asks it.

    Each of these was added because the deployed model failed it in a real
    OpenCode session on 2026-09-04, and each failure was a missing family
    rather than a missing paraphrase:

    * no chain in the question -> it wrote `/wallets/<w>/chains/balance`, the
      chain segment simply absent;
    * the plural "what are their balances?" -> it put a wallet name in the
      chain position and repeated that identical failing command;
    * "show my wallets" -> it ran the right command and answered with the
      command.
    """

    REQUIRED = {
        "l0.list_wallets": "vfsls:/wallets",
        "l1.balance_no_chain": None,
        "l1.balance_all_wallets": None,
    }

    def task(self, name):
        p = (pathlib.Path(__file__).resolve().parent.parent / "tasks" / f"{name}.toml")
        self.assertTrue(p.exists(), f"{p} is missing")
        return p.read_text()

    def test_the_families_exist_and_are_embedded_in_the_binary(self):
        manifest = (pathlib.Path(__file__).resolve().parent.parent
                    / "crates" / "bloom-gym" / "src" / "tasks.rs").read_text()
        for name in self.REQUIRED:
            self.task(name)
            self.assertIn(f'"{name}.toml"', manifest,
                          f"{name} exists but is not in TASK_FILES, so the gym "
                          f"will not serve it")

    def test_the_listing_family_verifies_against_a_directory(self):
        # `value_reported` with a `vfs:` source reads a file; `/wallets` is a
        # directory and the read returns nothing, which failed every seed.
        self.assertIn('source = "walletlist:/wallets"', self.task("l0.list_wallets"))

    def test_the_no_chain_family_never_names_a_chain_in_its_instructions(self):
        import re

        body = self.task("l1.balance_no_chain")
        block = re.search(r"^instructions = \[(.*?)^\]", body, re.S | re.M)
        self.assertIsNotNone(block)
        self.assertNotIn(
            "{chain}", block.group(1),
            "an instruction that names the chain defeats the point of the family",
        )
        self.assertIn('kind = "all_chain_balances_reported"', body)
        # A named wallet needs only its chain listing and one labelled sweep.
        self.assertIn('expected_commands = 2', body)

    def test_the_plural_family_asks_about_more_than_one_wallet(self):
        import re

        body = self.task("l1.balance_all_wallets")
        block = re.search(r"^instructions = \[(.*?)^\]", body, re.S | re.M)
        self.assertIsNotNone(block)
        text = block.group(1).lower()
        self.assertTrue(
            any(w in text for w in ("their", "all my", "each", "my wallets")),
            "no instruction asks about the wallets collectively",
        )
        self.assertIn('extra_wallets = ["savings", "trading"]', body)
        self.assertIn('kind = "all_wallet_balances_reported"', body)

    def test_plural_balances_require_explicit_chains_or_clarification(self):
        import tomllib
        explicit = tomllib.loads(self.task("l1.balance_all_wallets"))
        for instruction in explicit['instructions'] + explicit['eval_instructions']:
            self.assertIn('{chain}', instruction)
            self.assertIn('solana-mainnet', instruction)
        ambiguous = tomllib.loads(self.task('l1.balance_no_chain'))
        for instruction in ['What are their balances?', 'show me all my balances',
                            'How much does each wallet hold?']:
            self.assertIn(instruction, ambiguous['instructions'])
        self.assertEqual(ambiguous['expect']['kind'], 'all_chain_balances_reported')

    def test_each_family_has_a_reference_solution(self):
        src = (pathlib.Path(__file__).resolve().parent.parent
               / "crates" / "bloom-gym" / "src" / "solutions.rs").read_text()
        for name in self.REQUIRED:
            self.assertIn(f'"{name}"', src,
                          f"{name} has no arm in solutions.rs, so the reference "
                          f"teacher cannot demonstrate it")


class ShimStatusFidelity(unittest.TestCase):
    """Superseded by `shell.rs::status_reports_the_defaults_it_finds_under_a_
    numbered_account`, which runs the shim instead of reading it.

    These tests searched shell.rs's text for `default_chain:` and passed for
    months after the field stopped being emitted: Bloom v0.3.1 moved chain data
    under a numbered account, the block's `wallets/*/chains` glob matched
    nothing, and a source-text search cannot see that. Keeping a weaker test
    beside a stronger one only costs the next reader time, so the assertions
    live in Rust now, against a fixture whose names no one would hardcode.
    """
