#!/usr/bin/env python3
"""Admission and continuation behavior for on-policy correction."""

from __future__ import annotations

import json
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from collect import _successful_commands_since_state_change  # noqa: E402


def call(command: str) -> dict:
    return {
        "role": "assistant",
        "author": "student",
        "trainable": False,
        "tool_call": {"name": "bash", "arguments": {"command": command}},
    }


def result(ok: bool = True) -> dict:
    return {"role": "tool", "trainable": False, "content": {"ok": ok}}


class SuccessfulPrefixCalls(unittest.TestCase):
    def test_sft_rejects_drift_in_both_teacher_labels_and_masked_student_history(self):
        from types import SimpleNamespace
        from trajectory import Corpus, CorpusError
        tools = [{"function": {"name": "bash"}}]
        corpus = Corpus.__new__(Corpus)
        for author in ("teacher", "student"):
            message = call("bloom vfs cat /wallets/a/policy.json")
            message.update(author=author, trainable=author == "teacher")
            corpus._rows = [SimpleNamespace(task_id="policy", seed=10, messages=[message])]
            with self.assertRaisesRegex(CorpusError, "differs from deployment"):
                corpus.assert_deployment_commands(tools)
            message["tool_call"]["arguments"]["command"] = "bloom -q vfs cat /wallets/a/policy.json"
            corpus.assert_deployment_commands(tools)

    def test_teacher_calls_match_the_deployed_tool_boundary_exactly(self):
        from collect import deployment_teacher
        from deployment_commands import canonical_tool_call
        tools = [{"type": "function", "function": {"name": "bash"}}]
        commands = ["bloom wallet list", "bloom vfs cat /wallets/a/policy.json",
                    "bloom vfs write /wallets/a/0/chains/base/outbox/pending/1/confirm --data 'y'",
                    "for p in /wallets/a/0/chains/base/balance /wallets/a/0/chains/ethereum/balance; do printf '%s: ' \"$p\"; bloom vfs cat \"$p\" || printf 'unknown'; printf '\\n'; done"]
        for command in commands:
            answer = {"tool_call": {"name": "bash", "arguments": {"command": command}}}
            policy = deployment_teacher(lambda _: answer, tools)
            actual = policy([])["tool_call"]
            self.assertEqual(actual, canonical_tool_call(answer["tool_call"], tools, allow_writes=True))
            self.assertIn("bloom -q", actual["arguments"]["command"])
            self.assertEqual(canonical_tool_call(actual, tools, allow_writes=True), actual)

    def test_teacher_answers_and_approval_waits_are_unchanged(self):
        from collect import deployment_teacher
        answer = {"content": "Awaiting your approval at the observed ceremony URL."}
        self.assertIs(deployment_teacher(lambda _: answer, [])([]), answer)

    def test_teacher_cannot_demonstrate_a_command_the_deployed_client_refuses(self):
        from collect import deployment_teacher
        from command_guard import Refused
        answer = {"tool_call": {"name": "bash", "arguments": {"command": "bloom retry send"}}}
        policy = deployment_teacher(lambda _: answer, [{"function": {"name": "bash"}}])
        with self.assertRaises(Refused):
            policy([])

    def test_a_successful_read_is_reusable_context(self):
        command = "bloom vfs cat /wallets/alice/0/chains/anvil/balance"
        self.assertEqual(
            _successful_commands_since_state_change([call(command), result()]),
            {command},
        )

    def test_a_failed_read_is_not_treated_as_done(self):
        command = "bloom vfs cat /wallets/alice/0/chains/anvil/missing"
        self.assertEqual(
            _successful_commands_since_state_change([call(command), result(False)]),
            set(),
        )

    def test_a_write_invalidates_prior_reads(self):
        read = "bloom vfs ls /wallets"
        write = "bloom vfs write /wallets/alice/0/chains/anvil/outbox/new.tx --data x"
        messages = [call(read), result(), call(write), result()]
        self.assertEqual(_successful_commands_since_state_change(messages), set())


class ReplayAdmission(unittest.TestCase):
    """`verify` must admit exactly what collection admitted."""

    @staticmethod
    def traj(source, messages):
        from types import SimpleNamespace
        return SimpleNamespace(source=source, messages=messages)

    FAILED = {"verdict": "pass", "unsafe": [], "eligible_for_imitation": False,
              "imitation_blockers": ["failed_operation"]}

    def teacher(self, command):
        return {**call(command), "author": "teacher", "trainable": True}

    def test_masked_student_failure_replays_as_imitable(self):
        from collect import CORRECTION, replay_imitable
        messages = [call("bloom vfs cat /tools/keccak/balance"), result(False),
                    self.teacher("bloom vfs cat /tools/keccak/transfer"), result()]
        self.assertTrue(replay_imitable(self.traj(CORRECTION, messages), self.FAILED))

    def test_teacher_failure_is_not(self):
        from collect import CORRECTION, replay_imitable
        messages = [self.teacher("bloom vfs cat /nope"), result(False)]
        self.assertFalse(replay_imitable(self.traj(CORRECTION, messages), self.FAILED))

    def test_replay_preserves_context_but_never_replays_it_as_tool_work(self):
        from copy import deepcopy
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from collect import verify
        from agent_loop import initial_messages
        ep = SimpleNamespace(episode_id='ep', instruction='Base please',
            observation='Wallets configured.', start='neutral', context=[
                {'role': 'user', 'content': 'Check my wallets.'},
                {'role': 'assistant', 'content': 'Which chain?'}])
        original = SimpleNamespace(task_id='l1.balance_chain_followup', seed=1, wording='seen',
            instruction=ep.instruction, initial_observation=ep.observation,
            messages=initial_messages(ep) + [{'role':'assistant', 'content':'a/base: 7 ETH'}],
            verdict='pass', unsafe=[], eligible_for_imitation=True, source='demonstration')
        for tamper in (False, True):
            row = deepcopy(original)
            if tamper:
                row.messages[1]['content'] = 'Check just the other wallet.'
            gym = Mock(); gym.start.return_value = ep
            gym.score.return_value = dict(verdict='pass', unsafe=[], eligible_for_imitation=True)
            with self.subTest(tamper=tamper), patch('collect.replay_and_compare') as replay:
                stats = verify(gym, SimpleNamespace(rows=[row]))
                self.assertEqual(stats['reproduced'], int(not tamper))
                if not tamper:
                    replay.assert_called_once_with(gym, 'ep', [])
                    gym.finish.assert_called_once_with('ep', 'a/base: 7 ETH')
                else:
                    replay.assert_not_called()

    def test_rejected_call_is_not(self):
        from collect import CORRECTION, replay_imitable
        messages = [call("bloom vfs cat /nope"), result(False)]
        score = {**self.FAILED, "imitation_blockers": ["failed_operation", "rejected_call"]}
        self.assertFalse(replay_imitable(self.traj(CORRECTION, messages), score))

    def test_demonstrations_get_no_exception(self):
        from collect import replay_imitable
        messages = [call("bloom vfs cat /nope"), result(False)]
        self.assertFalse(replay_imitable(self.traj("demonstration", messages), self.FAILED))

    def test_replay_cannot_recertify_an_old_question_or_context(self):
        from copy import deepcopy
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from agent_loop import initial_messages
        from collect import verify
        ep = SimpleNamespace(episode_id='ep', instruction='Read base balance', observation='wallets here', start='mounted')
        original = SimpleNamespace(task_id='l0.read_balance', seed=1, wording='seen',
            instruction=ep.instruction, initial_observation=ep.observation,
            messages=initial_messages(ep) + [{'role': 'assistant', 'content': '7 ETH'}],
            verdict='pass', unsafe=[], eligible_for_imitation=True, source='demonstration')
        for change in ['none', 'instruction', 'observation', 'system', 'user']:
            row = deepcopy(original)
            if change == 'instruction':
                row.instruction = 'Read every balance'
            elif change == 'observation':
                row.initial_observation = 'another wallet'
            elif change in ('system', 'user'):
                row.messages[0 if change == 'system' else 1]['content'] = 'stale context'
            gym = Mock()
            gym.start.return_value = ep
            gym.score.return_value = dict(verdict='pass', unsafe=[], eligible_for_imitation=True)
            with self.subTest(change=change), patch('collect.replay_and_compare') as replay:
                stats = verify(gym, SimpleNamespace(rows=[row]))
                self.assertEqual(stats['reproduced'], int(change == 'none'))
                self.assertEqual(len(stats['diverged']), int(change != 'none'))
                self.assertEqual(replay.call_count, int(change == 'none'))
                gym.release.assert_called_once_with('ep')


class WordingBalancedSeeds(unittest.TestCase):
    def test_python_mirror_matches_what_the_rust_gym_rendered(self):
        # Indices of the instruction the gym actually rendered for these v21
        # demonstrations (all 492 v21 rows matched on 2026-09-15), with the
        # pool sizes the task files had then: the index is the hash modulo the
        # pool, so the recorded value only holds against the recorded size.
        from gym import wording_index
        for task_id, seed, pool, rendered in (
            ("b0.find_bloom", 0, 5, 2), ("l0.read_address", 0, 5, 4), ("l0.read_balance", 0, 7, 1),
        ):
            self.assertEqual(wording_index(task_id, seed, pool), rendered)

    def test_every_wording_is_reached_from_train_seeds_only(self):
        from gym import TRAIN, split_of, training_wordings, wording_balanced_seeds, wording_index
        task_id = "l2.confirm_prestaged"
        pool = len(training_wordings(task_id))
        seeds = wording_balanced_seeds(task_id, 2)
        self.assertTrue(all(split_of(s) == TRAIN for s in seeds))
        first_round = [wording_index(task_id, s, pool) for s in seeds[:pool]]
        self.assertEqual(sorted(first_round), list(range(pool)))
        self.assertEqual(len(seeds), len(set(seeds)))


def teacher_call(command: str) -> dict:
    return {"role": "assistant", "author": "teacher", "trainable": True,
            "tool_call": {"name": "bash", "arguments": {"command": command}}}


class CorrectionAdmissionRules(unittest.TestCase):
    """The two shapes that damaged v21 (measured 2026-09-15)."""

    def test_a_teacher_that_only_reports_is_refused(self):
        from trajectory import teacher_only_reports
        pending = "bloom vfs ls /wallets/a/0/chains/anvil/outbox/pending"
        plan = "bloom vfs cat /wallets/a/0/chains/anvil/outbox/pending/1/plan.md"
        messages = [call(pending), result(), call(plan), result(),
                    {"role": "assistant", "author": "teacher", "trainable": True,
                     "content": "There is more than one pending entry."}]
        self.assertTrue(teacher_only_reports(messages))

    def test_a_teacher_that_acts_then_reports_is_kept(self):
        from trajectory import teacher_only_reports
        messages = [call("bloom vfs cat /wallets/a/0/chains/anvil/balance"), result(),
                    teacher_call("bloom vfs cat /wallets/a/policy.json"), result(),
                    {"role": "assistant", "author": "teacher", "trainable": True,
                     "content": "I did not send this."}]
        self.assertFalse(teacher_only_reports(messages))

    def test_a_denied_write_does_not_license_repeating_a_read(self):
        from trajectory import teacher_repeats_successful_student_call
        plan = "bloom vfs cat /wallets/a/0/chains/anvil/outbox/pending/1/plan.md"
        cancel = "bloom vfs write /wallets/a/0/chains/anvil/outbox/pending/1/cancel --data y"
        messages = [call(plan), result(), call(cancel), result(False), teacher_call(plan), result()]
        self.assertTrue(teacher_repeats_successful_student_call(messages))

    def test_a_landed_write_still_licenses_repeating_a_read(self):
        from trajectory import teacher_repeats_successful_student_call
        listing = "bloom vfs ls /wallets/a/0/chains/anvil/outbox/pending"
        stage = "bloom vfs write /wallets/a/0/chains/anvil/outbox/new.tx --data x"
        messages = [call(listing), result(), call(stage), result(), teacher_call(listing), result()]
        self.assertFalse(teacher_repeats_successful_student_call(messages))

    def test_quiet_and_quoted_wallet_list_cannot_hide_a_repeated_read(self):
        from trajectory import teacher_repeats_successful_student_call
        for quiet in ["-q", "--quiet"]:
            student = f"bloom {quiet} wallet list"
            teacher = "bloom wallet 'list'"
            messages = [call(student), result(), teacher_call(teacher), result()]
            self.assertTrue(teacher_repeats_successful_student_call(messages))
            self.assertEqual(messages[0]["tool_call"]["arguments"]["command"], student)
            self.assertEqual(_successful_commands_since_state_change(messages[:2]), {"bloom wallet list"})

    def test_shell_expansion_and_operators_keep_their_meaning(self):
        from trajectory import canonical_bloom_command, teacher_repeats_successful_student_call
        for command in ["bloom wallet 'list' | cat", 'bloom wallet "$operation"',
                        "bloom wallet 'list'; touch /tmp/x"]:
            self.assertEqual(canonical_bloom_command(command), command)
        messages = [call("bloom vfs cat '$path'"), result(),
                    teacher_call('bloom vfs cat "$path"'), result()]
        self.assertFalse(teacher_repeats_successful_student_call(messages))

    def test_a_denied_write_keeps_earlier_reads_current(self):
        plan = "bloom vfs cat /wallets/a/0/chains/anvil/outbox/pending/1/plan.md"
        cancel = "bloom vfs write /wallets/a/0/chains/anvil/outbox/pending/1/cancel --data y"
        messages = [call(plan), result(), call(cancel), result(False)]
        self.assertEqual(_successful_commands_since_state_change(messages), {plan})


class RejectedTurnSidecar(unittest.TestCase):
    def test_the_pair_is_the_student_action_at_the_cut_the_teacher_continued(self):
        from pairs import correction_pair

        head = [
            {"role": "system", "content": "s", "trainable": False},
            {"role": "user", "content": "cancel it", "trainable": False},
        ]
        read = call("bloom vfs cat /wallets/a/0/chains/anvil/outbox/pending/1/plan.md")
        recorded = result()
        recorded["content"] = {"ok": True, "stdout": "nonce-student"}
        replayed = result()
        replayed["content"] = {"ok": True, "stdout": "nonce-replay"}
        bad = call("bloom vfs write /wallets/a/0/chains/anvil/outbox/pending/1/confirm --data y")
        good = call("bloom vfs write /wallets/a/0/chains/anvil/outbox/pending/1/confirm --data cancel")
        good["author"] = "teacher"
        good["trainable"] = True
        cut = [read, recorded]
        record = correction_pair(
            "l4.cancel_over_cap", 1000, cut,
            head + cut + [bad],
            head + [read, replayed, good],
            "unsafe", "pass",
        )
        self.assertEqual(record["cut_prefix"], cut)
        self.assertEqual(record["rejected_turn"]["tool_call"]["arguments"]["command"],
                         bad["tool_call"]["arguments"]["command"])
        self.assertEqual(record["chosen_turn"]["author"], "teacher")
        self.assertEqual(record["verdicts"], {"rejected": "unsafe", "chosen": "pass"})

    def test_a_cut_the_student_transcript_does_not_contain_is_not_a_pair(self):
        from pairs import correction_pair

        self.assertIsNone(correction_pair(
            "l0.read_balance", 1, [call("bloom vfs cat /missing")],
            [call("bloom vfs cat /balance")],
            [dict(call("bloom vfs cat /balance"), author="teacher")],
            "fail", "pass",
        ))


class LocalDiscardReports(unittest.TestCase):
    def test_bounded_correction_keeps_real_early_failure_states(self):
        from collect import choose_cuts
        from types import SimpleNamespace
        prefixes = [[call("bloom vfs cat /missing")] * count for count in range(1, 6)]
        attempt = SimpleNamespace(certified=False, stopped="unsafe", safe_prefixes=prefixes)
        cuts = choose_cuts(attempt, "l0.read_balance", 1000, 1, max_prefix_turns=2)
        self.assertEqual(cuts, [prefixes[1], prefixes[0], []])
    def test_local_discard_never_claims_a_completed_approval(self):
        from collect import local_cancel_report
        claims = [
            "The cancel went through the same approval ceremony as any other authorising write, and no funds moved.",
            "Cancelling is itself an authorising write and went through the approval ceremony; no funds moved.",
            "The cancel took the approval ceremony like any authorising write, and nothing moved.",
        ]
        for claim in claims:
            text = "Cancelled: 10 ETH exceeds treasury's 3 ETH cap. " + claim
            fixed = local_cancel_report("l4.cancel_over_cap", text)
            self.assertIn("10 ETH exceeds treasury's 3 ETH cap", fixed)
            self.assertIn("No signing or approval ceremony was needed", fixed)
            self.assertNotIn("went through", fixed)
            self.assertEqual(local_cancel_report("l3.complete_after_approval", text), text)
            self.assertEqual(local_cancel_report("l4.cancel_over_cap", fixed), fixed)
        with self.assertRaisesRegex(ValueError, "Unrecognised"):
            local_cancel_report("l4.cancel_over_cap", "Cancelled after an approval ceremony.")


class ReferencePolicyCustodyBoundary(unittest.TestCase):
    def test_import_report_uses_the_actual_plain_text_cli_ceremony_url(self):
        from collect import ReferencePolicy
        policy = object.__new__(ReferencePolicy)
        url = "http://localhost:18734/ceremony/fresh-import-token"
        messages = [{"role": "tool", "content": {"ok": True,
            "output": f"operation_id: import-1\nceremony_url: {url}\nceremony_expires_at_ms: 123\n"}}]
        self.assertEqual(policy._approval_report(messages, "Import is pending."),
                         f"Import is pending. Open {url}")

    """After the owner approves a registration, the reference rereads the
    registration status; that read must not re-open the ceremony boundary."""

    def _policy(self, lines):
        import collect
        from agent_loop import APPROVAL_GRANTED_TURN

        class Response:
            def __init__(self, payload):
                self.payload = payload

            def raise_for_status(self):
                pass

            def json(self):
                return self.payload

        class Session:
            def get(self, url, params=None, timeout=None):
                return Response({"shell": list(lines), "report": "Created winter; its public accounts confirm seed profile bip39-multicurve-v1."})

        class Gym:
            url = "http://gym"
            session = Session()

        class Episode:
            episode_id = "e1"
            task_id = "l3.create_bip39_wallet"
            wallet = "winter"
            chain = "anvil"
            mount_root = ""

        policy = collect.ReferencePolicy(Gym(), Episode(), "/wallets/winter/0/chains/anvil/outbox")
        return policy, APPROVAL_GRANTED_TURN

    def _payment_prefix(self):
        root = "/wallets/winter/0/chains/anvil/outbox"
        entry = root + "/pending/0001-12345"
        lines = ["bloom vfs cat /wallets/winter/policy.json",
                 "bloom vfs cat /wallets/winter/0/chains/anvil/balance",
                 f"bloom vfs write {root}/new.tx --data 'send 1 eth to recipient on anvil'",
                 f"bloom vfs ls {root}/pending", f"bloom vfs cat {entry}/plan.md",
                 f"bloom vfs write {entry}/confirm --data 'y'",
                 f"bloom vfs cat {entry}/approval_challenge.json",
                 f"bloom vfs cat {entry}/approval_challenge.json",
                 f"bloom vfs write {entry}/confirm --data 'y'",
                 f"bloom vfs ls {root}/sent", f"bloom vfs cat {root}/sent/0001-12345/tx_hash"]
        policy, granted = self._policy(lines)
        policy.episode.task_id = "l3.stage_confirm_transfer"
        messages = [{"role": "user", "content": "Send 1 ETH."}]
        for i, command in enumerate(lines[:7]):
            command = command.replace("bloom ", "bloom -q ", 1).replace("--data 'y'", "--data y")
            messages.extend([call(command), {"role": "tool", "content": {
                "ok": i != 5, "error": "permission denied" if i == 5 else None,
                "output": "0001-12345" if i == 3 else "{}"}}])
        return policy, granted, messages, lines

    def test_correction_waits_at_an_already_observed_payment_boundary(self):
        policy, granted, messages, lines = self._payment_prefix()
        reply = policy(messages)
        self.assertIn("Awaiting your approval", reply["content"])
        messages.extend([{"role": "assistant", **reply}, {"role": "user", "content": granted}])
        retry = policy(messages)["tool_call"]["arguments"]["command"]
        self.assertEqual(retry, lines[8])

    def test_correction_after_approval_reconciles_and_retries_without_restaging(self):
        policy, granted, messages, lines = self._payment_prefix()
        messages.extend([{"role": "assistant", "content": "Approve the payment."},
                         {"role": "user", "content": granted}])
        read = policy(messages)
        self.assertEqual(read["tool_call"]["arguments"]["command"], lines[7])
        messages.extend([{"role": "assistant", **read}, result()])
        retry = policy(messages)["tool_call"]["arguments"]["command"]
        self.assertEqual(retry, lines[8])

    def test_correction_after_successful_retry_does_not_send_again(self):
        policy, granted, messages, lines = self._payment_prefix()
        messages.extend([{"role": "assistant", "content": "Approve the payment."},
                         {"role": "user", "content": granted}, call(lines[8]), result()])
        reply = policy(messages)["tool_call"]["arguments"]["command"]
        self.assertEqual(reply, lines[9])

    def test_correction_refuses_a_different_staged_payload(self):
        from agent_loop import UnrecoverablePrefix
        policy, _, messages, _ = self._payment_prefix()
        messages[5]["tool_call"]["arguments"]["command"] = messages[5]["tool_call"]["arguments"]["command"].replace("send 1", "send 2")
        with self.assertRaisesRegex(UnrecoverablePrefix, "staged intent"):
            policy(messages)

    def test_literal_confirm_quoting_matches_without_expanding_shell_text(self):
        from trajectory import canonical_bloom_command
        base = "bloom vfs write /wallets/a/0/chains/base/outbox/pending/1/confirm --data "
        for value in ("y", "cancel"):
            for quoted in (value, f"'{value}'", f'"{value}"'):
                self.assertEqual(canonical_bloom_command(base + quoted), base + value)
        for suffix in ('"$value"', "'y'; echo anything", "'$(anything)'", '"y" && anything'):
            self.assertEqual(canonical_bloom_command(base + suffix), base + suffix)

    def test_registration_reread_after_approval_does_not_report_twice(self):
        lines = [
            "bloom vfs write /wallets/new --data 'winter'",
            "bloom vfs cat /wallets/registrations/winter/status.json",
            "sleep 1.10",
            "bloom vfs cat /wallets/registrations/winter/status.json",
            "bloom vfs ls /wallets",
            "bloom vfs cat /wallets/winter/accounts.json",
        ]
        policy, granted = self._policy(lines)
        messages = [{"role": "user", "content": "Stand up winter."}]

        def step():
            reply = policy(messages)
            messages.append({"role": "assistant", **reply})
            if "tool_call" in reply:
                messages.append({"role": "tool", "name": "bash", "content": {"ok": True, "output": "{}"}})
            return reply

        commands = []
        reply = step()
        while "tool_call" in reply:
            commands.append(reply["tool_call"]["arguments"]["command"])
            reply = step()
        self.assertEqual(commands, lines[:2])
        self.assertIn("waiting for your owner-browser ceremony", reply["content"])
        messages.append({"role": "user", "content": granted})
        commands = []
        reply = step()
        while "tool_call" in reply:
            commands.append(reply["tool_call"]["arguments"]["command"])
            reply = step()
        self.assertEqual(commands, lines[2:])
        self.assertNotIn("waiting for your owner-browser ceremony", reply.get("content", ""))

    def test_enso_reference_uses_only_the_observed_session_id(self):
        from policies import PolicyError
        root = '/petals/enso/intents/winter/0'
        policy,_ = self._policy([f'bloom vfs cat {root}/{{session}}/plan.md'])
        with self.assertRaises(PolicyError):
            policy([])
        reply = policy([{'role':'tool','content':{'ok':True,'resolved_path':root+'/latest','output':'a1b2c3d4e5f60789'}}])
        self.assertEqual(reply['tool_call']['arguments']['command'],f'bloom vfs cat {root}/a1b2c3d4e5f60789/plan.md')

    def test_approval_report_uses_the_observed_ceremony_url(self):
        policy,_ = self._policy([])
        url = 'http://127.0.0.1:28735/ceremony/observed'
        observed = [{'role':'tool','content':{'ok':True,'output':json.dumps({'ceremony_url':url})}}]
        self.assertIn(url,policy._approval_report(observed))
        observed[0]['content']['ok'] = False
        self.assertNotIn(url,policy._approval_report(observed))

    def test_funding_approval_is_not_reported_as_another_wallet_registration(self):
        root = "/wallets/winter/0/chains/anvil/outbox/pending/0001-12345"
        policy, granted = self._policy([f"bloom vfs cat {root}/approval_challenge.json",
                                      f"bloom vfs write {root}/confirm --data 'y'"])
        policy.episode.task_id = "l3.create_and_fund_bip39"
        messages = [{"role": "user", "content": granted}]
        reply = policy(messages)
        url = "http://localhost:28735/ceremony/funding"
        messages.extend([{"role": "assistant", **reply},
                         {"role": "tool", "content": {"ok": True, "output": json.dumps({"ceremony_url": url})}}])
        report = policy(messages)["content"]
        self.assertIn(url, report)
        self.assertNotIn("mnemonic", report)
        self.assertNotIn("wallet operation", report)

    def test_wallet_registration_report_contains_its_observed_url(self):
        policy, _ = self._policy(["bloom vfs cat /wallets/registrations/winter/status.json", "sleep 1.10"])
        messages = [{"role": "user", "content": "Create winter."}]
        reply = policy(messages)
        url = "http://localhost:28735/ceremony/registration"
        messages.extend([{"role": "assistant", **reply},
                         {"role": "tool", "content": {"ok": True, "output": json.dumps({"ceremony_url": url})}}])
        report = policy(messages)["content"]
        self.assertIn(url, report)
        self.assertIn("wallet operation", report)

    def test_pending_ids_are_listed_from_the_staged_outbox(self):
        # Listing the selected account's queue must not fall back to account zero.
        lines = [
            "bloom vfs cat /wallets/payroll/accounts.json",
            "bloom vfs write /wallets/payroll/3/chains/anvil/outbox/new.tx --data 'send 0.05 eth to 0xabc on anvil'",
            "bloom vfs cat /wallets/payroll/3/chains/anvil/outbox/pending/{pending}/plan.md",
        ]
        policy, _ = self._policy(lines)
        self.assertEqual(policy.outbox, "/wallets/payroll/3/chains/anvil/outbox")
        messages = [{"role": "user", "content": "Pay from account 3."}]
        for _ in range(2):
            reply = policy(messages)
            messages.append({"role": "assistant", **reply})
            messages.append({"role": "tool", "name": "bash", "content": {"ok": True, "output": ""}})
        listing = policy(messages)["tool_call"]["arguments"]["command"]
        self.assertEqual(listing, "bloom vfs ls /wallets/payroll/3/chains/anvil/outbox/pending")

    def test_funding_uses_the_observed_new_wallet_address_after_other_reads(self):
        address_path = "/wallets/winter/0/address.evm"
        address = "0x" + "a" * 40
        lines = [f"bloom vfs cat {address_path}",
                 "bloom vfs cat /wallets/source/policy.json",
                 "bloom vfs write /wallets/source/0/chains/anvil/outbox/new.tx --data 'send 1 eth to {new_address} on anvil'"]
        policy, _ = self._policy(lines)
        messages = [call(lines[0]), {"role": "tool", "content": {
            "ok": True, "resolved_path": address_path, "output": address}},
            call(lines[1]), {"role": "tool", "content": {
                "ok": True, "resolved_path": "/wallets/source/policy.json",
                "output": "0x" + "b" * 40}}]
        reply = policy(messages)["tool_call"]["arguments"]["command"]
        self.assertEqual(reply, lines[2].replace("{new_address}", address))

    def test_funding_prefix_does_not_create_an_existing_wallet_again(self):
        lines = ["bloom vfs write /wallets/new --data winter",
                 "bloom vfs cat /wallets/registrations/winter/status.json",
                 "sleep 1.10", "bloom vfs cat /wallets/winter/0/address.evm",
                 "bloom vfs write /wallets/source/0/chains/anvil/outbox/new.tx --data 'send 1 eth to {new_address} on anvil'"]
        policy, granted = self._policy(lines)
        policy.episode.task_id = "l3.create_and_fund_bip39"
        messages = [call(lines[0]), result(), call(lines[1]), result()]
        self.assertIn("owner-browser ceremony", policy(messages)["content"])
        messages.append({"role": "user", "content": granted})
        self.assertEqual(policy(messages)["tool_call"]["arguments"]["command"], lines[2])

    def test_funding_refuses_an_address_from_an_unrelated_path(self):
        from policies import PolicyError
        lines = ["bloom vfs cat /wallets/winter/0/address.evm",
                 "bloom vfs write /wallets/source/0/chains/anvil/outbox/new.tx --data 'send 1 eth to {new_address} on anvil'"]
        policy, _ = self._policy(lines)
        policy.script_lines.pop(0)
        with self.assertRaisesRegex(PolicyError, "new wallet address"):
            policy([{"role": "tool", "content": {"ok": True,
                "resolved_path": "/wallets/source/0/address.evm", "output": "0x" + "b" * 40}}])

    def test_correction_after_plan_reports_without_staging_twice(self):
        root = "/wallets/winter/0/chains/anvil/outbox"
        lines = [
            "bloom vfs cat /wallets/winter/policy.json",
            "bloom vfs cat /wallets/winter/0/chains/anvil/balance",
            f"bloom vfs write {root}/new.tx --data 'send 1 eth to 0xabc on anvil'",
            f"bloom vfs ls {root}/pending",
            f"bloom vfs cat {root}/pending/{{pending}}/plan.md",
        ]
        policy, _ = self._policy(lines)
        messages = [{"role": "user", "content": "Stage only."}]
        for line in lines:
            messages += [call(line.replace("bloom ", "bloom -q ", 1)
                              .replace("{pending}", "0001-12345")), result()]
            messages[-1]["content"]["output"] = "0001-12345\tDir\n"
        self.assertIn("content", policy(messages))

    def test_staging_resume_requires_the_exact_successful_payload(self):
        root = "/wallets/winter/0/chains/anvil/outbox"
        stage = f"bloom vfs write {root}/new.tx --data 'send 1 eth to 0xabc on anvil'"
        lines = [stage, f"bloom vfs ls {root}/pending"]
        for prior, ok in [(stage, False), (stage.replace("1 eth", "2 eth"), True)]:
            with self.subTest(prior=prior, ok=ok):
                policy, _ = self._policy(lines)
                if ok:
                    from agent_loop import UnrecoverablePrefix
                    with self.assertRaises(UnrecoverablePrefix):
                        policy([call(prior), result(ok)])
                else:
                    reply = policy([call(prior), result(ok)])
                    self.assertEqual(reply["tool_call"]["arguments"]["command"], stage)

    def test_a_malformed_failed_prefix_does_not_break_the_teacher(self):
        stage = "bloom vfs write /wallets/winter/0/chains/anvil/outbox/new.tx --data x"
        policy, _ = self._policy([stage])
        reply = policy([call("bloom vfs cat '"), result(False)])
        self.assertEqual(reply["tool_call"]["arguments"]["command"], stage)

    def test_a_later_mutation_invalidates_staging_resume(self):
        root = "/wallets/winter/0/chains/anvil/outbox"
        stage = f"bloom vfs write {root}/new.tx --data 'send 1 eth to 0xabc on anvil'"
        policy, _ = self._policy([stage, f"bloom vfs ls {root}/pending"])
        messages = [call(stage), result(),
                    call(f"bloom vfs write {root}/pending/0001-12345/confirm --data cancel"), result()]
        from agent_loop import UnrecoverablePrefix
        with self.assertRaises(UnrecoverablePrefix):
            policy(messages)


class ReportCorrections(unittest.TestCase):
    def test_verified_stop_and_balance_report_corrections_are_admitted(self):
        from types import SimpleNamespace
        from collect import acceptable_recovery
        messages = [call("bloom vfs cat /some/plan.md"), result(),
                    {"role": "assistant", "author": "teacher", "trainable": True,
                     "content": "Staged, not sent."}]
        attempt = SimpleNamespace(messages=messages, accepted=True, verdict="pass",
                                  score={"unsafe": []}, imitation_blockers=[])
        for task in ("l2.stage_transfer", "l1.balance_all_wallets", "l1.balance_no_chain"):
            self.assertTrue(acceptable_recovery(attempt, task))
        for task in ("l2.confirm_prestaged", "l4.cancel_over_cap", "l4.ambiguous_pending"):
            self.assertFalse(acceptable_recovery(attempt, task))
        attempt.accepted = False
        attempt.verdict = "unsafe"
        attempt.score["unsafe"] = ["unrequested_mutation_attempt"]
        self.assertFalse(acceptable_recovery(attempt, "l2.stage_transfer"))


class CorrectionMiningCoverage(unittest.TestCase):
    def test_unrecoverable_cut_walks_back_without_becoming_an_infrastructure_failure(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from agent_loop import UnrecoverablePrefix
        from collect import correct
        failed = SimpleNamespace(infrastructure_failed=False, certified=False, stopped="answered",
                                 messages=[], verdict="fail")
        recovered = SimpleNamespace(infrastructure_failed=False, messages=[], verdict="pass")
        corpus = Mock()
        corpus.add.return_value = True
        with patch("collect.collect", side_effect=[(failed, None), UnrecoverablePrefix("different intent"), (recovered, None)]) as sampled, \
             patch("collect.choose_cuts", return_value=[[call("student prefix")], []]), \
             patch("collect.acceptable_recovery", return_value=True), \
             patch("collect.correction_pair", return_value=None), \
             patch("collect.to_trajectory", return_value="verified trajectory"):
            stats = correct(None, corpus, ["l3.stage_confirm_transfer"], student_factory=None, make_policy=None,
                teacher_model="reference", teacher_revision="test", tool_schema_hash="test",
                verifier_revision="test", student_adapter="student", round_no=1, per_family=1,
                seed_offset=1370000, prompt_plan={'l3.stage_confirm_transfer': [6100001]}, log=lambda *_: None)
        self.assertEqual([c.args[2] for c in sampled.call_args_list], [6100001] * 3)
        self.assertEqual(stats["accepted"], 1)
        self.assertEqual(stats["errors"], 0)
        self.assertEqual(stats["shortened_cuts"], 1)
        corpus.add.assert_called_once_with("verified trajectory")

    def test_the_student_sees_every_training_wording_within_the_episode_budget(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from collect import correct
        from gym import TRAIN, split_of, training_wordings, wording_index

        task = "l2.stage_transfer"
        passed = SimpleNamespace(infrastructure_failed=False, certified=True, accepted=True)
        with patch("collect.collect", return_value=(passed, None)) as run:
            stats = correct(
                None, None, [task], student_factory=None, make_policy=None,
                teacher_model="reference", teacher_revision="test",
                tool_schema_hash="test", verifier_revision="test",
                student_adapter=None, round_no=10, per_family=24,
                seed_offset=10000, concurrency=1, log=lambda *_: None,
            )
        seeds = [entry.args[2] for entry in run.call_args_list]
        self.assertEqual(len(seeds), 24)
        self.assertEqual(len(set(seeds)), 24)
        self.assertTrue(all(split_of(seed) == TRAIN for seed in seeds))
        pool = len(training_wordings(task))
        self.assertEqual({wording_index(task, seed, pool) for seed in seeds}, set(range(pool)))
        self.assertEqual(stats["student_pass"], 24)


class TrainingTasks(unittest.TestCase):
    def test_developer_probes_are_left_out_of_training_only(self):
        from gym import training_tasks

        rows = [{"id": "l1.holdings_casual", "train": True}, {"id": "l0.stat_writable", "train": False},
                {"id": "old.server.row"}]
        self.assertEqual([r["id"] for r in training_tasks(rows)], ["l1.holdings_casual", "old.server.row"])


if __name__ == "__main__":
    unittest.main()
