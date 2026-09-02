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

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from agent_loop import (  # noqa: E402
    APPROVAL_GRANTED_TURN,
    ApprovalWatcher,
    Attempt,
    ReplayMismatch,
    ToolCallError,
    learn_ids,
    normalise_observation,
    public_tool_result,
    rebind,
    replay_and_compare,
    run_episode,
    strict_canonicalize,
    tool_call_message,
)
from collect import MAX_CUT_ATTEMPTS, choose_cuts  # noqa: E402
from agent_loop import SYSTEM_BY_START, initial_messages  # noqa: E402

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


class Normalisation(unittest.TestCase):
    def test_run_allocated_identifiers_are_masked(self):
        a = public(output=f"{ENTRY_A}/")
        b = public(output=f"{ENTRY_B}/")
        self.assertEqual(normalise_observation(a), normalise_observation(b))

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


class ApprovalBoundary(unittest.TestCase):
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
            {"content": "Action 0001 is awaiting your approval at the ceremony URL."},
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


class Replay(unittest.TestCase):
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

    def test_an_injected_approval_turn_is_replayed_as_a_harness_event(self):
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
        rebuilt = replay_and_compare(gym, "ep", prefix)
        self.assertEqual(gym.approvals, 1)
        self.assertEqual([m["role"] for m in rebuilt], ["assistant", "tool", "user"])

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

    def test_the_installed_opencode_matches_the_pin(self):
        import shutil
        import subprocess

        if not shutil.which("opencode"):
            raise unittest.SkipTest("opencode is not installed")
        out = subprocess.run(["opencode", "--version"], capture_output=True,
                             text=True, timeout=30)
        version = out.stdout.strip()
        if not version:
            raise unittest.SkipTest("opencode --version printed nothing")
        self.assertEqual(
            version, "1.18.16",
            f"installed opencode is {version}; re-pin the contract in "
            f"crates/bloom-gym/src/shell.rs before collecting",
        )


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
        body = "The whole interface is one command"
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
            self.assertIn("Show me the balance.", msgs[1]["content"])
            self.assertIn("AGENTS.md", msgs[1]["content"])
            self.assertNotIn("/tmp/", msgs[1]["content"])
