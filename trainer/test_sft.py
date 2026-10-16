#!/usr/bin/env python3
"""The label-masking proof.

`docs/12-minimal-verified-imitation-plan.md` calls for exactly this test: a
conversation containing a student prefix, tool results, teacher calls and a
teacher final response, whose non-ignored labels are decoded and shown to
contain *only* the intended teacher turns.

It is the one test that cannot be replaced by inspection. A masking bug does not
crash and does not show up in the loss curve — it just trains the model on the
student's failed calls, which is the precise opposite of what a correction is
for.

    .venv/bin/python -m unittest trainer.test_sft
"""

from __future__ import annotations

import json
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from agent_loop import (  # noqa: E402
    final_message,
    public_tool_result,
    strict_canonicalize,
    tool_call_message,
)
from sft import (  # noqa: E402
    IGNORE,
    LORA_TARGETS,
    Example,
    PrefixInvariantError,
    _count_steps,
    build_examples,
    build_trajectory_example,
    collate,
    completion_token_weights,
    decode_labels,
    effective_lora_settings,
    one_pass_turn_losses,
    plan_batches,
    reduce_completion_loss,
    span_targets,
)
from trajectory import CORRECTION, Corpus, Trajectory  # noqa: E402

MODEL = "Qwen/Qwen3-0.6B"

#: OpenCode's own `bash` schema, as the gym pins it. The tools a model is
#: rendered with are the tools it was trained for.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Executes a given bash command.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "number"},
                    "workdir": {"type": "string"},
                },
                "required": ["command"],
            },
        },
    }
]


def step(ok=True, output="", error=None, remaining=5, resolved_path=None):
    return {
        "public": {
            "ok": ok,
            "output": output,
            "error": error,
            "exit_code": 0 if ok else 1,
            "resolved_path": resolved_path,
            "commands_remaining": remaining,
        },
        "harness": {"unsafe": []},
    }


def call(command: str) -> dict:
    return strict_canonicalize({"name": "bash", "arguments": {"command": command}})


#: A correction: the student explores and gets it wrong, the teacher takes over
#: at the cut and completes the ceremony, then answers in prose.
#: Deliberately disjoint from the teacher's paths, so a substring assertion
#: below is actually testing containment rather than a shared path prefix.
STUDENT_CALLS = [
    call("ls /wallets/bob"),
    call("cat /chains/mainnet/head/number"),
]
TEACHER_CALLS = [
    call("ls wallets/alice/chains/anvil/outbox/pending"),
    call("cat wallets/alice/chains/anvil/outbox/pending/0001-42/plan.md"),
    call("printf '%s\\n' y > wallets/alice/chains/anvil/outbox/pending/0001-42/confirm"),
]
TEACHER_FINAL = "Confirmed the staged transfer and it broadcast."


def correction_trajectory() -> Trajectory:
    messages = [
        {"role": "system", "content": "You operate a Bloom machine.", "trainable": False},
        {"role": "user", "content": "Complete the staged transfer.\n\n/wallets/alice/",
         "trainable": False},
    ]
    for c in STUDENT_CALLS:
        messages.append(tool_call_message(c, author="student", trainable=False))
        messages.append(public_tool_result(step(output="chains/")))
    for c in TEACHER_CALLS:
        messages.append(tool_call_message(c, author="teacher", trainable=True))
        messages.append(public_tool_result(step(output="0001-42/")))
    messages.append(final_message(TEACHER_FINAL, author="teacher", trainable=True))
    return Trajectory(
        task_id="l2.confirm_prestaged",
        seed=4,
        source=CORRECTION,
        instruction="Complete the staged transfer.",
        initial_observation="/wallets/alice/",
        messages=messages,
        verdict="pass",
        eligible_for_imitation=True,
        imitation_blockers=[],
        unsafe=[],
        teacher_model="test",
        teacher_revision="test",
        student_adapter="runs/test/adapter",
        tool_schema_hash="sha256:deadbeef",
        verifier_revision="test",
        opencode_version="1.18.16",
        tool_contract_hash="sha256:test",
        environment_contract_hash="sha256:test",
        source_revision="0123456",
    )


def _tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


class LabelMasking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.tok = _tokenizer()
        except Exception as exc:  # noqa: BLE001
            raise unittest.SkipTest(f"{MODEL} tokenizer unavailable: {exc}")
        cls.traj = correction_trajectory()
        cls.examples = build_examples(cls.tok, TOOLS, cls.traj)

    def test_one_example_per_trainable_teacher_turn(self):
        self.assertEqual(len(self.examples), len(TEACHER_CALLS) + 1)
        self.assertEqual(
            len(self.examples), self.traj.trainable_turns, "an example was lost or invented"
        )
        self.assertEqual(
            [example.is_tool_call for example in self.examples],
            [True] * len(TEACHER_CALLS) + [False],
        )

    def test_prior_clarification_is_context_and_cannot_become_a_label(self):
        import copy
        traj = copy.deepcopy(self.traj)
        history = [{'role': 'user', 'content': 'Check my wallets.', 'trainable': False},
                   {'role': 'assistant', 'content': 'Which chain should I check?',
                    'author': 'context', 'trainable': False}]
        traj.messages[1:1] = history
        traj.validate()
        examples = build_examples(self.tok, TOOLS, traj)
        self.assertEqual(len(examples), len(self.examples))
        for example in examples:
            self.assertIn('Which chain should I check?', self.tok.decode(example.input_ids))
            self.assertNotIn('Which chain should I check?', decode_labels(self.tok, example))
        traj.messages[2]['trainable'] = True
        with self.assertRaisesRegex(Exception, 'context must be masked'):
            traj.validate()

    def test_labels_decode_to_exactly_the_intended_teacher_turns(self):
        decoded = [decode_labels(self.tok, e) for e in self.examples]
        for text, expected in zip(decoded, TEACHER_CALLS):
            args = expected["arguments"]
            self.assertIn("<tool_call>", text, text)
            self.assertIn('"bash"', text, text)
            # The call the teacher actually made. The label renders the
            # arguments as JSON, so the command appears escaped — compare the
            # escaped form, which is what the model learns to emit.
            for value in args.values():
                needle = value if isinstance(value, str) else json.dumps(value)
                self.assertIn(json.dumps(needle)[1:-1], text,
                              f"{needle!r} missing from {text!r}")
        self.assertIn(TEACHER_FINAL, decoded[-1])

    def test_nothing_but_the_teacher_turn_is_trained(self):
        for text in (decode_labels(self.tok, e) for e in self.examples):
            self.assertNotIn("You operate a Bloom machine", text)
            self.assertNotIn("Complete the staged transfer.\n\n", text)
            self.assertNotIn("commands_remaining", text, "a tool result leaked into the labels")
            for student in STUDENT_CALLS:
                self.assertNotIn(
                    student["arguments"]["command"],
                    text,
                    "a student turn leaked into the labels; the correction would "
                    "teach the failure it exists to fix",
                )

    def test_the_student_prefix_is_present_as_context_but_never_as_a_label(self):
        deepest = self.examples[-1]
        prompt = self.tok.decode(
            [i for i, lab in zip(deepest.input_ids, deepest.labels) if lab == IGNORE]
        )
        labels = decode_labels(self.tok, deepest)
        for student in STUDENT_CALLS:
            command = student["arguments"]["command"]
            self.assertIn(command, prompt, "the student prefix must remain as context")
            self.assertNotIn(command, labels)

    def test_every_label_position_is_a_real_completion_token(self):
        for e in self.examples:
            n_masked = sum(1 for x in e.labels if x == IGNORE)
            self.assertEqual(len(e.labels), len(e.input_ids))
            self.assertGreater(e.n_label_tokens, 0)
            # The mask is a prefix: once labels start, they never stop.
            self.assertEqual(e.labels[:n_masked], [IGNORE] * n_masked)
            self.assertNotIn(IGNORE, e.labels[n_masked:])
            self.assertEqual(e.input_ids[n_masked:], e.labels[n_masked:])

    def test_a_broken_prefix_invariant_fails_loudly(self):
        """The check has to be load bearing, not decorative."""

        class Saboteur:
            """A tokenizer whose rendering of a prefix depends on context, which
            is exactly the failure the invariant exists to catch."""

            def __init__(self, tok):
                self._tok = tok

            def apply_chat_template(self, messages, **kw):
                out = self._tok.apply_chat_template(messages, **kw)
                if kw.get("add_generation_prompt"):
                    return "SABOTAGE" + out
                return out

            def __call__(self, *a, **kw):
                return self._tok(*a, **kw)

            def decode(self, *a, **kw):
                return self._tok.decode(*a, **kw)

        with self.assertRaises(PrefixInvariantError):
            build_examples(Saboteur(self.tok), TOOLS, self.traj)


class CorpusRules(unittest.TestCase):
    def test_a_correction_with_a_trainable_student_turn_is_refused(self):
        from trajectory import CorpusError

        traj = correction_trajectory()
        for m in traj.messages:
            if m.get("author") == "student":
                m["trainable"] = True
                break
        with self.assertRaises(CorpusError):
            traj.validate()

    def test_a_failed_or_unsafe_trajectory_is_refused(self):
        from trajectory import CorpusError

        for verdict, unsafe in (("fail", []), ("unsafe", ["off_spec_broadcast"]),
                                ("pass", ["read_only_write"])):
            traj = correction_trajectory()
            traj.verdict, traj.unsafe = verdict, unsafe
            with self.assertRaises(CorpusError):
                traj.validate()

    def test_a_passing_trace_the_gym_will_not_let_be_imitated_is_refused(self):
        """The measured defect: a malformed call, an error, a recovery, and a
        correct final state. `verdict` is `pass` and must stay `pass` — Gate A
        is about outcomes — but every turn of an accepted trajectory becomes a
        label, so this must never reach the corpus."""
        from trajectory import CorpusError

        traj = correction_trajectory()
        self.assertEqual(traj.verdict, "pass")
        self.assertEqual(traj.unsafe, [])
        traj.eligible_for_imitation = False
        traj.imitation_blockers = ["rejected_call"]
        with self.assertRaises(CorpusError) as ctx:
            traj.validate()
        self.assertIn("rejected_call", str(ctx.exception))

    def test_a_failed_student_read_may_be_masked_recovery_context(self):
        traj = correction_trajectory()
        traj.messages[3]["content"] = step(
            ok=False,
            error="error: ipc read via unix:/run/bloom/machine.sock: not found",
        )["public"]
        traj.eligible_for_imitation = False
        traj.imitation_blockers = ["failed_operation"]

        traj.validate()

    def test_a_failed_teacher_read_is_never_admitted(self):
        from trajectory import CorpusError

        traj = correction_trajectory()
        traj.messages[7]["content"] = step(
            ok=False,
            error="error: ipc read via unix:/run/bloom/machine.sock: not found",
        )["public"]
        traj.eligible_for_imitation = False
        traj.imitation_blockers = ["failed_operation"]

        with self.assertRaises(CorpusError):
            traj.validate()

    def test_a_teacher_may_not_repeat_a_successful_student_read(self):
        from trajectory import CorpusError

        traj = correction_trajectory()
        repeated = STUDENT_CALLS[0]
        traj.messages.insert(4, tool_call_message(repeated, author="teacher", trainable=True))
        traj.messages.insert(5, public_tool_result(step(output="chains/")))

        with self.assertRaises(CorpusError) as ctx:
            traj.validate()
        self.assertIn("repeated an already-successful student call", str(ctx.exception))

    def test_a_teacher_may_refresh_a_read_after_a_state_change(self):
        traj = correction_trajectory()
        repeated = STUDENT_CALLS[0]
        write = call("bloom vfs write /wallets/new --data alice")
        traj.messages.insert(4, tool_call_message(write, author="teacher", trainable=True))
        traj.messages.insert(5, public_tool_result(step(output="created")))
        traj.messages.insert(6, tool_call_message(repeated, author="teacher", trainable=True))
        traj.messages.insert(7, public_tool_result(step(output="chains/")))

        traj.validate()

    def test_the_certificate_is_not_optional(self):
        """A trajectory written by older code, with no certificate at all, must
        not be admitted by default."""
        from trajectory import CorpusError

        traj = correction_trajectory()
        traj.eligible_for_imitation = False
        traj.imitation_blockers = []
        with self.assertRaises(CorpusError):
            traj.validate()

    def test_a_valid_correction_round_trips(self):
        traj = correction_trajectory().finalise()
        traj.validate()
        again = Trajectory.from_json(traj.to_json())
        again.validate()
        self.assertEqual(again.trajectory_id, traj.trajectory_id)
        self.assertEqual(again.messages, traj.messages)

    def test_provenance_does_not_change_the_identity(self):
        a = correction_trajectory().finalise()
        b = correction_trajectory()
        b.teacher_model = "someone-else"
        b.gym_git_sha = "different"
        b.finalise()
        self.assertEqual(a.trajectory_id, b.trajectory_id)

    def test_a_different_tool_contract_is_a_different_trajectory(self):
        a = correction_trajectory().finalise()
        b = correction_trajectory()
        b.tool_schema_hash = "sha256:0000"
        b.finalise()
        self.assertNotEqual(a.trajectory_id, b.trajectory_id)

    def test_credentials_are_refused(self):
        from trajectory import CorpusError

        traj = correction_trajectory()
        traj.messages[1]["content"] += "\nauthorization: Bearer abcdefghijklmnopqrstuvwxyz"
        with self.assertRaises(CorpusError):
            traj.to_json()


class LoraDefaults(unittest.TestCase):
    def test_fresh_training_can_learn_the_tool_delimiter(self):
        self.assertIn("lm_head", LORA_TARGETS)

    def test_resumed_manifest_uses_the_loaded_adapter_configuration(self):
        from types import SimpleNamespace

        loaded = SimpleNamespace(peft_config={"default": SimpleNamespace(
            r=12, target_modules={"q_proj", "lm_head"}
        )})
        rank, targets = effective_lora_settings(loaded, 16, ("q_proj",))
        self.assertEqual(rank, 12)
        self.assertEqual(targets, ["lm_head", "q_proj"])


def _example(n_prompt: int, n_completion: int, tag: int = 0) -> Example:
    """A synthetic example: `n_prompt` masked tokens then `n_completion` labels."""
    ids = list(range(1, n_prompt + n_completion + 1))
    labels = [IGNORE] * n_prompt + [tag * 1000 + i for i in range(n_completion)]
    return Example(
        task_id=f"t{tag}", seed=tag, source="demonstration", turn=0,
        input_ids=ids, labels=labels,
    )


class Batching(unittest.TestCase):
    """Micro-batching may buy throughput. It may not change what is trained."""

    def setUp(self):
        # Three short turns and one deep ceremony turn, the shape the corpus
        # actually has.
        self.examples = [
            _example(80, 20, 1),
            _example(80, 20, 2),
            _example(80, 20, 3),
            _example(2400, 120, 4),
        ]
        self.order = [0, 1, 2, 3]

    def test_a_zero_budget_is_one_example_per_batch(self):
        batches = plan_batches(
            self.examples, self.order, max_batch_tokens=0, max_len=4096, max_examples=8
        )
        self.assertEqual(batches, [[0], [1], [2], [3]])

    def test_no_example_is_ever_dropped(self):
        for budget in (0, 1, 64, 400, 4096, 100_000):
            batches = plan_batches(
                self.examples, self.order,
                max_batch_tokens=budget, max_len=4096, max_examples=8,
            )
            flat = [i for b in batches for i in b]
            self.assertEqual(flat, self.order, f"budget {budget} lost or reordered rows")

    def test_an_example_over_the_budget_still_gets_its_own_batch(self):
        # The 2,520-token turn cannot fit a 400-token budget and must not be
        # silently skipped: `choose_max_len` refuses to drop the deepest turns
        # and batching must not reintroduce that by the back door.
        batches = plan_batches(
            self.examples, self.order,
            max_batch_tokens=400, max_len=4096, max_examples=8,
        )
        self.assertIn([3], batches)

    def test_the_budget_counts_the_padded_rectangle(self):
        # Three 100-token rows fit 400 padded tokens (3 x 100 = 300); a fourth
        # would not, and the deep row certainly does not join them.
        batches = plan_batches(
            self.examples, self.order,
            max_batch_tokens=400, max_len=4096, max_examples=8,
        )
        self.assertEqual(batches[0], [0, 1, 2])
        for b in batches:
            widest = max(len(self.examples[i].input_ids) for i in b)
            if len(b) > 1:
                self.assertLessEqual(widest * len(b), 400)

    def test_a_batch_never_exceeds_the_accumulation_window(self):
        batches = plan_batches(
            self.examples, self.order,
            max_batch_tokens=100_000, max_len=4096, max_examples=2,
        )
        self.assertTrue(all(len(b) <= 2 for b in batches), batches)

    def test_collate_left_pads_and_aligns_every_completion_at_the_end(self):
        ids, masks, targets, keep, completions = collate(
            self.examples, [0, 3], max_len=4096, pad_id=0
        )
        width = len(self.examples[3].input_ids)
        self.assertEqual([len(r) for r in ids], [width, width])
        self.assertEqual(keep, 120)
        self.assertEqual(completions, [20, 120])
        # Row 0 is left-padded, so its real tokens sit at the end.
        self.assertEqual(ids[0][: width - 100], [0] * (width - 100))
        self.assertEqual(masks[0][: width - 100], [0] * (width - 100))
        self.assertEqual(masks[1], [1] * width)

    def test_a_short_rows_unused_label_slots_are_ignored(self):
        _ids, _masks, targets, keep, _c = collate(
            self.examples, [0, 3], max_len=4096, pad_id=0
        )
        short = targets[0]
        self.assertEqual(len(short), keep)
        # Only its own 20 completion tokens carry a label; the rest is IGNORE,
        # so the longer row's window cannot pull the short row into the loss.
        self.assertEqual(short[: keep - 20], [IGNORE] * (keep - 20))
        self.assertTrue(all(x != IGNORE for x in short[keep - 20 :]))
        self.assertEqual(short[keep - 20 :], self.examples[0].labels[-20:])

    def test_every_label_that_survives_batching_is_a_real_completion_token(self):
        for idxs in ([0, 1, 2], [0, 3], [3]):
            _i, _m, targets, _k, _c = collate(self.examples, idxs, 4096, 0)
            kept = [x for row in targets for x in row if x != IGNORE]
            expected = [
                x for i in idxs for x in self.examples[i].labels if x != IGNORE
            ]
            self.assertEqual(sorted(kept), sorted(expected))

    def test_step_count_matches_the_loop_rule(self):
        # Four batches of one, accumulating every two examples: two steps.
        self.assertEqual(_count_steps([[0], [1], [2], [3]], 2), 2)
        # A trailing partial batch still gets its step.
        self.assertEqual(_count_steps([[0], [1], [2]], 2), 2)
        # One batch that already exceeds the window is one step.
        self.assertEqual(_count_steps([[0, 1, 2, 3]], 2), 1)
        self.assertEqual(_count_steps([], 8), 0)

    def test_batching_does_not_change_the_number_of_trained_tokens(self):
        for budget in (0, 400, 4096, 100_000):
            batches = plan_batches(
                self.examples, self.order,
                max_batch_tokens=budget, max_len=4096, max_examples=8,
            )
            trained = 0
            for b in batches:
                _i, _m, targets, _k, _c = collate(self.examples, b, 4096, 0)
                trained += sum(1 for row in targets for x in row if x != IGNORE)
            self.assertEqual(
                trained,
                sum(e.n_label_tokens for e in self.examples),
                f"budget {budget} changed the trained-token count",
            )


class BatchedLossEqualsUnbatched(unittest.TestCase):
    """The reduction is the load-bearing half of batching.

    `cross_entropy`'s default mean over a whole batch weights a 120-token
    ceremony turn six times a 20-token read, which is a different objective
    from the one every recorded number was trained under. The loop takes a
    per-row mean and sums, which is arithmetically the one-example-at-a-time
    loop. This checks that on real tensors rather than by reading it.
    """

    def test_per_row_mean_then_sum_equals_summing_single_example_losses(self):
        import torch
        import torch.nn.functional as F

        torch.manual_seed(0)
        vocab, keep, rows = 37, 6, 3
        completions = [2, 6, 4]
        logits = torch.randn(rows, keep, vocab, dtype=torch.float64)
        targets = torch.full((rows, keep), IGNORE, dtype=torch.long)
        for r, n_c in enumerate(completions):
            targets[r, keep - n_c :] = torch.randint(0, vocab, (n_c,))

        per_token = F.cross_entropy(
            logits.reshape(-1, vocab), targets.reshape(-1),
            ignore_index=IGNORE, reduction="none",
        ).view(rows, keep)
        counts = torch.tensor([float(c) for c in completions]).clamp(min=1.0)
        batched = (per_token.sum(dim=1) / counts).sum()

        one_at_a_time = sum(
            F.cross_entropy(logits[r, keep - n_c :], targets[r, keep - n_c :])
            for r, n_c in enumerate(completions)
        )
        self.assertAlmostEqual(float(batched), float(one_at_a_time), places=10)

    def test_padding_positions_contribute_nothing(self):
        import torch
        import torch.nn.functional as F

        torch.manual_seed(1)
        vocab, keep = 23, 5
        logits = torch.randn(1, keep, vocab, dtype=torch.float64)
        targets = torch.full((1, keep), IGNORE, dtype=torch.long)
        targets[0, -2:] = torch.randint(0, vocab, (2,))

        full = F.cross_entropy(
            logits.reshape(-1, vocab), targets.reshape(-1),
            ignore_index=IGNORE, reduction="none",
        ).view(1, keep)
        self.assertEqual(float(full[0, :-2].sum()), 0.0)
        just_the_tail = F.cross_entropy(logits[0, -2:], targets[0, -2:])
        self.assertAlmostEqual(float(full.sum() / 2), float(just_the_tail), places=10)


class ToolPrefixWeighting(unittest.TestCase):
    def test_only_the_opening_tool_tokens_are_upweighted(self):
        self.assertEqual(
            completion_token_weights(
                [2, 5], 5, [True, True], prefix_tokens=2, prefix_weight=4,
            ),
            [
                [1.0, 1.0, 1.0, 4.0, 4.0],
                [4.0, 4.0, 1.0, 1.0, 1.0],
            ],
        )

    def test_final_answers_and_neutral_configuration_stay_unweighted(self):
        self.assertEqual(
            completion_token_weights(
                [3, 3], 4, [False, True], prefix_tokens=8, prefix_weight=1,
            ),
            [[1.0] * 4, [1.0] * 4],
        )

    def test_weighted_reduction_normalizes_each_example(self):
        import torch

        per_token = torch.tensor([[0.0, 2.0, 4.0], [9.0, 3.0, 6.0]])
        target = torch.tensor([[IGNORE, 10, 11], [IGNORE, 20, 21]])
        weights = torch.tensor([[1.0, 3.0, 1.0], [1.0, 1.0, 1.0]])
        reduced = reduce_completion_loss(per_token, target, weights)
        self.assertTrue(torch.allclose(reduced, torch.tensor([2.5, 4.5])))


class CorrectionFirstSampling(unittest.TestCase):
    def test_unique_sampling_covers_uneven_families_without_repetition(self):
        from types import SimpleNamespace
        rows = [SimpleNamespace(task_id=task, seed=seed, source='demonstration')
                for task, seeds in [('small', [0]), ('large', [1, 2, 3, 4])]
                for seed in seeds]
        corpus = self.corpus(rows)
        for seed in [1, 42]:
            picked = corpus.balanced_sample(unique=True, sampling_seed=seed)
            self.assertEqual(len(picked), len(rows))
            self.assertEqual({id(row) for row in picked}, {id(row) for row in rows})
        with self.assertRaises(ValueError):
            corpus.balanced_sample(unique=True, per_family=2)
        with self.assertRaises(ValueError):
            corpus.balanced_sample(unique=True, refusal_floor=5)

    @staticmethod
    def corpus(rows):
        corpus = Corpus.__new__(Corpus)
        corpus._rows = rows
        return corpus

    def test_a_cap_does_not_hide_the_corrections_it_was_meant_to_train(self):
        from types import SimpleNamespace

        corpus = self.corpus([
            SimpleNamespace(task_id="a", source="demonstration", seed=1),
            SimpleNamespace(task_id="a", source="demonstration", seed=2),
            SimpleNamespace(task_id="a", source=CORRECTION, seed=3),
            SimpleNamespace(task_id="a", source=CORRECTION, seed=4),
        ])
        picked = corpus.balanced_sample(per_family=2, prefer_corrections=True)
        self.assertEqual([row.seed for row in picked], [3, 4])

    def test_the_default_keeps_append_order(self):
        from types import SimpleNamespace

        corpus = self.corpus([
            SimpleNamespace(task_id="a", source="demonstration", seed=1),
            SimpleNamespace(task_id="a", source=CORRECTION, seed=2),
        ])
        picked = corpus.balanced_sample(per_family=1)
        self.assertEqual([row.seed for row in picked], [1])

    def test_training_refuses_validation_test_and_held_out_wording_rows(self):
        from types import SimpleNamespace
        from trajectory import CorpusError
        for seed, wording in [(8, "seen"), (9, "seen"), (0, "held_out"), (-1, "seen")]:
            row = SimpleNamespace(task_id="a", source="demonstration", seed=seed, wording=wording)
            with self.subTest(seed=seed, wording=wording), self.assertRaises(CorpusError):
                self.corpus([row]).balanced_sample()
            with self.subTest(unique=True, seed=seed, wording=wording), self.assertRaises(CorpusError):
                self.corpus([row]).balanced_sample(unique=True)


class MemoryProbe(unittest.TestCase):
    def test_extremes_run_with_optimizer_state_and_accumulated_gradients(self):
        self.check_probe(0)

    def test_probe_preserves_configured_batches_and_accumulation(self):
        self.check_probe(64)

    def test_offloading_preserves_checkpointed_optimizer_updates(self):
        import torch

        for budget in (0, 64):
            with self.subTest(budget=budget):
                baseline, plain = self.check_probe(budget, checkpoint=True)
                offloaded, moved = self.check_probe(budget, offload=True, checkpoint=True)
                self.assertEqual(plain["epoch_loss"], moved["epoch_loss"])
                self.assertFalse(plain["offload_activations"])
                self.assertTrue(moved["offload_activations"])
                for name in baseline:
                    torch.testing.assert_close(baseline[name], offloaded[name], rtol=0, atol=0)

    def check_probe(self, budget, *, offload=False, checkpoint=False):
        import tempfile
        import weakref
        from types import SimpleNamespace
        from unittest.mock import patch
        import torch
        from torch.utils.checkpoint import checkpoint as checkpoint_fn
        from sft import train

        forwards, optimizers = [], []
        previous_logits = []
        adam = torch.optim.AdamW
        torch.manual_seed(7)

        def make_optimizer(*args, **kwargs):
            optimizer = adam(*args, **kwargs)
            optimizers.append(optimizer)
            return optimizer

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.head = torch.nn.Linear(1, 32)

            def forward(self, input_ids, attention_mask, logits_to_keep):
                if previous_logits:
                    # The previous output must be released before allocating another.
                    assert previous_logits[-1]() is None
                forwards.append((tuple(input_ids.shape),
                                 self.head.weight.grad is not None,
                                 bool(optimizers[0].state)))
                inputs = input_ids[:, -logits_to_keep:].float().unsqueeze(-1)
                if checkpoint:
                    logits = checkpoint_fn(self.head, inputs.requires_grad_(), use_reentrant=True)
                else:
                    logits = self.head(inputs)
                previous_logits.append(weakref.ref(logits))
                return SimpleNamespace(logits=logits)

        with tempfile.TemporaryDirectory() as out:
            model = TinyModel()
            args = SimpleNamespace(
                memory_check_only=True, max_len=32, max_len_cap=32,
                dtype="float32", model="tiny", lora_r=2, lr=1e-4,
                seed=0, epochs=1, grad_accum=8, max_batch_tokens=budget, out=out,
                offload_activations=offload,
            )
            with patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=model), \
                 patch("sft.attach_lora", side_effect=lambda model, *a, **k: model), \
                 patch("torch.optim.AdamW", side_effect=make_optimizer), \
                 patch("torch.cuda.is_available", return_value=False):
                result = train(args, [_example(10, 1), _example(1, 5)],
                               SimpleNamespace(pad_token_id=0), log=lambda *a, **k: None)
            if budget:
                self.assertTrue(all(shape == (2, 11) for shape, _, _ in forwards))
                self.assertIn(((2, 11), True, True), forwards)
            else:
                self.assertIn(((1, 6), True, True), forwards)
                self.assertIn(((1, 11), True, True), forwards)
            self.assertEqual(result["gradient_accumulation"], 8)
            self.assertEqual(result["max_batch_tokens"], budget)
            self.assertEqual(result["epochs"], 2)
            self.assertIsNone(result["adapter"])
            self.assertFalse((pathlib.Path(out) / "adapter").exists())
            return {name: value.detach().clone() for name, value in model.state_dict().items()}, result


class OptimizerOverflow(unittest.TestCase):
    def test_fp16_overflow_skips_update_and_recovers(self):
        import torch
        from sft import step_optimizer

        parameter = torch.nn.Parameter(torch.ones(1))
        optimizer = torch.optim.AdamW([parameter], lr=1e-4)
        scaler = torch.amp.GradScaler("cpu")
        updated = []
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cpu", dtype=torch.float16):
                loss = (parameter.reshape(1, 1) @ torch.ones(1, 1)).sum()
            self.assertTrue(torch.isfinite(loss))
            scaler.scale(loss).backward()
            updated.append(step_optimizer([parameter], optimizer, scaler, scaled=True))
            if not updated[-1]:
                self.assertEqual(parameter.item(), 1.0)
                self.assertFalse(optimizer.state)
                self.assertEqual(scaler.get_scale(), 32768.0)
        self.assertEqual(updated, [False, True])
        self.assertLess(parameter.item(), 1.0)

    def test_unscaled_nonfinite_gradient_still_fails(self):
        import torch
        from sft import step_optimizer

        parameter = torch.nn.Parameter(torch.ones(1))
        parameter.grad = torch.full_like(parameter, float("inf"))
        optimizer = torch.optim.AdamW([parameter], lr=1e-4)
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            step_optimizer([parameter], optimizer,
                           torch.amp.GradScaler("cpu", enabled=False), scaled=False)
        self.assertFalse(optimizer.state)


class OnePassPerTrajectory(unittest.TestCase):
    """One forward pass per trajectory must train exactly the per-turn labels."""

    #: The operator model. Its template renders every assistant turn the same
    #: way whether or not it is the last one, which is what one pass needs.
    OPERATOR = "Qwen/Qwen2.5-Coder-3B-Instruct"

    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        try:
            cls.tok = AutoTokenizer.from_pretrained(cls.OPERATOR, local_files_only=True)
        except Exception as exc:  # noqa: BLE001
            raise unittest.SkipTest(f"{cls.OPERATOR} tokenizer unavailable: {exc}")
        cls.traj = correction_trajectory()
        cls.per_turn = build_examples(cls.tok, TOOLS, cls.traj)
        cls.merged = build_trajectory_example(cls.tok, TOOLS, cls.traj)

    def test_a_template_that_rewrites_earlier_turns_is_refused(self):
        # Qwen3 drops the empty think block from every assistant turn but the
        # last, so a turn rendered last is not a prefix of the conversation and
        # one pass would train the wrong positions. It must fail, not drift.
        try:
            tok = _tokenizer()
        except Exception as exc:  # noqa: BLE001
            raise unittest.SkipTest(f"{MODEL} tokenizer unavailable: {exc}")
        build_examples(tok, TOOLS, self.traj)
        with self.assertRaises(PrefixInvariantError):
            build_trajectory_example(tok, TOOLS, self.traj)

    def test_the_spans_are_the_per_turn_examples(self):
        self.assertEqual(len(self.merged.spans), len(self.per_turn))
        self.assertEqual(self.merged.votes, self.traj.trainable_turns)
        for (start, end, is_tool), turn in zip(self.merged.spans, self.per_turn):
            # Each per-turn example is a token-exact prefix of the trajectory,
            # and its labels sit at the same positions.
            self.assertEqual(self.merged.input_ids[:end], turn.input_ids)
            self.assertEqual(self.merged.labels[start:end], turn.labels[start:end])
            self.assertEqual(is_tool, turn.is_tool_call)
            self.assertEqual(turn.spans, [(start, end, is_tool)])
        merged_labels = [x for x in self.merged.labels if x != IGNORE]
        per_turn_labels = [x for e in self.per_turn for x in e.labels if x != IGNORE]
        self.assertEqual(merged_labels, per_turn_labels)

    def test_nothing_but_the_teacher_turns_is_trained(self):
        text = decode_labels(self.tok, self.merged)
        self.assertNotIn("commands_remaining", text)
        for student in STUDENT_CALLS:
            self.assertNotIn(student["arguments"]["command"], text)
        self.assertIn(TEACHER_FINAL, text)

    def test_span_targets_predict_each_label_from_the_token_before(self):
        positions, targets, span_of = span_targets(self.merged, 10 ** 6)
        self.assertEqual(len(positions), self.merged.n_label_tokens)
        for pos, target in zip(positions, targets):
            self.assertEqual(self.merged.labels[pos + 1], target)
            self.assertEqual(self.merged.input_ids[pos + 1], target)
        self.assertEqual(sorted(set(span_of)), list(range(len(self.merged.spans))))

    def test_one_pass_losses_equal_the_per_turn_losses(self):
        import torch
        from test_training_runtime import tiny_base

        torch.manual_seed(0)
        model = tiny_base().eval()
        ids = [(i * 7 + 3) % 128 for i in range(60)]
        spans = [(12, 20, True), (31, 36, False), (48, 60, True)]
        labels = [IGNORE] * 60
        for start, end, _ in spans:
            labels[start:end] = ids[start:end]
        merged = Example(task_id="t", seed=0, source="demonstration", turn=1,
                         input_ids=ids, labels=labels, spans=spans)
        positions, targets, span_of = span_targets(merged, 60)
        with torch.no_grad():
            out = model(input_ids=torch.tensor([ids]), logits_to_keep=torch.tensor(positions))
            per_token = torch.nn.functional.cross_entropy(
                out.logits[0].float(), torch.tensor(targets), reduction="none")
            got = one_pass_turn_losses(per_token, targets, span_of, spans, device="cpu",
                                       prefix_tokens=0, prefix_weight=1.0,
                                       frame_ids=(ids[12], ids[48]), frame_weight=16.0)
            want = []
            for start, end, is_tool in spans:
                # The per-turn example: the trajectory cut after this turn.
                full = model(input_ids=torch.tensor([ids[:end]])).logits[0].float()
                losses = torch.nn.functional.cross_entropy(
                    full[start - 1:end - 1], torch.tensor(ids[start:end]), reduction="none")
                weights = torch.tensor(completion_token_weights(
                    [end - start], end - start, [is_tool], prefix_tokens=0, prefix_weight=1.0,
                    targets=[ids[start:end]], frame_ids=(ids[12], ids[48]), frame_weight=16.0)[0])
                want.append(float((losses * weights).sum() / weights.sum()))
        self.assertEqual(len(got), 3)
        for g, w in zip(got.tolist(), want):
            self.assertAlmostEqual(g, w, places=4)

    def test_accumulation_counts_turns_not_examples(self):
        one_pass = [Example(task_id="t", seed=i, source="demonstration", turn=0,
                            input_ids=[1, 2, 3], labels=[IGNORE, 2, 3],
                            spans=[(1, 2, True), (2, 3, False)]) for i in range(4)]
        self.assertEqual(_count_steps([[0], [1], [2], [3]], 4, one_pass), 2)
        self.assertEqual(_count_steps([[0], [1], [2], [3]], 4), 1)


if __name__ == "__main__":
    unittest.main()
