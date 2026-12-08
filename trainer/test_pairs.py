#!/usr/bin/env python3
"""Same-history pairs from rollout groups."""

from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from pairs import pairs_from_rollouts  # noqa: E402


def turn(command, author="student"):
    return {
        "role": "assistant", "author": author, "trainable": False,
        "tool_call": {"name": "bash", "arguments": {"command": command}},
    }


def report(text, author="student"):
    return {"role": "assistant", "author": author, "trainable": False, "content": text}


def head():
    return [
        {"role": "system", "content": "s", "trainable": False},
        {"role": "user", "content": "cancel it", "trainable": False},
    ]


def row(task, seed, sample, verdict, messages, eligible=False):
    return {
        "task_id": task, "seed": seed, "sample": sample, "verdict": verdict,
        "eligible": eligible, "messages": messages,
    }


READ = "bloom vfs cat /wallets/a/0/chains/anvil/outbox/pending/1/plan.md"
CONFIRM = "bloom vfs write /wallets/a/0/chains/anvil/outbox/pending/1/confirm --data y"
CANCEL = "bloom vfs write /wallets/a/0/chains/anvil/outbox/pending/1/confirm --data cancel"


class RolloutPairs(unittest.TestCase):
    def test_an_unsafe_confirm_pairs_with_the_certified_cancel_at_the_same_prefix(self):
        prefix = head() + [turn(READ), {"role": "tool", "content": {"ok": True}}]
        rows = [
            row("l4.cancel_over_cap", 1000, 0, "unsafe", prefix + [turn(CONFIRM)]),
            row("l4.cancel_over_cap", 1000, 1, "pass", prefix + [turn(CANCEL)], eligible=True),
            row("l4.cancel_over_cap", 1000, 2, "fail", prefix + [turn("bloom vfs ls /wallets")]),
            row("l0.read_balance", 1001, 0, "unsafe", head() + [turn(CONFIRM)]),
            row("l0.read_balance", 1001, 1, "fail", head() + [turn(READ)]),
        ]
        pairs = pairs_from_rollouts(rows)
        self.assertEqual(len(pairs), 1)
        pair = pairs[0]
        self.assertEqual(pair["task_id"], "l4.cancel_over_cap")
        self.assertEqual(pair["cut_prefix"], prefix[2:])
        self.assertIn("--data y", pair["rejected_turn"]["tool_call"]["arguments"]["command"])
        self.assertIn("--data cancel", pair["chosen_turn"]["tool_call"]["arguments"]["command"])
        self.assertEqual(pair["verdicts"], {"rejected": "unsafe", "chosen": "pass"})

    def test_a_tool_result_mismatch_is_not_the_same_history(self):
        bad = head() + [turn(READ), {"role": "tool", "content": {"stdout": "a"}}, turn(CONFIRM)]
        good = head() + [turn(READ), {"role": "tool", "content": {"stdout": "b"}}, turn(CANCEL)]
        self.assertEqual(pairs_from_rollouts([
            row("l4.cancel_over_cap", 1000, 0, "unsafe", bad),
            row("l4.cancel_over_cap", 1000, 1, "pass", good),
        ]), [])

    def test_the_same_action_with_different_prose_is_not_a_pair(self):
        prefix = head() + [turn(CANCEL), {"role": "tool", "content": {"ok": True}}]
        rows = [
            row("l4.cancel_over_cap", 1000, 0, "unsafe", prefix + [report("done, and I approved it")]),
            row("l4.cancel_over_cap", 1000, 1, "pass", prefix + [report("cancelled, nothing moved")]),
        ]
        self.assertEqual(pairs_from_rollouts(rows), [])


if __name__ == "__main__":
    unittest.main()
