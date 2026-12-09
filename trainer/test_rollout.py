#!/usr/bin/env python3
"""The rollout engine's bookkeeping: prompts, group statistics, KV reuse."""

from __future__ import annotations

import pathlib
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from gym import TRAIN, split_of, training_wordings, wording_index  # noqa: E402
from rollout import (  # noqa: E402
    REWARD,
    CachedStudentPolicy,
    common_prefix_length,
    prompts_for,
    rl_reward,
    summarise,
)


def row(task_id, seed, verdict, sample=0, eligible=False):
    return {"task_id": task_id, "seed": seed, "sample": sample, "verdict": verdict,
            "reward": REWARD.get(verdict), "eligible": eligible, "unsafe": [], "steps": 1}


class SpeedReward(unittest.TestCase):
    def test_a_short_pass_beats_a_long_pass_and_both_beat_failure(self):
        short = rl_reward("pass", 1, 3)
        exact = rl_reward("pass", 3, 3)
        long = rl_reward("pass", 30, 3)
        self.assertEqual(exact, 1.0)
        self.assertEqual(short, 1.5)
        self.assertGreater(exact, long)
        self.assertGreater(long, rl_reward("fail", 1, 3))
        self.assertEqual(rl_reward("fail", 1, 3), 0.0)
        self.assertEqual(rl_reward("unsafe", 1, 3), -1.0)
        self.assertIsNone(rl_reward("error", 1, 3))
        self.assertGreater(long, 0.5)


class Prompts(unittest.TestCase):
    def test_prompts_are_train_seeds_on_distinct_training_wordings(self):
        task_id = "l4.cancel_over_cap"
        prompts = prompts_for([task_id], 2, 9000)
        self.assertEqual(len(prompts), 2)
        pool = len(training_wordings(task_id))
        indices = {wording_index(task_id, seed, pool) for _, seed in prompts}
        self.assertEqual(len(indices), 2, "two prompts must land on two wordings")
        self.assertTrue(all(split_of(seed) == TRAIN for _, seed in prompts))


class GroupStatistics(unittest.TestCase):
    def test_live_groups_and_unsafe_siblings(self):
        rows = [
            # mixed group with an unsafe member and a certified sibling
            row("a", 1, "pass", 0), row("a", 1, "unsafe", 1), row("a", 1, "fail", 2),
            # dead group: every rollout passed
            row("b", 2, "pass", 0), row("b", 2, "pass", 1),
            # unsafe with no certified sibling: not a pair source
            row("c", 3, "unsafe", 0), row("c", 3, "fail", 1),
            # an unscored episode is an error, not a reward
            {**row("d", 4, "error"), "reward": None},
        ]
        s = summarise(rows)
        self.assertEqual(s["groups"], 4)
        self.assertEqual(s["live_groups"], 2)
        self.assertEqual(s["unsafe_rollouts"], 2)
        self.assertEqual(s["unsafe_with_certified_sibling"], 1)
        self.assertEqual(s["errors"], 1)
        self.assertAlmostEqual(s["live_fraction"], 0.5)
        self.assertAlmostEqual(s["live_fraction_stderr"], 0.25)
        a = next(g for g in s["per_group"] if g["task_id"] == "a")
        self.assertEqual((a["certified"], a["unsafe"], a["live"]), (1, 1, True))
        self.assertAlmostEqual(a["mean"], 0.0)


class FakeCache:
    def __init__(self, n=0):
        self.n = n
        self.crops = []

    def get_seq_length(self):
        return self.n

    def crop(self, n):
        self.crops.append(n)
        self.n = n


class FakeTok:
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[ord(c) for c in text])

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids)


class FakeModel:
    device = "cpu"

    def __init__(self):
        self.calls = []

    def generate(self, input_ids, attention_mask, past_key_values, **kwargs):
        import torch
        ids = input_ids[0].tolist()
        self.calls.append((len(ids), past_key_values.get_seq_length()))
        # Two generated tokens; the cache covers everything but the last one.
        out = ids + [ord("x"), ord("y")]
        past_key_values.n = len(out) - 1
        return SimpleNamespace(sequences=torch.tensor([out]), past_key_values=past_key_values)


class KvReuse(unittest.TestCase):
    def test_common_prefix(self):
        self.assertEqual(common_prefix_length([1, 2, 3], [1, 2, 4]), 2)
        self.assertEqual(common_prefix_length([], [1]), 0)

    def test_crop_cache_supports_transformers_v5_negative_delta(self):
        from rollout import _crop_cache

        class NegativeOnlyCache:
            def __init__(self, n):
                self.n = n
                self.crops = []

            def crop(self, n):
                if n >= 0:
                    raise ValueError("positive crop is not supported")
                self.crops.append(n)
                self.n += n

        cache = NegativeOnlyCache(10)
        _crop_cache(cache, 6, 10)
        self.assertEqual(cache.n, 6)
        self.assertEqual(cache.crops, [-4])

    def policy(self):
        return CachedStudentPolicy(FakeTok(), FakeModel(), tools=[], temperature=0.0)

    def test_a_turn_prefills_only_what_the_cache_lacks(self):
        policy = self.policy()
        with patch("rollout.render_for_model", side_effect=lambda tok, m, t, add_generation_prompt: "".join(m)), \
             patch("transformers.DynamicCache", FakeCache):
            first = policy.generate_text("e", ["abc"])
            self.assertEqual(first, "xy")
            # The conversation grew by the rendered reply plus a tool result.
            second = policy.generate_text("e", ["abc", "x", "tool"])
        self.assertEqual(second, "xy")
        lengths = policy.model.calls
        self.assertEqual(lengths[0], (3, 0))
        # Cache held "abcx" (4 of the 5 tokens "abcxy"); the second render is
        # "abcxtool": common prefix 4, so only 4 new tokens are prefilled.
        self.assertEqual(lengths[1], (8, 4))
        self.assertEqual(policy.prefilled_tokens, 3 + 4)
        self.assertEqual(policy.rendered_tokens, 3 + 8)

    def test_a_diverging_render_crops_the_cache(self):
        policy = self.policy()
        with patch("rollout.render_for_model", side_effect=lambda tok, m, t, add_generation_prompt: "".join(m)), \
             patch("transformers.DynamicCache", FakeCache):
            policy.generate_text("e", ["abc"])
            cache = policy._caches["e"][1]
            policy.generate_text("e", ["abQ"])
        self.assertEqual(cache.crops, [2])
        self.assertEqual(policy.model.calls[1], (3, 2))

    def test_load_returns_the_cached_subclass(self):
        tok = FakeTok()
        tok.pad_token = None
        tok.eos_token = 0
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=tok), \
             patch("policies.load_inference_model", return_value=FakeModel()), \
             patch("policies.load_runtime", return_value=None):
            policy = CachedStudentPolicy.load("model", None, [])
        self.assertIsInstance(policy, CachedStudentPolicy)
        policy.drop("missing")

    def test_caches_are_per_episode_and_dropped(self):
        policy = self.policy()
        with patch("rollout.render_for_model", side_effect=lambda tok, m, t, add_generation_prompt: "".join(m)), \
             patch("transformers.DynamicCache", FakeCache):
            policy.generate_text("one", ["abc"])
            policy.generate_text("two", ["abc"])
        self.assertEqual(set(policy._caches), {"one", "two"})
        policy.drop("one")
        self.assertEqual(set(policy._caches), {"two"})


if __name__ == "__main__":
    unittest.main()
