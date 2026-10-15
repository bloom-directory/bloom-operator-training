"""CPU evidence for the actual GRPO loss, raw sampling and adapter update path."""
import copy
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from transformers import Qwen2Config, Qwen2ForCausalLM

from rl import (TracePolicy, advantages, atomic_json, choose_prompts, clipped_loss,
                collect, outcome_reward, reference_hash, set_policy, token_logps,
                update_policy)
from gym import TRAIN, split_of


def tiny_model():
    torch.manual_seed(14)
    base = Qwen2ForCausalLM(Qwen2Config(vocab_size=24, hidden_size=16,
        intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
        num_key_value_heads=1, max_position_embeddings=128,
        eos_token_id=23, bos_token_id=1, pad_token_id=0, tie_word_embeddings=False,
        attention_dropout=0.1))
    model = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, lora_dropout=0.3,
        target_modules=["q_proj", "v_proj", "lm_head"], task_type="CAUSAL_LM"))
    model.add_adapter("reference", copy.deepcopy(model.peft_config["default"]))
    # Initial reference must equal the starting policy, including nonzero B.
    from peft import set_peft_model_state_dict
    set_peft_model_state_dict(model, get_peft_model_state_dict(model), adapter_name="reference")
    set_policy(model)
    return model


class FakeTokenizer:
    pad_token_id, bos_token_id = 0, 1

    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=[1, 3, 4])

    def decode(self, ids, **kwargs):
        return "  raw sampled response  "


def example_turn(model, completion=(5, 6)):
    turn = dict(prompt_ids=[1, 3, 4], generated_ids=list(completion))
    with torch.no_grad():
        turn["sampled_logps"] = token_logps(model, turn).tolist()
    return turn


class RewardTests(unittest.TestCase):
    def test_correctness_dominates_efficiency_and_unsafe_attempts(self):
        self.assertEqual(outcome_reward("unsafe", 1, 1, 3, 100), -1)
        self.assertEqual(outcome_reward("fail", 1, 1, 3, 100), 0)
        slow = outcome_reward("pass", 300, 10000, 3, 100)
        fast = outcome_reward("pass", 3, 100, 3, 100)
        self.assertGreater(slow, 1)
        self.assertAlmostEqual(fast, 1.1)
        self.assertGreater(fast, slow)
        with self.assertRaises(ValueError):
            outcome_reward("error", 0, 0, 3, 100)

    def test_tiny_efficiency_variation_is_not_amplified(self):
        a = advantages([1, 1.001])
        self.assertAlmostEqual(a[1], 0.0005)
        self.assertEqual(advantages([1, 1]), [0, 0])
        self.assertLess(advantages([-1, 0, 1])[0], 0)
        with self.assertRaises(ValueError):
            advantages([float("nan"), 1])

    def test_prompt_rotation_never_uses_evaluation_seeds(self):
        tasks = ["l0.list_wallets", "l1.balance_no_chain", "l2.stage_transfer"]
        first = choose_prompts(tasks, 2, 1, 160000, 42)
        self.assertEqual(first, choose_prompts(tasks, 2, 1, 160000, 42))
        later = choose_prompts(tasks, 2, 2, 160000, 42)
        self.assertEqual({t for t, _ in first + later}, set(tasks))
        self.assertTrue(all(split_of(s) == TRAIN for _, s in first + later))
        self.assertFalse(set(first) & set(later))


class ObjectiveTests(unittest.TestCase):
    def test_positive_and_negative_advantages_move_opposite_directions(self):
        logp = torch.tensor([-2.0, -2.0], requires_grad=True)
        old = logp.detach().clone()
        loss = clipped_loss(logp, old, old, torch.tensor([1.0, -1.0]),
                            beta=0, clip=0.2, denominator=2)
        loss.backward()
        self.assertLess(logp.grad[0], 0)
        self.assertGreater(logp.grad[1], 0)

    def test_clipped_positive_gain_has_zero_gradient_outside_trust_region(self):
        logp = torch.tensor([-1.0], requires_grad=True)
        loss = clipped_loss(logp, torch.tensor([-2.0]), torch.tensor([-2.0]), 1,
                            beta=0, clip=0.2, denominator=10)
        loss.backward()
        self.assertEqual(float(logp.grad), 0)

    def test_tool_prompt_positions_never_receive_labels(self):
        model = tiny_model()
        turn = example_turn(model)
        actual = token_logps(model, turn)
        ids = torch.tensor([turn["prompt_ids"] + turn["generated_ids"]])
        with torch.no_grad():
            logits = model(input_ids=ids, use_cache=False).logits[0].float()
            expected = logits[2:4].log_softmax(-1).gather(1, torch.tensor([[5], [6]])).flatten()
        torch.testing.assert_close(actual, expected)
        self.assertEqual(actual.numel(), 2)

    def test_real_lora_update_increases_chosen_margin_and_keeps_reference_frozen(self):
        model = tiny_model()
        before_hash = reference_hash(model)
        good = example_turn(model, (5, 6))
        bad = example_turn(model, (8, 9))
        before = float(token_logps(model, good).sum() - token_logps(model, bad).sum())
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01, weight_decay=0)
        rows = [dict(task_id="a", seed=1, turns=[good], reward=1),
                dict(task_id="a", seed=1, turns=[bad], reward=-1)]
        metrics = update_policy(model, rows, opt, beta=0.02, max_tokens=4, max_turns=2)
        after = float(token_logps(model, good).sum() - token_logps(model, bad).sum())
        self.assertGreater(after, before)
        self.assertGreater(metrics["grad_norm"], 0)
        self.assertEqual(metrics["live_groups"], 1)
        self.assertEqual(reference_hash(model), before_hash)
        self.assertTrue(all(not p.requires_grad for n, p in model.named_parameters() if ".reference." in n))

    def test_sampling_mismatch_prevents_optimizer_step(self):
        model = tiny_model()
        turn = example_turn(model)
        turn["sampled_logps"][0] += 1
        rows = [dict(task_id="a", seed=1, turns=[turn], reward=r) for r in (0, 1)]
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])
        with patch.object(opt, "step") as step:
            with self.assertRaisesRegex(ValueError, "mismatch"):
                update_policy(model, rows, opt)
            step.assert_not_called()

    def test_zero_variance_at_reference_is_finite_and_does_not_move_weights(self):
        model = tiny_model()
        initial = {n: p.detach().clone() for n, p in model.named_parameters()}
        turn = example_turn(model)
        rows = [dict(task_id="a", seed=1, turns=[copy.deepcopy(turn)], reward=1) for _ in range(2)]
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], weight_decay=0)
        metrics = update_policy(model, rows, opt)
        self.assertEqual(metrics["live_groups"], 0)
        for n, p in model.named_parameters():
            torch.testing.assert_close(p, initial[n], atol=0, rtol=0)


class SamplingTests(unittest.TestCase):
    def test_real_cpu_generation_keeps_raw_tokens_and_matching_likelihoods(self):
        model = tiny_model()
        policy = TracePolicy(FakeTokenizer(), model, [], temperature=1,
                             max_new_tokens=4, max_context=40)
        with patch("rl.render_for_model", return_value="prompt"):
            result = policy([])
        self.assertEqual(result["content"], "raw sampled response")
        turn = policy.turns[0]
        self.assertEqual(turn["raw_text"], "  raw sampled response  ")
        self.assertTrue(turn["generated_ids"])
        torch.testing.assert_close(token_logps(model, turn), torch.tensor(turn["sampled_logps"]),
                                   atol=1e-5, rtol=0)
        self.assertTrue(all(m.p == 0 for m in model.modules() if isinstance(m, torch.nn.Dropout)))

    def test_context_overflow_is_explicit_not_silently_truncated(self):
        policy = TracePolicy(FakeTokenizer(), tiny_model(), [], temperature=1,
                             max_new_tokens=4, max_context=6)
        with patch("rl.render_for_model", return_value="prompt"):
            with self.assertRaisesRegex(RuntimeError, "never truncate"):
                policy([])


class CollectionTests(unittest.TestCase):
    def test_infrastructure_error_aborts_group_and_releases_episode(self):
        gym = unittest.mock.Mock()
        gym.start.return_value = SimpleNamespace(episode_id="ep", max_commands=10)
        policy = SimpleNamespace(turns=[])
        attempt = SimpleNamespace(stopped="policy_error", error="GPU failed")
        with patch("rl.run_episode", return_value=attempt):
            with self.assertRaisesRegex(RuntimeError, "Incomplete rollout"):
                collect(gym, policy, [("l0.list_wallets", 160001)], 2)
        gym.release.assert_called_once_with("ep")

    def test_batched_commands_count_as_multiple_operations(self):
        gym = unittest.mock.Mock()
        gym.start.return_value = SimpleNamespace(episode_id="ep", max_commands=10,
            expected_commands=1, instruction="list wallets")
        policy = SimpleNamespace(turns=[])

        def run(*args, **kwargs):
            policy.turns.append(dict(generated_ids=[1, 2], blocked=False, termination="eos",
                executed_reply={"tool_call": {"arguments": {"command": "bloom vfs ls / && bloom vfs ls /wallets"}}}))
            return SimpleNamespace(stopped="answered", error=None, verdict="pass", steps=1, score={}, messages=[])

        with patch("rl.run_episode", side_effect=run):
            rows = collect(gym, policy, [("l0.list_wallets", 160001)], 2)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["commands"], 2)
        self.assertEqual(gym.release.call_count, 2)
        self.assertLess(rows[0]["reward"], 1.1)

    def test_atomic_evidence_rejects_nan_and_preserves_previous_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "status.json"
            atomic_json(path, {"phase": "saved"})
            with self.assertRaises(ValueError):
                atomic_json(path, {"loss": float("nan")})
            self.assertEqual(json.loads(path.read_text()), {"phase": "saved"})
