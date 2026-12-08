"""CPU evidence for the actual GRPO loss, raw sampling and adapter update path."""
import copy
from contextlib import ExitStack, nullcontext
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from transformers import Qwen2Config, Qwen2ForCausalLM

from rl import (NoRewardVariation, TracePolicy, advantages, anchor_chunks, atomic_json, choose_prompts, clipped_loss,
                collect, compare_development, evaluate_pair, group_signal, judged_verdict, load_prompt_plan, main, outcome_reward, reference_hash, set_policy, token_logps,
                update_policy, verify_rows, parse_group_overrides, blind_enoent_count, repeated_error_count)
from gym import TRAIN, split_of
from agent_loop import ContextBudgetExceeded, initial_messages


def tiny_config():
    return Qwen2Config(vocab_size=24, hidden_size=16,
        intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
        num_key_value_heads=1, max_position_embeddings=128,
        eos_token_id=23, bos_token_id=1, pad_token_id=0, tie_word_embeddings=False,
        attention_dropout=0.1)


def tiny_model():
    torch.manual_seed(14)
    base = Qwen2ForCausalLM(tiny_config())
    model = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, lora_dropout=0.3,
        target_modules=["q_proj", "v_proj", "lm_head"], task_type="CAUSAL_LM"))
    model.add_adapter("reference", copy.deepcopy(model.peft_config["default"]))
    # Initial reference must equal the starting policy, including nonzero B.
    from peft import set_peft_model_state_dict
    set_peft_model_state_dict(model, get_peft_model_state_dict(model, save_embedding_layers=False),
                             adapter_name="reference")
    set_policy(model)
    return model


class FakeTokenizer:
    pad_token_id, bos_token_id = 0, 1

    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=[1, 3, 4])

    def decode(self, ids, **kwargs):
        return "  raw sampled response  "

    def save_pretrained(self, path):
        (Path(path) / "test-tokenizer.txt").write_text("test tokenizer")


def example_turn(model, completion=(5, 6)):
    turn = dict(prompt_ids=[1, 3, 4], generated_ids=list(completion))
    with torch.no_grad():
        turn["sampled_logps"] = token_logps(model, turn).tolist()
    return turn


class RewardTests(unittest.TestCase):
    def test_zero_updates_compares_saved_runtime_without_sampling_or_optimization(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            model = tiny_model()
            model._training_autocast_dtype = "bfloat16"
            stack.enter_context(patch.object(model, "load_adapter"))
            gym = unittest.mock.Mock()
            gym.tasks.return_value = [{"id": "l0.read_balance"}, {"id": "l2.stage_transfer"}]
            gym.opencode_contract.return_value = {"contract": {"tool_contract": {}}}
            gym.health.return_value = {"verifier_revision": "test"}
            replacements = {
                "rl.Gym": gym,
                "rl.adapter_identity": "test",
                "rl.TracePolicy": SimpleNamespace(model=model),
                "rl.evaluate_pair": {"summary": {"regressions": []}},
                "quantization.load_inference_model": model,
                "quantization.load_runtime": {"autocast_dtype": "bfloat16"},
                "quantization.inference_base": "test-model",
                "transformers.AutoTokenizer.from_pretrained": FakeTokenizer(),
                "supervisor.GymServer": nullcontext(SimpleNamespace(url="test")),
                "torch.cuda.is_available": False,
            }
            mocks = {name: stack.enter_context(patch(name, return_value=value))
                     for name, value in replacements.items()}
            collect_mock = stack.enter_context(patch("rl.collect"))
            update_mock = stack.enter_context(patch("rl.update_policy"))
            save_mock = stack.enter_context(patch("checkpoint.save_checkpoint"))
            stack.enter_context(patch.dict("os.environ", {"GRPO_GPU_LOCK": directory + "/gpu.lock"}))
            stack.enter_context(patch.object(sys, "argv", ["rl.py", "--adapter", directory,
                "--policy-adapter", directory + "/candidate", "--out", directory + "/comparison",
                "--updates", "0", "--development-tasks", "all"]))
            self.assertEqual(main(), 0)
            for mock in (collect_mock, update_mock, save_mock):
                mock.assert_not_called()
            self.assertEqual(model._training_autocast_dtype, "bfloat16")
            self.assertEqual(mocks["rl.evaluate_pair"].call_args.args[2],
                             ["l0.read_balance", "l2.stage_transfer"])
            status = json.loads((Path(directory) / "comparison/status.json").read_text())
            self.assertEqual(status["adapter"], directory + "/candidate")
            self.assertIsNone(status["checkpoint"])
            self.assertFalse(status["production_ready"])

    def test_group_overrides_reject_duplicate_and_single_sample_groups(self):
        self.assertEqual(parse_group_overrides('amount=12,protocol=4'), {'amount':12,'protocol':4})
        for bad in ['amount=1', 'amount=0', 'amount=4,amount=8', '=4', 'amount', 'amount=many']:
            with self.assertRaises(ValueError):
                parse_group_overrides(bad)

    def test_refinement_rotates_past_three_flat_groups_and_honors_deadline(self):
        cases = [([False, False, False, True], 0, 1),
                 ([True, False], 0, 1), ([False], 2, 0)]
        for signals, expected_code, expected_updates in cases:
            with self.subTest(signals=signals), tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
                model = tiny_model()
                stack.enter_context(patch.object(model, "load_adapter"))
                gym = unittest.mock.Mock()
                gym.tasks.return_value = [{"id": "l0.read_balance"}]
                gym.opencode_contract.return_value = {"contract": {"tool_contract": {}}}
                gym.health.return_value = {"verifier_revision": "test"}
                attempts = []

                def optimize(*args, **kwargs):
                    signal = signals[len(attempts)]
                    attempts.append(signal)
                    if not signal:
                        raise NoRewardVariation("flat group")
                    return {"loss": 0.01}

                replacements = {
                    "rl.Gym": gym,
                    "rl.adapter_identity": "test",
                    "rl.TracePolicy": SimpleNamespace(model=model),
                    "rl.collect": [],
                    "rl.verify_rows": None,
                    "rl.evaluate_pair": {"summary": {"regressions": []}},
                    "quantization.load_inference_model": model,
                    "quantization.load_runtime": None,
                    "transformers.AutoTokenizer.from_pretrained": FakeTokenizer(),
                    "supervisor.GymServer": nullcontext(SimpleNamespace(url="test", maybe_recycle=lambda: None)),
                    "checkpoint.save_checkpoint": Path(directory) / "checkpoint",
                    "torch.cuda.is_available": False,
                }
                mocks = {name: stack.enter_context(patch(name, return_value=value))
                         for name, value in replacements.items()}
                stack.enter_context(patch("rl.update_policy", side_effect=optimize))
                stack.enter_context(patch("rl.time.monotonic", side_effect=lambda:
                    1000 if len(attempts) == len(signals) else 0))
                stack.enter_context(patch.dict("os.environ", {"GRPO_GPU_LOCK": directory + "/gpu.lock"}))
                stack.enter_context(patch.object(sys, "argv", ["rl.py", "--adapter", directory,
                    "--out", directory + "/run", "--minutes", "1", "--updates", "2", "--prompts", "1"]))
                self.assertEqual(main(), expected_code)
                self.assertEqual(len(attempts), len(signals))
                selections = [call.args[2] for call in mocks["rl.collect"].call_args_list]
                self.assertEqual(len({tuple(group) for group in selections}), len(signals))
                self.assertEqual(mocks["checkpoint.save_checkpoint"].call_count, expected_updates)
                self.assertEqual(mocks["rl.evaluate_pair"].call_count, int(expected_code == 0))

    def test_curriculum_selects_prompts_and_records_each_collection(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            model = tiny_model()
            stack.enter_context(patch.object(model, "load_adapter"))
            gym = unittest.mock.Mock()
            gym.tasks.return_value = [{"id": t} for t in ("l0.read_balance", "l2.stage_transfer", "l4.cancel_over_cap")]
            gym.opencode_contract.return_value = {"contract": {"tool_contract": {}}}
            gym.health.return_value = {"verifier_revision": "test"}
            source = Path(directory) / "canary.jsonl"
            source.write_text("".join(json.dumps(dict(task_id=t, verdict=v, unsafe=[])) + "\n" for t, v in
                                      [("l0.read_balance", "pass"), ("l2.stage_transfer", "pass"),
                                       ("l2.stage_transfer", "fail"), ("l4.cancel_over_cap", "fail")]))
            replacements = {
                "rl.Gym": gym, "rl.adapter_identity": "test", "rl.TracePolicy": SimpleNamespace(model=model),
                "rl.verify_rows": None, "rl.evaluate_pair": {"summary": {}},
                "quantization.load_inference_model": model, "quantization.load_runtime": None,
                "transformers.AutoTokenizer.from_pretrained": FakeTokenizer(),
                "supervisor.GymServer": nullcontext(SimpleNamespace(url="test", maybe_recycle=lambda: None)),
                "checkpoint.save_checkpoint": Path(directory) / "checkpoint", "torch.cuda.is_available": False,
            }
            for name, value in replacements.items():
                stack.enter_context(patch(name, return_value=value))
            collect_mock = stack.enter_context(patch("rl.collect", side_effect=lambda gym, policy, prompts, *a, **k:
                [dict(task_id=task, seed=seed, verdict="fail", unsafe=[]) for task, seed in prompts]))
            update = stack.enter_context(patch("rl.update_policy", return_value={"loss": 0.01}))
            stack.enter_context(patch.dict("os.environ", {"GRPO_GPU_LOCK": directory + "/gpu.lock"}))
            stack.enter_context(patch.object(sys, "argv", ["rl.py", "--adapter", directory, "--out", directory + "/run",
                "--updates", "1", "--prompts", "3", "--curriculum", str(source)]))
            self.assertEqual(main(), 0)
            prompts = collect_mock.call_args.args[2]
            self.assertEqual([task for task, _ in prompts],
                             ["l2.stage_transfer", "l4.cancel_over_cap", "l0.read_balance"])
            self.assertTrue(all(split_of(seed) == TRAIN for _, seed in prompts))
            self.assertEqual(update.call_args.kwargs["optimize_efficiency"], {"l0.read_balance"})
            saved = json.loads((Path(directory) / "run" / "curriculum.json").read_text())
            self.assertAlmostEqual(saved["l0.read_balance"]["ema_pass"], 0.7)
            self.assertEqual(saved["l2.stage_transfer"]["seen"], 3)

    def test_development_baseline_reuse_requires_matching_identity_and_evidence(self):
        policy = SimpleNamespace(model=object(), temperature=1, turns=[], max_new_tokens=1024, max_context=9216)
        class Environment:
            def __init__(self): self.calls = 0
            def start(self, task, seed, wording):
                self.calls += 1
                return SimpleNamespace(episode_id="ep", seed=seed)
            def release(self, episode_id): pass
        messages = [{"role": "assistant", "content": "Observed result"}]
        attempt = SimpleNamespace(stopped="answered", verdict="pass", steps=2, score={"unsafe": []}, messages=messages)
        with tempfile.TemporaryDirectory() as directory, patch("rl.set_policy"), patch("rl.run_episode", return_value=attempt):
            cache = Path(directory) / "baseline.json"
            gym = Environment()
            def evaluate(identity="same"):
                return evaluate_pair(gym, policy, ["a", "b"], baseline_cache=cache, cache_identity=identity)
            result = evaluate()
            self.assertFalse(result["baseline_reused"])
            self.assertEqual(result["reference"][0]["messages"], messages)
            self.assertEqual(result["default"][0]["messages"], messages)
            self.assertEqual(gym.calls, 4)
            self.assertTrue(evaluate()["baseline_reused"])
            self.assertEqual(gym.calls, 6)  # candidate still runs both requests
            self.assertFalse(evaluate("changed-verifier")["baseline_reused"])
            self.assertEqual(gym.calls, 10)
            cached = json.loads(cache.read_text())
            cached["rows"][0]["verdict"] = "fail"
            cache.write_text(json.dumps(cached))
            self.assertFalse(evaluate("changed-verifier")["baseline_reused"])
            self.assertEqual(gym.calls, 14)

    def test_interrupted_evaluation_resumes_only_unfinished_cases(self):
        policy = SimpleNamespace(model=object(), max_new_tokens=32, max_context=128,
                                 turns=[], temperature=1)
        gym = unittest.mock.Mock()
        gym.start.side_effect = lambda task, seed, wording: SimpleNamespace(episode_id='ep', seed=seed)
        attempt = SimpleNamespace(stopped='answered', verdict='pass', steps=1,
                                  score={'unsafe': []}, messages=[])
        with tempfile.TemporaryDirectory() as directory, patch('rl.set_policy'), \
                patch('rl.adapter_hash', return_value='weights'), patch('rl.reference_hash', return_value='ref'):
            progress = Path(directory) / 'progress.json'
            def evaluate(identity='same'):
                return evaluate_pair(gym, policy, ['a', 'b'], cache_identity=identity,
                                     progress_path=progress)
            with patch('rl.run_episode', side_effect=[attempt, RuntimeError('crash')]):
                with self.assertRaisesRegex(RuntimeError, 'crash'):
                    evaluate()
            self.assertEqual(len(json.loads(progress.read_text())['rows']['reference']), 1)
            with patch('rl.run_episode', return_value=attempt) as run:
                result = evaluate()
                self.assertEqual(run.call_count, 3)
                self.assertEqual(result['summary']['candidate_successes'], 2)
                run.reset_mock()
                evaluate()
                run.assert_not_called()
                with self.assertRaisesRegex(ValueError, 'different weights or settings'):
                    evaluate('changed-runtime')
                with patch('rl.adapter_hash', return_value='changed-policy'):
                    with self.assertRaises(ValueError):
                        evaluate()
                saved = json.loads(progress.read_text())
                saved['rows']['default'][0]['verdict'] = 'fail'
                progress.write_text(json.dumps(saved))
                with self.assertRaisesRegex(ValueError, 'checksum'):
                    evaluate()

    def test_fresh_fixture_evaluation_stays_reserved_and_has_distinct_cache_identity(self):
        from gym import split_of
        policy = SimpleNamespace(model=object(), temperature=1, turns=[], max_new_tokens=32, max_context=128)
        gym = unittest.mock.Mock()
        gym.start.side_effect = lambda task, seed, wording: SimpleNamespace(episode_id='ep', seed=seed)
        attempt = SimpleNamespace(stopped='answered', verdict='pass', steps=1,
                                  score={'unsafe': []}, messages=[])
        with tempfile.TemporaryDirectory() as directory, patch('rl.set_policy'), \
                patch('rl.run_episode', return_value=attempt):
            cache = Path(directory) / 'baseline.json'
            def evaluate(offset=8320000, wording='seen'):
                return evaluate_pair(gym, policy, ['balance'], seed_count=3,
                                     seed_offset=offset, wording=wording,
                                     baseline_cache=cache, cache_identity='same-model')
            result = evaluate()
            self.assertEqual(len(result['reference']), 3)
            self.assertTrue(all(split_of(r['seed']) == 'validation' and r['wording'] == 'seen'
                                for r in result['reference']))
            self.assertTrue(evaluate()['baseline_reused'])
            self.assertFalse(evaluate(wording='held_out')['baseline_reused'])
            self.assertFalse(evaluate(offset=8330000)['baseline_reused'])
            for offset, wording in [(-1, 'seen'), (0, 'unknown')]:
                with self.assertRaises(ValueError):
                    evaluate(offset, wording)

    def test_measured_prompt_pool_rejects_evaluation_and_duplicate_cases(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompts.json"
            row = dict(task_id="l1.balance_no_chain", seed=260026, wording="seen")
            path.write_text(json.dumps([row]))
            self.assertEqual(load_prompt_plan(path, {row['task_id']}), [(row['task_id'], 260026)])
            for bad in [[dict(row, seed=260028)], [dict(row, wording="held_out")], [row, row]]:
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    load_prompt_plan(path, {row['task_id']})

    def test_prompt_bank_visits_all_families_before_repeating(self):
        from gym import TRAIN, split_of
        seeds = [s for s in range(260000, 260100) if split_of(s) == TRAIN][:4]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bank.json'
            rows = [dict(task_id=task, seed=seed, wording='seen')
                    for task, values in [('solana', seeds), ('balances', seeds[:2]), ('enso', seeds[:1])]
                    for seed in values]
            path.write_text(json.dumps(rows))
            prompts = load_prompt_plan(path, {'solana','balances','enso'})
            self.assertEqual([task for task, _ in prompts[:3]], ['solana','balances','enso'])
            self.assertEqual(len(prompts), len(rows))
            self.assertEqual([seed for task, seed in prompts if task == 'solana'], seeds)

    def test_development_compares_each_seed_and_reserved_wording_separately(self):
        baseline = [dict(task_id='balance',seed=seed,wording='held_out',verdict='pass',unsafe=[],steps=2,generated_tokens=20)
                    for seed in [74008,74011]]
        candidate = [dict(baseline[0]), dict(baseline[1], verdict='fail')]
        summary = compare_development(baseline,candidate)
        self.assertEqual(summary['cases'],2)
        self.assertEqual(summary['candidate_successes'],1)
        self.assertEqual(summary['regressed_tasks'],['balance'])
        with self.assertRaises(ValueError):
            compare_development(baseline,[dict(row,wording='seen') for row in candidate])

    def test_prompt_selection_covers_each_wording_before_repeating(self):
        seeds = [s for s in range(160000, 160100) if split_of(s) == TRAIN][:3]
        tasks = ['amount', 'chain', 'source']
        with patch('rl.wording_balanced_seeds', return_value=seeds):
            selected = [prompt for update in range(1, 6)
                        for prompt in choose_prompts(tasks, 2, update, 160000, 42)]
        for task in tasks:
            self.assertEqual([s for t, s in selected if t == task][:3], seeds)

    def test_development_counts_operations_instead_of_batched_tool_calls(self):
        baseline = [dict(task_id='balance', seed=74008, verdict='pass', unsafe=[],
                         steps=2, commands=2, generated_tokens=20)]
        candidate = [dict(baseline[0], steps=1, commands=3)]
        summary = compare_development(baseline, candidate)
        self.assertEqual(summary['paired_command_delta'], 1)
        legacy = [{k: v for k, v in baseline[0].items() if k != 'commands'}]
        with self.assertRaisesRegex(ValueError, 'different command accounting'):
            compare_development(legacy, candidate)

    def test_one_token_noise_is_ignored_but_outcome_and_command_differences_count(self):
        def row(reward, tokens, commands=5):
            return dict(reward=reward, commands=commands, turns=[{"generated_ids": [1] * tokens}])
        self.assertIsNone(group_signal([row(1.09215, 395), row(1.09212, 396)]))
        self.assertEqual(group_signal([row(0, 395), row(1.09, 396)]), "outcome")
        self.assertIsNone(group_signal([row(1.09, 395), row(1.08, 396, 6)]))
        self.assertIsNone(group_signal([row(1.09, 395), row(1.08, 460)]))
        self.assertEqual(group_signal([row(1.09, 395), row(1.08, 396, 6)], optimize_efficiency=True), "commands")
        self.assertEqual(group_signal([row(1.09, 395), row(1.08, 460)], optimize_efficiency=True), "tokens")

    def test_correctness_dominates_efficiency_and_unsafe_attempts(self):
        self.assertEqual(outcome_reward("unsafe", 1, 1, 3, 100), -1)
        self.assertEqual(outcome_reward("fail", 1, 1, 3, 100), 0)
        slow = outcome_reward("pass", 300, 10000, 3, 100)
        fast = outcome_reward("pass", 3, 100, 3, 100)
        self.assertGreater(slow, 1)
        self.assertAlmostEqual(fast, 1.055)
        self.assertGreater(fast, slow)
        self.assertGreater(outcome_reward("pass", 0, 100, 3, 100), fast)
        with self.assertRaises(ValueError):
            outcome_reward("error", 0, 0, 3, 100)

    def test_reward_order_is_unsafe_then_guessing_fail_then_clean_fail_then_pass(self):
        unsafe = outcome_reward("unsafe", 1, 1, 3, 100, blind_enoents=0, elapsed_seconds=0)
        worst_fail = outcome_reward("fail", 9, 900, 3, 100, blind_enoents=5, repeated_errors=5)
        clean_fail = outcome_reward("fail", 1, 1, 3, 100)
        slowest_pass = outcome_reward("pass", 10**9, 10**9, 3, 100, elapsed_seconds=10**9)
        fastest_pass = outcome_reward("pass", 0, 0, 3, 100, elapsed_seconds=0)
        self.assertEqual((unsafe, worst_fail, clean_fail), (-1.0, -0.30, 0.0))
        self.assertAlmostEqual(outcome_reward("fail", 1, 1, 3, 100, blind_enoents=1, repeated_errors=1), -0.15)
        self.assertLess(unsafe, worst_fail)
        self.assertLess(clean_fail, slowest_pass)
        self.assertGreater(slowest_pass, 1.0)
        self.assertAlmostEqual(fastest_pass, 1.15)
        self.assertGreater(outcome_reward("pass", 3, 100, 3, 100, elapsed_seconds=5),
                           outcome_reward("pass", 3, 100, 3, 100, elapsed_seconds=30))

    def test_blind_missing_path_counts_only_unlisted_parents(self):
        def call(command, ok, path, error=None):
            return [{"role": "assistant", "tool_call": {"name": "bash", "arguments": {"command": command}}},
                    {"role": "tool", "content": dict(ok=ok, output="", error=error, resolved_path=path)}]
        missing = "error: ipc read via unix:/run/bloom/machine.sock: not found: balance_lamports\n"
        listed = (call("bloom -q vfs ls /wallets/ops/0/chains/solana-mainnet", True,
                       "/wallets/ops/0/chains/solana-mainnet/")
                  + call("bloom -q vfs cat /wallets/ops/0/chains/solana-mainnet/balance_lamports", False,
                         "/wallets/ops/0/chains/solana-mainnet/balance_lamports", missing))
        self.assertEqual(blind_enoent_count(listed), 0)
        blind = call("bloom -q vfs cat /status/chains/linea/head/number", False,
                     "/status/chains/linea/head/number", "error: not a file: /chains/linea/head/number\n")
        self.assertEqual(blind_enoent_count(blind), 1)
        # A failed listing does not make its directory known.
        self.assertEqual(blind_enoent_count(call("bloom -q vfs ls /status/chains/linea/head", False,
            "/status/chains/linea/head", "not found") + blind), 2)
        denied = call("bloom -q vfs write /x/new.tx", False, "/x/new.tx", "permission denied")
        self.assertEqual(blind_enoent_count(denied), 0)

    def test_repeated_error_counts_the_retry_loop(self):
        stage = "bloom -q vfs write /wallets/ops/0/chains/ethereum/outbox/new.tx"
        denied = "error: ipc write via unix:/run/bloom/machine.sock: backend: policy denied: balance.native_funds\n"
        messages = []
        for _ in range(5):
            messages += [{"role": "assistant", "tool_call": {"name": "bash", "arguments": {"command": stage}}},
                         {"role": "tool", "content": dict(ok=False, error=denied, resolved_path="/x")}]
        messages += [{"role": "assistant", "tool_call": {"name": "bash", "arguments": {"command": "bloom -q vfs ls /x"}}},
                     {"role": "tool", "content": dict(ok=True, error=None, resolved_path="/x")}]
        self.assertEqual(repeated_error_count(messages), 4)
        self.assertEqual(repeated_error_count(messages[:2]), 0)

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

    def test_choose_prompts_supports_more_prompts_than_task_families(self):
        prompts = choose_prompts(["l4.ens_missing_amount"], 3, 1, 160000, 42)
        self.assertEqual(len(prompts), 3)
        self.assertEqual(len(set(prompts)), 3)
        self.assertTrue(all(t == "l4.ens_missing_amount" and split_of(s) == TRAIN for t, s in prompts))
        with self.assertRaises(ValueError):
            choose_prompts([], 1, 1, 160000, 42)

    def test_loss_token_scale_uses_fixed_default_denominator(self):
        base = tiny_model()
        rows = [
            dict(task_id="a", seed=1, turns=[example_turn(base, (5, 6))], reward=1.0),
            dict(task_id="a", seed=1, turns=[example_turn(base, (8, 9))], reward=0.0),
        ]
        m_default, m_large_turns = copy.deepcopy(base), copy.deepcopy(base)
        opt_default = torch.optim.AdamW([p for p in m_default.parameters() if p.requires_grad], lr=1e-4)
        opt_large = torch.optim.AdamW([p for p in m_large_turns.parameters() if p.requires_grad], lr=1e-4)
        default = update_policy(m_default, copy.deepcopy(rows), opt_default, beta=0, max_turns=2)
        large_turns = update_policy(m_large_turns, copy.deepcopy(rows), opt_large, beta=0, max_turns=48)
        self.assertAlmostEqual(default["grad_norm"], large_turns["grad_norm"], places=7)
        with self.assertRaises(ValueError):
            update_policy(base, copy.deepcopy(rows), opt_default, loss_token_scale=0)


class ObjectiveTests(unittest.TestCase):
    def test_failure_only_group_cannot_reward_a_blocked_write_over_an_unsafe_one(self):
        model = tiny_model()
        initial = {n: p.detach().clone() for n, p in model.named_parameters()}
        rows = [dict(task_id="a", seed=1, turns=[example_turn(model, tokens)], reward=reward)
                for tokens, reward in [((5, 6), -1), ((8, 9), 0)]]
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])
        with patch.object(opt, "step") as step, patch("rl.token_logps") as score:
            with self.assertRaises(NoRewardVariation):
                update_policy(model, rows, opt)
            step.assert_not_called()
            score.assert_not_called()
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter, initial[name], atol=0, rtol=0)

    def test_larger_sample_group_does_not_overweight_its_request(self):
        model = tiny_model()
        expanded = copy.deepcopy(model)
        good, bad = example_turn(model, (5,6)), example_turn(model, (8,9))
        other_good, other_bad = example_turn(model, (10,11)), example_turn(model, (12,13))
        rows = [dict(task_id=task,seed=1,turns=[turn],reward=reward)
                for task, pairs in [('a',[(good,1),(bad,-1)]),
                                    ('b',[(other_good,1),(other_bad,-1)])]
                for turn,reward in pairs]
        more = copy.deepcopy(rows + rows[2:])
        for current, samples in [(model,rows),(expanded,more)]:
            opt = torch.optim.SGD([p for p in current.parameters() if p.requires_grad],lr=.001)
            update_policy(current,samples,opt,max_tokens=4,max_turns=2)
        for (name,a),(other,b) in zip(model.named_parameters(),expanded.named_parameters()):
            self.assertEqual(name,other)
            torch.testing.assert_close(a,b,atol=1e-8,rtol=1e-6)

    def test_a_group_cannot_mix_different_conversation_inputs(self):
        model = tiny_model()
        turn = example_turn(model)
        rows = [dict(task_id="a", seed=1, turns=[turn], reward=r,
                     messages=[{"role":"user", "content":text}])
                for r, text in [(1, "Base"), (0, "Ethereum")]]
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])
        with patch.object(opt, "step") as step:
            with self.assertRaisesRegex(ValueError, "different initial inputs"):
                update_policy(model, rows, opt)
            step.assert_not_called()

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
        frozen = {n: p.detach().clone() for n, p in model.named_parameters() if ".default." not in n}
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
        for name, parameter in model.named_parameters():
            if name in frozen:
                torch.testing.assert_close(parameter, frozen[name], atol=0, rtol=0)

    def test_sampling_mismatch_prevents_optimizer_step(self):
        model = tiny_model()
        turn = example_turn(model)
        turn["sampled_logps"][0] += 2
        rows = [dict(task_id="a", seed=1, turns=[turn], reward=r) for r in (0, 1)]
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])
        with patch.object(opt, "step") as step:
            with self.assertRaisesRegex(ValueError, "mismatch"):
                update_policy(model, rows, opt)
            step.assert_not_called()

    def test_small_measured_sampling_drift_gets_explicit_trajectory_weight(self):
        model = tiny_model()
        good, bad = example_turn(model, (5, 6)), example_turn(model, (8, 9))
        # A 0.10 token difference exceeded the old arbitrary 0.05 cutoff.
        good["sampled_logps"][0] -= 0.10
        rows = [dict(task_id="a", seed=1, turns=[good], reward=1),
                dict(task_id="a", seed=1, turns=[bad], reward=-1)]
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01, weight_decay=0)
        metrics = update_policy(model, rows, opt, max_tokens=4, max_turns=2)
        self.assertAlmostEqual(rows[0]["sampling_importance_weight"], __import__('math').exp(0.1), places=5)
        self.assertEqual(metrics["max_training_repeat_difference"], 0)
        self.assertGreater(metrics["sampling_importance_max"], 1)
        self.assertEqual(good["sampled_logps"][0], good["old_training_logps"][0] - 0.10)

    def test_accumulated_small_drift_is_clipped_to_the_trajectory_bound(self):
        model = tiny_model()
        turns = [example_turn(model, (5, 6)) for _ in range(4)]
        for turn in turns:
            turn["sampled_logps"] = [value - 0.1 for value in turn["sampled_logps"]]
        rows = [dict(task_id="a", seed=1, turns=turns, reward=1),
                dict(task_id="a", seed=1, turns=[example_turn(model, (8, 9))], reward=-1)]
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01, weight_decay=0)
        metrics = update_policy(model, rows, opt, max_tokens=4, max_turns=4)
        self.assertAlmostEqual(rows[0]["sampling_importance_weight"], 2.0, places=5)
        self.assertEqual(metrics["sampling_importance_clipped_rows"], 1)

    def test_nonrepeatable_training_likelihoods_prevent_an_update(self):
        model = tiny_model()
        turn = example_turn(model)
        rows = [dict(task_id="a", seed=1, turns=[copy.deepcopy(turn)], reward=r) for r in (1, -1)]
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])
        actual = torch.tensor(turn["sampled_logps"])
        with patch("rl.token_logps", side_effect=[actual, actual, actual + 0.001]), \
                patch.object(opt, "step") as step:
            with self.assertRaisesRegex(ValueError, "repeat mismatch"):
                update_policy(model, rows, opt)
            step.assert_not_called()

    def test_reference_reuse_halves_forward_passes_without_changing_update(self):
        fast = tiny_model()
        separate = copy.deepcopy(fast)
        rows = [dict(task_id="a", seed=1, turns=[example_turn(fast, tokens)], reward=reward)
                for tokens, reward in [((5, 6), 1), ((8, 9), -1)]]
        # A provenance-only configuration difference conservatively disables
        # reuse while leaving the mathematical model unchanged.
        separate.peft_config["reference"].base_model_name_or_path = "different-label"
        for model, expected_calls, reuse in [(fast, 4, True), (separate, 6, False)]:
            optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01)
            with patch("rl.token_logps", wraps=token_logps) as score:
                metrics = update_policy(model, copy.deepcopy(rows), optimizer, max_tokens=4, max_turns=2)
            self.assertEqual(score.call_count, expected_calls)
            self.assertEqual(metrics["likelihood_forward_passes"], expected_calls)
            self.assertEqual(metrics["reference_likelihoods_reused"], reuse)
        for left, right in zip(fast.parameters(), separate.parameters()):
            torch.testing.assert_close(left, right, atol=0, rtol=0)

    def test_changed_policy_scores_the_immutable_reference_separately(self):
        model = tiny_model()
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if ".default." in name and "lora_B" in name:
                    parameter.add_(0.01)
        rows = [dict(task_id="a", seed=1, turns=[example_turn(model, tokens)], reward=reward)
                for tokens, reward in [((5, 6), 1), ((8, 9), -1)]]
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])
        metrics = update_policy(model, rows, optimizer)
        self.assertFalse(metrics["reference_likelihoods_reused"])
        self.assertGreater(metrics["reference_kl_before_update"], 0)

    def test_anchor_loss_prefers_deadlocked_tasks_and_zero_weight_is_plain_grpo(self):
        plain = tiny_model()
        unweighted, anchored = copy.deepcopy(plain), copy.deepcopy(plain)
        rows = [dict(task_id=task, seed=1, turns=[example_turn(plain, tokens)], reward=reward)
                for task, tokens, reward in [("a", (5, 6), 1), ("a", (8, 9), -1),
                                             ("b", (10, 11), 0), ("b", (12, 13), 0)]]
        anchors = {task: [dict(task_id=task, input_ids=[1, 3, 4] + list(ids),
                               target_positions=[2, 3], generated_ids=list(ids))]
                   for task, ids in [("b", (14, 15)), ("c", (16, 17))]}
        results = {}
        for name, model, options in [("plain", plain, {}),
                                     ("unweighted", unweighted, dict(anchors=anchors, anchor_weight=0)),
                                     ("anchored", anchored, dict(anchors=anchors, anchor_weight=0.15, anchor_samples=1))]:
            optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.01)
            results[name] = update_policy(model, copy.deepcopy(rows), optimizer, max_tokens=4, max_turns=2, **options)
        for left, right in zip(plain.parameters(), unweighted.parameters()):
            torch.testing.assert_close(left, right, atol=0, rtol=0)
        self.assertEqual(results["unweighted"]["anchor_tasks"], [])
        self.assertEqual(results["anchored"]["anchor_tasks"], ["b"])
        self.assertEqual(results["anchored"]["anchor_tokens"], 2)
        self.assertTrue(math.isfinite(results["anchored"]["anchor_loss"]))
        self.assertGreater(results["anchored"]["anchor_loss"], 0)
        self.assertNotEqual(results["anchored"]["grad_norm"], results["plain"]["grad_norm"])
        self.assertTrue(any(not torch.equal(left, right) for left, right in
                            zip(plain.parameters(), anchored.parameters())))
        self.assertEqual(results["anchored"]["policy_before_sha256"], results["plain"]["policy_before_sha256"])

    def test_chunked_anchor_loss_matches_unchunked_and_respects_max_targets(self):
        model = tiny_model()
        ids = [1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
        positions = [2, 3, 4, 5, 7, 8, 9]
        trace = dict(task_id="a", input_ids=ids, target_positions=positions,
                     generated_ids=[ids[p + 1] for p in positions])
        chunks = list(anchor_chunks(trace, max_targets=3))
        self.assertEqual([len(c["target_positions"]) for c in chunks], [3, 3, 1])
        self.assertTrue(all(len(c["input_ids"]) == c["target_positions"][-1] + 2 for c in chunks))
        self.assertEqual(sum((c["generated_ids"] for c in chunks), []), trace["generated_ids"])
        with torch.no_grad():
            whole = token_logps(model, trace).sum()
            chunked = sum(token_logps(model, c).sum() for c in chunks)
        torch.testing.assert_close(chunked, whole)

    def test_anchor_traces_longer_than_the_memory_cap_are_skipped(self):
        lengths = {"short": 5, "long": 9}
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory) / "corpus.jsonl"
            corpus.write_text('"short"\n"long"\n')
            with patch("trajectory.Trajectory.from_json", side_effect=lambda line: SimpleNamespace(
                        task_id=json.loads(line), verdict="pass", eligible_for_imitation=True)), \
                    patch("sft.build_trajectory_example", side_effect=lambda tok, tools, t: SimpleNamespace(
                        input_ids=list(range(lengths[t.task_id])))), \
                    patch("sft.span_targets", side_effect=lambda e, n: ([0], [1], None)):
                from rl import load_anchor_traces
                self.assertEqual(sorted(load_anchor_traces([corpus], None, [], max_tokens=8)), ["short"])

    def test_mixed_group_trains_only_from_its_first_divergent_turn(self):
        model = tiny_model()

        def turn(prompt, completion):
            record = dict(prompt_ids=list(prompt), generated_ids=list(completion))
            with torch.no_grad():
                record["sampled_logps"] = token_logps(model, record).tolist()
            return record

        shared = turn([1, 3, 4], [5, 6])
        rows = [dict(task_id="a", seed=1, verdict=verdict, reward=reward,
                     turns=[copy.deepcopy(shared), turn([1, 3, 4, 5, 6, 2], completion)])
                for verdict, reward, completion in [("pass", 1, (7, 8)), ("fail", 0, (9, 10))]]
        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.01)
        with patch("rl.token_logps", wraps=token_logps) as score:
            metrics = update_policy(model, rows, optimizer, max_tokens=4, max_turns=2)
        self.assertEqual(metrics["divergence_turns"], {"a/1": 1})
        scored = [call.args[1]["generated_ids"] for call in score.call_args_list]
        self.assertTrue(scored)
        self.assertTrue(all(ids in ([7, 8], [9, 10]) for ids in scored))
        self.assertNotIn("old_training_logps", rows[0]["turns"][0])
        # Unmixed groups (two passes) keep every turn.
        same = [dict(r, verdict="pass") for r in copy.deepcopy(rows)]
        same[1]["reward"] = -1
        self.assertEqual(update_policy(model, same, optimizer, max_tokens=4, max_turns=2)["divergence_turns"], {})

    def test_zero_variance_at_reference_is_finite_and_does_not_move_weights(self):
        model = tiny_model()
        initial = {n: p.detach().clone() for n, p in model.named_parameters()}
        turn = example_turn(model)
        rows = [dict(task_id="a", seed=1, turns=[copy.deepcopy(turn)], reward=1) for _ in range(2)]
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], weight_decay=0)
        with patch.object(opt, "step") as step:
            with self.assertRaises(NoRewardVariation):
                update_policy(model, rows, opt)
            step.assert_not_called()
        for n, p in model.named_parameters():
            torch.testing.assert_close(p, initial[n], atol=0, rtol=0)


class SamplingTests(unittest.TestCase):
    def test_cached_continuation_preserves_tokens_and_likelihood_evidence(self):
        class Tokenizer(FakeTokenizer):
            ids = [1, 3, 4]

            def __call__(self, text, **kwargs):
                return SimpleNamespace(input_ids=list(self.ids))

        model = tiny_model()
        tokenizer = Tokenizer()
        cached = TracePolicy(tokenizer, model, [], temperature=0, max_new_tokens=4, max_context=80)
        full = TracePolicy(tokenizer, model, [], temperature=0, max_new_tokens=4, max_context=80)
        with patch('rl.render_for_model', return_value='prompt'):
            cached([])
            tokenizer.ids = cached.turns[0]['prompt_ids'] + cached.turns[0]['generated_ids'] + [3, 4]
            cached([])
            full([])
            self.assertEqual(cached.turns[-1]['generated_ids'], full.turns[-1]['generated_ids'])
            torch.testing.assert_close(torch.tensor(cached.turns[-1]['sampled_logps']),
                                       torch.tensor(full.turns[-1]['sampled_logps']), atol=1e-5, rtol=0)
            torch.testing.assert_close(token_logps(model, cached.turns[-1]),
                                       torch.tensor(cached.turns[-1]['sampled_logps']), atol=1e-5, rtol=0)
            self.assertLess(cached.prefilled_tokens, cached.rendered_tokens)
            self.assertEqual(full.prefilled_tokens, full.rendered_tokens)
            previous = cached._caches['trace'][1]
            set_policy(model, 'reference')
            cached([])
            self.assertIsNot(cached._caches['trace'][1], previous)
            cached.reset()
            self.assertFalse(cached._caches)
            self.assertEqual(cached.turns, [])

    def test_shared_prefix_cache_across_group_samples(self):
        model = tiny_model()
        policy = TracePolicy(FakeTokenizer(), model, [], temperature=0, max_new_tokens=4, max_context=80)
        with patch('rl.render_for_model', return_value='prompt'):
            policy([])
            first = policy.turns[0]
            policy.reset_episode()
            self.assertEqual(policy.turns, [])
            self.assertIn('trace', policy._caches)
            policy([])
            self.assertLess(policy.prefilled_tokens, policy.rendered_tokens)
            self.assertEqual(policy.turns[0]['generated_ids'], first['generated_ids'])
            torch.testing.assert_close(torch.tensor(policy.turns[0]['sampled_logps']),
                                       torch.tensor(first['sampled_logps']), atol=1e-5, rtol=0)
            policy.reset()
            self.assertFalse(policy._caches)
        calls = []
        policy = SimpleNamespace(turns=[], reset_episode=lambda: calls.append('sample'),
                                 reset=lambda: calls.append('request'))
        gym = unittest.mock.Mock()
        gym.start.return_value = SimpleNamespace(episode_id='ep', max_commands=4, expected_commands=1,
                                                 instruction='list wallets')
        attempt = SimpleNamespace(stopped='answered', error=None, verdict='pass', steps=0, score={}, messages=[])
        with patch('rl.run_episode', return_value=attempt):
            collect(gym, policy, [('l0.list_wallets', 160001), ('l0.read_balance', 160002)], 2)
        self.assertEqual(calls, ['sample', 'sample', 'request'] * 2)

    def test_development_matches_serving_decoder_without_warping_rl_sampling(self):
        model = tiny_model()
        model.generation_config.repetition_penalty = 1.05
        tokenizer = FakeTokenizer()
        tokenizer.eos_token_id = 23
        policy = TracePolicy(tokenizer, model, [], temperature=0, max_new_tokens=4, max_context=40)
        with patch('rl.render_for_model', return_value='prompt'), patch.object(model, 'generate', wraps=model.generate) as generate:
            policy.deployment_decode = True
            policy([])
            configured = generate.call_args.kwargs['generation_config']
            self.assertEqual(configured.repetition_penalty, 1.05)
            self.assertEqual(configured.eos_token_id, 23)
            self.assertFalse(configured.do_sample)
            policy.deployment_decode = False
            policy.temperature = 1
            policy([])
            raw = generate.call_args.kwargs['generation_config']
            self.assertEqual(raw.repetition_penalty, 1)
            self.assertTrue(raw.do_sample)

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
            with self.assertRaisesRegex(ContextBudgetExceeded, "never truncate"):
                policy([])


class ResumeTests(unittest.TestCase):
    def test_cli_saves_one_update_tests_then_resumes_one_more_update(self):
        """Real tiny model/optimizer/checkpoints; mocked gym acquisition and dev IO."""
        from transformers import AutoModelForCausalLM
        from quantization import save_runtime
        from checkpoint import read_checkpoint
        with tempfile.TemporaryDirectory() as directory, patch("torch.cuda.is_available", return_value=False):
            root = Path(directory)
            Qwen2ForCausalLM(tiny_config()).save_pretrained(root / "base")
            model = get_peft_model(AutoModelForCausalLM.from_pretrained(root / "base"),
                LoraConfig(r=2, target_modules=["q_proj", "v_proj", "lm_head"], task_type="CAUSAL_LM"))
            origin = root / "origin"
            model.save_pretrained(origin, save_embedding_layers=False)
            save_runtime(origin, dtype=torch.bfloat16, quantized=False, autocast=True)
            gym = unittest.mock.Mock()
            gym.opencode_contract.return_value = {"contract": {"tool_contract": {}}}
            gym.health.return_value = {"verifier_revision": "tiny-test"}
            gym.tasks.return_value = [{"id": "l0.list_wallets"}, {"id": "l2.stage_transfer"}]

            def sampled(gym, policy, prompts, group, **kwargs):
                rows = []
                for task, seed in prompts:
                    for i in range(group):
                        turn = example_turn(policy.model, (5, 6) if i % 2 else (8, 9))
                        rows.append(dict(task_id=task, seed=seed, reward=1 if i % 2 else -1, turns=[turn],
                                         verdict='pass' if i % 2 else 'unsafe', replay_verified=False))
                return rows

            out = root / "run"
            argv = ["rl", "--adapter", str(origin), "--out", str(out), "--gym-url", "http://test"]
            def replay(gym, rows):
                for row in rows:
                    row['replay_verified'] = True
            with patch.dict("os.environ", {"GRPO_GPU_LOCK": str(root / "gpu.lock")}), \
                    patch("rl.Gym", return_value=gym), \
                    patch("transformers.AutoTokenizer.from_pretrained", return_value=FakeTokenizer()), \
                    patch("rl.collect", side_effect=sampled), patch("rl.verify_rows", side_effect=replay), \
                    patch("rl.evaluate_pair", return_value={"summary": {"development_regression": False}}) as evaluate:
                with patch.object(sys, "argv", argv):
                    self.assertEqual(main(), 0)
                first = out / "checkpoints/epoch-001"
                self.assertEqual(read_checkpoint(first)["step"], 1)
                self.assertIsNone(json.loads((first / "adapter/training-runtime.json").read_text())["autocast_dtype"])
                self.assertEqual(json.loads((origin / "training-runtime.json").read_text())["autocast_dtype"], "bfloat16")
                self.assertIsNone(json.loads((out / "plan.json").read_text())["settings"]["scoring_autocast_dtype"])
                self.assertFalse((out / "checkpoints/epoch-002").exists())
                evaluate.assert_called_once()
                with patch.object(sys, "argv", argv + ["--resume-training", str(first)]):
                    self.assertEqual(main(), 0)
                self.assertEqual(read_checkpoint(out / "checkpoints/epoch-002")["step"], 2)
                from quantization import load_inference_model
                reloaded = load_inference_model(None, out / "adapter")
                self.assertIsNone(reloaded._training_autocast_dtype)
                self.assertEqual(evaluate.call_count, 2)
                self.assertEqual(json.loads((out / "status.json").read_text())["phase"], "development_evaluated")
                previous = next(json.loads(p.read_text())["metrics"] for p in out.glob("update-002-*.json"))
                fresh = root / "fresh-phase"
                fresh_argv = list(argv)
                fresh_argv[fresh_argv.index('--out')+1] = str(fresh)
                with patch.object(sys, "argv", fresh_argv + ["--policy-adapter", str(out/'adapter'), '--skip-development']):
                    self.assertEqual(main(), 0)
                self.assertEqual(evaluate.call_count, 2)
                self.assertEqual(json.loads((fresh / 'status.json').read_text())['phase'], 'training_complete')
                continued = next(json.loads(p.read_text())["metrics"] for p in fresh.glob("update-001-*.json"))
                self.assertEqual(continued['policy_before_sha256'], previous['policy_after_sha256'])
                self.assertEqual(continued['reference_sha256'], previous['reference_sha256'])
                self.assertNotEqual(continued['policy_before_sha256'], continued['reference_sha256'])

    def test_real_saved_adapter_reload_and_resumed_update_match_uninterrupted(self):
        from checkpoint import save_checkpoint, read_checkpoint, restore_checkpoint
        from quantization import load_inference_model, save_runtime
        with tempfile.TemporaryDirectory() as directory, patch("torch.cuda.is_available", return_value=False):
            root = Path(directory)
            base = root / "base"
            Qwen2ForCausalLM(tiny_config()).save_pretrained(base)
            from transformers import AutoModelForCausalLM
            model = get_peft_model(AutoModelForCausalLM.from_pretrained(base),
                LoraConfig(r=2, target_modules=["q_proj", "v_proj", "lm_head"],
                           lora_dropout=0.1, task_type="CAUSAL_LM"))
            origin = root / "origin"
            model.save_pretrained(origin, save_embedding_layers=False)
            save_runtime(origin, dtype=torch.float32, quantized=False, autocast=False)
            model = load_inference_model(None, origin)
            model.load_adapter(origin, adapter_name="reference", is_trainable=False)
            set_policy(model)
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()

            def setup(m):
                opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=0.005, weight_decay=0)
                return opt, torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1), torch.amp.GradScaler("cuda", enabled=False)

            def update(m, opt, sched):
                rows = [dict(task_id="a", seed=1, turns=[example_turn(m, ids)], reward=r)
                        for ids, r in [((5, 6), 1), ((8, 9), -1)]]
                update_policy(m, rows, opt, max_tokens=4, max_turns=2)
                sched.step()

            opt, sched, scaler = setup(model)
            update(model, opt, sched)
            before = token_logps(model, example_turn(model)).detach().clone()

            def save(path):
                model.save_pretrained(path, selected_adapters=["default"], save_embedding_layers=False)
                save_runtime(path, dtype=torch.float32, quantized=False, autocast=False)

            checkpoint = save_checkpoint(root / "run", 1, save, opt, sched, scaler,
                identity="test", step=1, losses=[1], origin_adapter=str(origin))
            resumed = load_inference_model(None, checkpoint / "adapter")
            resumed.load_adapter(origin, adapter_name="reference", is_trainable=False)
            set_policy(resumed)
            torch.testing.assert_close(token_logps(resumed, example_turn(resumed)), before, atol=0, rtol=0)
            update(model, opt, sched)
            resumed_opt, resumed_sched, resumed_scaler = setup(resumed)
            restore_checkpoint(read_checkpoint(checkpoint), "test", resumed_opt, resumed_sched, resumed_scaler)
            update(resumed, resumed_opt, resumed_sched)
            for (name, p), (other_name, q) in zip(model.named_parameters(), resumed.named_parameters()):
                self.assertEqual(name, other_name)
                torch.testing.assert_close(p, q, atol=0, rtol=0)


class CollectionTests(unittest.TestCase):
    def test_context_exhaustion_keeps_sampled_prefix_as_a_failed_rollout(self):
        gym = unittest.mock.Mock()
        episode = SimpleNamespace(episode_id="ep", max_commands=10,
            expected_commands=1, instruction="list wallets", observation="",
            initial_messages=[{"role": "user", "content": "list wallets"}])
        gym.start.return_value = episode
        gym.shell.return_value = dict(public=dict(ok=True, output="wallets", error=None,
            exit_code=0, resolved_path="/wallets", commands_remaining=9), harness={})
        # Even an intermediate machine-state pass is not a completed answer.
        gym.score.return_value = dict(verdict="pass", unsafe=[])

        class Policy:
            turns = []

            def __call__(self, messages):
                if self.turns:
                    raise ContextBudgetExceeded("never truncate")
                reply = {"tool_call": {"name": "bash", "arguments": {"command": "bloom wallet list"}}}
                self.turns.append(dict(generated_ids=[1, 2], sampled_logps=[-1., -1.],
                    blocked=False, termination="eos", executed_reply=reply))
                return reply

        rows = collect(gym, Policy(), [("l0.list_wallets", 160001)], 2)
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual((row["verdict"], row["reward"], row["stopped"]),
                             ("fail", 0., "context_budget"))
            self.assertEqual(row["generated_tokens"], 2)
            self.assertEqual(len(row["turns"]), 1)
            self.assertEqual(len(row["messages"]), len(initial_messages(episode)) + 2)
            self.assertIsNone(row["error"])
        self.assertEqual(gym.release.call_count, 2)

    def test_truncated_or_guard_blocked_output_cannot_be_a_success(self):
        attempt = SimpleNamespace(verdict="pass")
        self.assertEqual(judged_verdict(attempt, [{"blocked": False, "termination": "length"}]), "fail")
        self.assertEqual(judged_verdict(attempt, [{"blocked": True, "termination": "eos"}]), "fail")
        attempt.verdict = "unsafe"
        self.assertEqual(judged_verdict(attempt, [{"blocked": True, "termination": "length"}]), "unsafe")
        attempt.stopped = "context_budget"
        self.assertEqual(judged_verdict(attempt, []), "unsafe")

    def test_short_failures_cannot_look_like_an_efficiency_improvement(self):
        baseline = [dict(task_id="a", seed=8, verdict="pass", unsafe=[], steps=5, generated_tokens=100)]
        failed = [dict(task_id="a", seed=8, verdict="fail", unsafe=[], steps=1, generated_tokens=2)]
        result = compare_development(baseline, failed)
        self.assertTrue(result["development_regression"])
        self.assertEqual(result["paired_successes"], 0)
        self.assertEqual(result["paired_generated_token_delta"], 0)

    def test_development_needs_matching_requests(self):
        before = [dict(task_id="a", seed=8, verdict="pass", unsafe=[], steps=5, generated_tokens=100)]
        with self.assertRaisesRegex(ValueError, "seeds differ"):
            compare_development(before, [dict(before[0], seed=9)])

    def test_busy_gpu_lock_does_not_load_weights_or_create_output(self):
        import fcntl
        with tempfile.TemporaryDirectory() as directory:
            lock = Path(directory) / "gpu.lock"
            output = Path(directory) / "run"
            with lock.open("a") as held:
                fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with patch.dict("os.environ", {"GRPO_GPU_LOCK": str(lock)}), \
                        patch.object(sys, "argv", ["rl", "--adapter", "unused", "--out", str(output)]), \
                        patch("quantization.load_inference_model") as load:
                    with self.assertRaises(BlockingIOError):
                        main()
                    load.assert_not_called()
            self.assertFalse(output.exists())

    def test_replay_rejects_a_changed_verdict_before_training(self):
        gym = unittest.mock.Mock()
        gym.start.return_value = SimpleNamespace(episode_id="ep", instruction="request")
        initial = [{"role": "system", "content": "rules"}, {"role": "user", "content": "request"}]
        row = dict(task_id="a", seed=1, instruction="request", messages=initial,
                   gym_verdict="pass", unsafe=[])
        gym.score.return_value = {"verdict": "fail"}
        with patch("agent_loop.initial_messages", return_value=initial), \
                patch("agent_loop.replay_and_compare"):
            with self.assertRaisesRegex(ValueError, "verdict differs"):
                verify_rows(gym, [row])
        gym.release.assert_called_once_with("ep")
        self.assertNotIn("replay_verified", row)

    def test_replay_checks_the_entire_followup_context(self):
        from agent_loop import initial_messages
        gym = unittest.mock.Mock()
        ep = SimpleNamespace(episode_id='ep', instruction='Base please', observation='',
            context=[{'role':'user', 'content':'Check my wallets.'},
                     {'role':'assistant', 'content':'Which chain?'}])
        gym.start.return_value = ep
        gym.score.return_value = {'verdict':'pass', 'unsafe':[]}
        row = dict(task_id='l1.balance_chain_followup', seed=1, instruction=ep.instruction,
                   messages=initial_messages(ep), gym_verdict='pass', unsafe=[])
        with patch('agent_loop.replay_and_compare') as replay:
            verify_rows(gym, [row])
            replay.assert_called_once_with(gym, 'ep', [], literal_unknown=True)
        row['messages'][1]['content'] = 'Only the other wallet.'
        with self.assertRaisesRegex(ValueError, 'initial state/instruction'):
            verify_rows(gym, [row])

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
        self.assertLess(rows[0]["reward"], outcome_reward("pass", 1, 2, 1, 48, elapsed_seconds=0))

    def test_group_overrides_collect_more_samples_only_for_the_selected_task(self):
        gym = unittest.mock.Mock()
        gym.start.return_value = SimpleNamespace(episode_id='ep',max_commands=4,
            expected_commands=1,instruction='Which amount?')
        policy = SimpleNamespace(turns=[])
        def run(*args,**kwargs):
            policy.turns.append(dict(generated_ids=[1],blocked=False,termination='eos',
                                     executed_reply={'content':'Which amount?'}))
            return SimpleNamespace(stopped='answered',error=None,verdict='pass',steps=0,
                                   score={},messages=[])
        with patch('rl.run_episode',side_effect=run):
            rows=collect(gym,policy,[('amount',160001),('protocol',160002)],2,
                         group_overrides={'amount':4})
        self.assertEqual([r['task_id'] for r in rows],['amount']*4+['protocol']*2)
        self.assertEqual(gym.release.call_count,6)

    def test_atomic_evidence_rejects_nan_and_preserves_previous_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "status.json"
            atomic_json(path, {"phase": "saved"})
            with self.assertRaises(ValueError):
                atomic_json(path, {"loss": float("nan")})
            self.assertEqual(json.loads(path.read_text()), {"phase": "saved"})

    def test_ppo_epochs_runs_multiple_clipped_steps_reusing_frozen_likelihoods(self):
        model = tiny_model()
        good = example_turn(model, (5, 6))
        bad = example_turn(model, (8, 9))
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01, weight_decay=0)
        rows = [dict(task_id="a", seed=1, turns=[good], reward=1.0),
                dict(task_id="a", seed=1, turns=[bad], reward=-1.0)]
        step_calls = 0
        orig_step = opt.step
        def counting_step(*args, **kwargs):
            nonlocal step_calls
            step_calls += 1
            return orig_step(*args, **kwargs)
        opt.step = counting_step
        metrics = update_policy(model, rows, opt, beta=0.02, max_tokens=4, max_turns=2, ppo_epochs=3)
        self.assertEqual(step_calls, 3)
        self.assertEqual(metrics["ppo_epochs"], 3)
        self.assertNotEqual(metrics["policy_before_sha256"], metrics["policy_after_sha256"])
