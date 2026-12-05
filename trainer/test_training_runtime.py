"""Regression tests for storage ownership, reload precision and strict frames."""
import json
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM

from quantization import load_inference_model, load_runtime, save_runtime
from sft import attach_lora, unique_trainable_parameters, step_optimizer, optimizer_groups, completion_token_weights
from tool_calls import parse_strict_call
from trajectory import Corpus


def tiny_base():
    return Qwen2ForCausalLM(Qwen2Config(
        vocab_size=128, hidden_size=32, intermediate_size=64,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
        tie_word_embeddings=True,
    ))


class TrainingRuntime(unittest.TestCase):
    def test_chunked_cross_entropy_matches_full_values_and_gradients(self):
        from sft import chunked_cross_entropy
        torch.manual_seed(0)
        logits = torch.randn(13, 50, dtype=torch.bfloat16, requires_grad=True)
        target = torch.randint(0, 50, (13,))
        full = torch.nn.functional.cross_entropy(logits.float(), target, reduction="none")
        (expected,) = torch.autograd.grad((full * torch.arange(13.0)).sum(), logits)
        chunked = chunked_cross_entropy(logits, target, chunk=4)
        (actual,) = torch.autograd.grad((chunked * torch.arange(13.0)).sum(), logits)
        self.assertTrue(torch.equal(chunked, full))
        self.assertTrue(torch.equal(actual, expected))

    def test_frame_weight_covers_both_delimiters_only_in_labeled_tool_calls(self):
        weights = completion_token_weights([4, 2], 4, [True, False], prefix_tokens=0,
                                          prefix_weight=1, targets=[[100, 5, 6, 101], [-100, -100, 100, 101]],
                                          frame_ids=(100, 101), frame_weight=16)
        self.assertEqual(weights, [[16, 1, 1, 16], [1, 1, 1, 1]])

    def test_independent_head_rate_keeps_every_parameter_once(self):
        model = attach_lora(tiny_base(), 4, gradient_checkpointing=False,
                            lora_targets=("q_proj", "lm_head"))
        parameters = unique_trainable_parameters(model)
        groups = optimizer_groups(model, parameters, 1e-4, 1e-3)
        ids = [id(p) for g in groups for p in g["params"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {id(p) for p in parameters})
        self.assertEqual([g["lr"] for g in groups], [1e-4, 1e-3])

    def test_partial_accumulation_uses_the_actual_example_count(self):
        parameter = torch.nn.Parameter(torch.tensor([0.0]))
        reference = torch.nn.Parameter(torch.tensor([0.0]))
        optimizer = torch.optim.SGD([parameter], lr=1.0)
        expected_optimizer = torch.optim.SGD([reference], lr=1.0)
        # Two examples in a planned group of eight; each loss was divided by eight.
        parameter.grad = torch.tensor([0.2 / 8 + 0.6 / 8])
        reference.grad = torch.tensor([(0.2 + 0.6) / 2])
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        step_optimizer([parameter], optimizer, scaler, scaled=False, normalization=8 / 2)
        expected_optimizer.step()
        torch.testing.assert_close(parameter, reference, rtol=0, atol=0)

    def test_independent_head_updates_and_reloads_exactly(self):
        torch.manual_seed(42)
        with tempfile.TemporaryDirectory() as directory:
            base_path = Path(directory) / "base"
            adapter_path = Path(directory) / "adapter"
            base = tiny_base()
            base.save_pretrained(base_path)
            model = attach_lora(base, 4, gradient_checkpointing=False,
                                lora_targets=("q_proj", "lm_head"))
            parameters = unique_trainable_parameters(model)
            self.assertFalse(any("lora_embedding" in n for n, _ in model.named_parameters()))
            optimizer = torch.optim.AdamW(parameters, lr=0.01)
            tokens = torch.tensor([[1, 2, 3, 4]])
            for _ in range(2):
                model(tokens, labels=tokens).loss.backward()
                optimizer.step()
                optimizer.zero_grad()
            model.eval()
            expected = model(tokens).logits.detach()
            model.peft_config["default"].base_model_name_or_path = str(base_path)
            model.save_pretrained(adapter_path)
            save_runtime(adapter_path, dtype=torch.float32, quantized=False, autocast=False)
            with patch("torch.cuda.is_available", return_value=False):
                restored = load_inference_model(str(base_path), str(adapter_path))
            unique_trainable_parameters(restored)
            torch.testing.assert_close(restored(tokens).logits, expected, rtol=0, atol=0)
            self.assertTrue(all(p.dtype == torch.float32 for n, p in restored.named_parameters()
                                if "lora_" in n))

    def test_tied_adapter_is_refused_before_optimizer_construction(self):
        model = get_peft_model(tiny_base(), LoraConfig(
            r=4, task_type="CAUSAL_LM", target_modules=["q_proj", "lm_head"],
            ensure_weight_tying=True))
        with self.assertRaisesRegex(RuntimeError, "Aliased trainable storage"):
            unique_trainable_parameters(model)

    def test_runtime_rejects_mismatched_quantization(self):
        with tempfile.TemporaryDirectory() as directory:
            save_runtime(directory, dtype=torch.bfloat16, quantized=True, autocast=True)
            with self.assertRaisesRegex(ValueError, "disagrees"):
                load_runtime(directory)

    def test_script_evaluation_uses_the_saved_runtime(self):
        from evaluate import load_policy
        with patch("quantization.load_runtime", return_value={"base_dtype": "float32"}), \
             patch("quantization.load_inference_model") as load, \
             patch("evaluate.AutoTokenizer.from_pretrained") as tokenizer:
            tok, model = load_policy("base", "adapter")
            self.assertIs(model, load.return_value)
            self.assertIs(tok, tokenizer.return_value)
            load.assert_called_once_with("base", "adapter")
            tokenizer.assert_called_once_with("adapter")
            with self.assertRaisesRegex(ValueError, "cannot be overridden"):
                load_policy("base", "adapter", fp32=True)

    def test_strict_frames_reject_repairs_prose_and_wrong_schema(self):
        call = {"name": "bash", "arguments": {"command": "command -v bloom"}}
        frame = "<tool_call>" + json.dumps(call) + "</tool_call>"
        self.assertEqual(parse_strict_call(frame), call)
        for invalid in [json.dumps(call), "prose " + frame, frame + frame,
                        frame.replace("</tool_call>", "<tool_call>"),
                        '<tool_call>{"name":"bash","arguments":[]}</tool_call>',
                        '<tool_call>{"name":"bash","arguments":{"command":"ls","timeout":true}}</tool_call>']:
            self.assertIsNone(parse_strict_call(invalid), invalid)

    def test_seeded_selection_is_reproducible_and_keeps_correction_priority(self):
        corpus = Corpus.__new__(Corpus)
        corpus._rows = [SimpleNamespace(task_id="a", source="demonstration", seed=i)
                        for i in range(20) if i % 10 < 8]
        selected = corpus.balanced_sample(per_family=3, sampling_seed=42)
        self.assertEqual(selected, corpus.balanced_sample(per_family=3, sampling_seed=42))
        self.assertNotEqual(selected, corpus._rows[:3])
        self.assertNotEqual(selected, corpus.balanced_sample(per_family=3, sampling_seed=43))
        correction = SimpleNamespace(task_id="a", source="correction", seed=97)
        corpus._rows.append(correction)
        self.assertIs(corpus.balanced_sample(per_family=1, sampling_seed=42,
                                           prefer_corrections=True)[0], correction)


class WordingSelection(unittest.TestCase):
    def test_capped_sampling_covers_wordings_without_displacing_corrections(self):
        from gym import training_wordings, wording_index, wording_balanced_seeds
        family = "l0.read_balance"
        count = len(training_wordings(family))
        corpus = Corpus.__new__(Corpus)
        corpus._rows = [SimpleNamespace(task_id=family, source="demonstration", seed=i)
                        for i in wording_balanced_seeds(family, 2)]
        selected = corpus.balanced_sample(per_family=count, sampling_seed=42, balance_wordings=True)
        self.assertEqual({wording_index(family, r.seed, count) for r in selected}, set(range(count)))
        correction = SimpleNamespace(task_id=family, source="correction", seed=101)
        corpus._rows.append(correction)
        selected = corpus.balanced_sample(per_family=count + 1, sampling_seed=42,
                                         balance_wordings=True, prefer_corrections=True)
        self.assertIs(selected[0], correction)
        self.assertEqual({wording_index(family, r.seed, count) for r in selected[1:]}, set(range(count)))

    def test_procedural_families_draw_training_seeds_without_a_task_file(self):
        from gym import TRAIN, split_of, wording_balanced_seeds
        seeds = wording_balanced_seeds("proc.read_leaf", 2)
        self.assertEqual(len(seeds), 6)
        self.assertTrue(all(split_of(s) == TRAIN for s in seeds))


class PreparedRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "scripts/prepare-operator-run.py"
        spec = importlib.util.spec_from_file_location("prepare_operator_run", path)
        cls.launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.launcher)

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.run = Path(self.directory.name)
        (self.run / "memory-check").mkdir()
        (self.run / "overfit-gate.json").write_text('{"passed":true}')
        (self.run / "memory-check/train.json").write_text('{"peak_vram_mib":5000}')
        self.ready = {"gates_passed": True, "preflight_fingerprint": {"sources": "same"},
                      "corpus_hash": "corpus", "gpu": "fixture GPU",
                      "memory_check": {"peak_vram_mib": 5000},
                      "overfit_gate_sha256": self.launcher.file_hash(self.run / "overfit-gate.json"),
                      "memory_check_sha256": self.launcher.file_hash(self.run / "memory-check/train.json")}
        self.args = SimpleNamespace(corpus="corpus.jsonl", bloom_bin="bloom", verify_ready=True)

    def verify(self, free_mib=7000):
        (self.run / "ready.json").write_text(json.dumps(self.ready))
        with patch.object(self.launcher, "preflight_fingerprint", return_value={"sources": "same"}), \
             patch("trajectory.Corpus") as corpus, \
             patch("torch.cuda.get_device_name", return_value="fixture GPU"), \
             patch("torch.cuda.mem_get_info", return_value=(free_mib * 2**20, 8192 * 2**20)), \
             patch.object(self.launcher, "full_run") as full:
            corpus.return_value.content_hash.return_value = "corpus"
            self.launcher.start_prepared(self.args, self.run)
            full.assert_not_called()

    def test_matching_evidence_is_verified_without_training(self):
        self.verify()

    def test_changed_source_refuses_launch(self):
        self.ready["preflight_fingerprint"] = {"sources": "changed"}
        with self.assertRaisesRegex(AssertionError, "changed"):
            self.verify()

    def test_changed_report_refuses_launch(self):
        (self.run / "overfit-gate.json").write_text('{"passed":false}')
        with self.assertRaisesRegex(AssertionError, "evidence changed"):
            self.verify()

    def test_insufficient_memory_refuses_launch(self):
        with self.assertRaisesRegex(AssertionError, "Insufficient"):
            self.verify(free_mib=5100)

    def test_existing_full_adapter_is_preserved(self):
        (self.run / "full/adapter").mkdir(parents=True)
        with self.assertRaisesRegex(AssertionError, "Preserve"):
            self.verify()


class OperatorTrainingLaunch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "scripts/run-operator-training.py"
        spec = importlib.util.spec_from_file_location("run_operator_training", path)
        cls.launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.launcher)

    def test_reinforcement_uses_the_recorded_turn_budget_and_validation_seeds(self):
        command = self.launcher.reinforcement_command(
            "runs/training/adapter", Path("runs/operator/reinforcement"),
            20, 8, 2, None, None)
        self.assertEqual(command[command.index("--max-turns") + 1], "48")
        self.assertEqual(command[command.index("--development-seeds") + 1], "2")
        self.assertEqual(command[command.index("--out") + 1], "runs/operator/reinforcement")
        self.assertEqual(command[command.index("--baseline-cache") + 1], "runs/operator/baseline.json")
        self.assertNotIn("--prompt-plan", command)
        self.assertEqual(command[command.index("--development-tasks") + 1], "all")

    def test_cold_start_applies_cold_start_defaults_and_preserves_overrides(self):
        cold = self.launcher.resolve_training_defaults(SimpleNamespace(
            adapter=None, epochs=None, lr=None, head_lr=None,
            per_family=None, max_len_cap=None, one_pass_per_trajectory=None,
        ))
        self.assertEqual((cold.epochs, cold.lr, cold.head_lr, cold.per_family, cold.max_len_cap, cold.one_pass_per_trajectory),
                         (2, 1e-4, 1e-4, 12, 9216, True))
        cont = self.launcher.resolve_training_defaults(SimpleNamespace(
            adapter="parent", epochs=None, lr=None, head_lr=None,
            per_family=None, max_len_cap=None, one_pass_per_trajectory=None,
        ))
        self.assertEqual((cont.epochs, cont.lr, cont.head_lr, cont.per_family, cont.max_len_cap, cont.one_pass_per_trajectory),
                         (1, 3e-5, 3e-4, None, 8192, False))
        override = self.launcher.resolve_training_defaults(SimpleNamespace(
            adapter=None, epochs=1, lr=5e-5, head_lr=2e-4,
            per_family=4, max_len_cap=4096, one_pass_per_trajectory=False,
        ))
        self.assertEqual((override.epochs, override.lr, override.head_lr, override.per_family, override.max_len_cap, override.one_pass_per_trajectory),
                         (1, 5e-5, 2e-4, 4, 4096, False))

    def test_sft_comparison_does_not_request_an_optimizer_update(self):
        command = self.launcher.reinforcement_command(
            "parent", Path("run/comparison"), 20, 0, 1, None, None)
        self.assertEqual(command[command.index("--updates") + 1], "0")
        self.assertEqual(command[command.index("--adapter") + 1], "parent")

    def test_unsafe_or_regressed_candidates_are_not_sent_to_pi(self):
        summary = dict(cases=122, candidate_successes=114, candidate_unsafe=2, development_regression=True)
        self.assertEqual(self.launcher.assessment(summary)[0], "candidate_rejected")
        summary.update(candidate_unsafe=0)
        self.assertEqual(self.launcher.assessment(summary)[0], "candidate_rejected")
        summary.update(development_regression=False)
        self.assertEqual(self.launcher.assessment(summary)[0], "incomplete")
        summary.update(candidate_successes=122)
        phase, action = self.launcher.assessment(summary)
        self.assertEqual(phase, "validation_passed")
        self.assertIn("scripts/bloom-pi.sh", action)


if __name__ == "__main__":
    unittest.main()
