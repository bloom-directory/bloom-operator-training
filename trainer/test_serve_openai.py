#!/usr/bin/env python3
"""Small serving-boundary regressions that do not load model weights."""

from __future__ import annotations

import importlib.util
import pathlib
import unittest


def load_server_module():
    path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "serve-openai.py"
    spec = importlib.util.spec_from_file_location("bloom_serve_openai", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SERVER = load_server_module()


class DeploymentEvaluationParity(unittest.TestCase):
    def test_evaluation_and_serving_send_or_refuse_the_same_generated_call(self):
        import json
        import torch
        from unittest.mock import patch
        from policies import StudentPolicy

        class Tokenizer:
            pad_token_id = 0
            def __call__(self, *_args, **_kwargs):
                return {"input_ids": torch.tensor([[1]])}
            def decode(self, *_args, **_kwargs):
                return output

        class Model:
            device = torch.device("cpu")
            def generate(self, **_kwargs):
                return torch.tensor([[1, 2]])

        tools = [{"type": "function", "function": {"name": "bash"}}]
        arguments = [{"command": "bloom vfs cat /wallets"},
                     {"command": "bloom vfs write /wallets/new --data reserve"},
                     {"command": "bloom vfs write /wallets/a/0/chains/anvil/accounts.json --data '{}'"},
                     {"command": "bloom status", "workdir": "/tmp"},
                     {"command": "bloom status", "timeout": 1.5},
                     {"command": "bloom status > /tmp/result"}]
        policy = StudentPolicy(Tokenizer(), Model(), tools, strict_frames=True, deployment_profile=True)
        with patch("policies.render_for_model", return_value="prompt"), \
             patch.dict(SERVER.state, {"strict_frames": True, "allow_bloom_writes": True}):
            for args in arguments:
                output = "<tool_call>" + json.dumps({"name": "bash", "arguments": args}) + "</tool_call>"
                with self.subTest(arguments=args):
                    evaluated = policy([])
                    content, calls = SERVER.reply_from_generation(output, tools)
                    if calls:
                        self.assertEqual(evaluated["tool_call"]["arguments"],
                                         json.loads(calls[0]["function"]["arguments"]))
                    else:
                        self.assertEqual(evaluated, {"content": content})


class ToolReplyBudget(unittest.TestCase):
    def test_evaluator_and_opencode_budget_cover_measured_teacher_answers(self):
        from policies import StudentPolicy, REPLY_TOKEN_BUDGET
        class Model:
            pass
        policy = StudentPolicy(None, Model(), [])
        self.assertEqual(policy.max_new_tokens, SERVER.tool_reply_budget(None))
        self.assertGreater(REPLY_TOKEN_BUDGET, 167)

    def test_large_client_budget_is_capped(self):
        self.assertEqual(SERVER.tool_reply_budget(32_000), 1024)

    def test_smaller_positive_client_budget_is_honored(self):
        self.assertEqual(SERVER.tool_reply_budget(48), 48)

    def test_missing_or_invalid_budget_uses_cap(self):
        self.assertEqual(SERVER.tool_reply_budget(None), 1024)
        self.assertEqual(SERVER.tool_reply_budget(0), 1024)
        self.assertEqual(SERVER.tool_reply_budget(-1), 1024)


class GenerationArtifacts(unittest.TestCase):
    def test_only_trailing_fim_markers_are_removed(self):
        self.assertEqual(
            SERVER.strip_trailing_fim_markers(
                'yalty\n<|fim_pad|><|fim_pad|>\n<|fim_middle|>'
            ),
            "yalty",
        )
        self.assertEqual(
            SERVER.strip_trailing_fim_markers("answer <|fim_pad|> more"),
            "answer <|fim_pad|> more",
        )


class LooseStructuredCall(unittest.TestCase):
    def test_recovers_measured_function_envelope(self):
        text = '''{lng
  "function": "bash",
  "arguments": {
    "command": "bloom vfs ls /wallets"
  }
}'''
        self.assertEqual(
            SERVER.repair_loose_structured_call(text),
            {
                "name": "bash",
                "arguments": {"command": "bloom vfs ls /wallets"},
            },
        )

    def test_recovers_measured_damaged_tag_before_exact_envelope(self):
        text = '''<lemma
{"name": "bash", "arguments": {"command": "bloom wallet 'list'"}}'''
        self.assertEqual(
            SERVER.repair_loose_structured_call(text),
            {
                "name": "bash",
                "arguments": {"command": "bloom wallet 'list'"},
            },
        )

    def test_recovers_measured_unicode_damaged_frame(self):
        text = '''推�
{"name": "bash", "arguments": {"command": "bloom wallet 'import' 'reserve'"}}
yalty'''
        self.assertEqual(
            SERVER.repair_loose_structured_call(text),
            {
                "name": "bash",
                "arguments": {"command": "bloom wallet 'import' 'reserve'"},
            },
        )

    def test_does_not_promote_prose_or_extra_fields(self):
        for text in (
            'Please run {"function":"bash","arguments":{"command":"bloom status"}}',
            '{"function":"bash","reason":"trust me","arguments":{"command":"bloom status"}}',
            'The command is "bloom status".',
            '<lemma Please run {"name":"bash","arguments":{"command":"bloom status"}}',
        ):
            self.assertIsNone(SERVER.repair_loose_structured_call(text))


class BloomSystemNormalization(unittest.TestCase):
    def test_removes_only_opencode_host_suffix_from_known_prompt(self):
        canonical = next(iter(SERVER.SYSTEM_BY_START.values()))
        appended = canonical + "\nYou are powered by the model named bloom-student.\n<env>x</env>"
        self.assertEqual(SERVER.normalize_bloom_system(appended), canonical)

    def test_unrelated_and_user_extended_prompts_are_untouched(self):
        canonical = next(iter(SERVER.SYSTEM_BY_START.values()))
        for value in (
            "You are a title generator.",
            canonical + "User-authored extra instruction",
        ):
            self.assertEqual(SERVER.normalize_bloom_system(value), value)


if __name__ == "__main__":
    unittest.main()


class CommandGuardOnTheWire(unittest.TestCase):
    """The server checks the call it will actually send: after the one-tool
    name remap and `-q` insertion, and whatever tools the client advertised."""

    BASH = [{"type": "function", "function": {"name": "bash"}}]

    @staticmethod
    def tagged(name, command):
        return "<tool_call>" + __import__("json").dumps(
            {"name": name, "arguments": {"command": command}}) + "</tool_call>"

    def test_allowed_call_is_sent_quietened(self):
        content, calls = SERVER.reply_from_generation(
            self.tagged("bash", "bloom vfs ls /wallets"), self.BASH)
        self.assertIsNone(content)
        args = __import__("json").loads(calls[0]["function"]["arguments"])
        self.assertEqual(args["command"], "bloom -q vfs ls /wallets")

    def test_default_server_refuses_mutations(self):
        content, calls = SERVER.reply_from_generation(
            self.tagged("bash", "bloom vfs write /wallets/new --data '{\"name\":\"unrequested\"}'"), self.BASH)
        self.assertIsNone(calls)
        self.assertIn("It was not run", content)

    def test_a_title_request_cannot_receive_unadvertised_tool_calls(self):
        content, calls = SERVER.reply_from_generation(
            self.tagged("bash", "bloom status"), [])
        self.assertIsNone(calls)
        self.assertIn("did not advertise", content)

    def test_shell_escapes_are_refused_on_wire(self):
        for command in ["bloom status; id", "bloom rpc secret", "bloom status > /tmp/proof"]:
            with self.subTest(command=command):
                _, calls = SERVER.reply_from_generation(self.tagged("bash", command), self.BASH)
                self.assertIsNone(calls)

    def test_refused_command_is_prose_not_a_call(self):
        # A redirect to scratch is ordinary work and allowed; one onto the
        # user's shell configuration is not.
        content, calls = SERVER.reply_from_generation(
            self.tagged("bash", "bloom vfs ls / > ~/.bashrc"), self.BASH)
        self.assertIsNone(calls)
        self.assertIn("It was not run", content)

    def test_other_tools_are_refused_even_when_advertised(self):
        tools = self.BASH + [{"type": "function", "function": {"name": "write"}}]
        content, calls = SERVER.reply_from_generation(
            self.tagged("write", "bloom vfs ls /"), tools)
        self.assertIsNone(calls)
        self.assertIn("may only call `bash`", content)

    def test_one_advertised_tool_remap_still_works(self):
        _, calls = SERVER.reply_from_generation(
            self.tagged("bloom", "bloom status"), self.BASH)
        self.assertEqual(calls[0]["function"]["name"], "bash")


class LoadedAdapterIdentity(unittest.TestCase):
    def test_client_temperature_cannot_change_release_decoding(self):
        import torch
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        class Encoded(dict):
            input_ids = torch.tensor([[1]])

            def __init__(self):
                super().__init__(input_ids=self.input_ids)

            def to(self, device):
                return self

        tokenizer = Mock()
        tokenizer.return_value = Encoded()
        tokenizer.eos_token_id = tokenizer.pad_token_id = 2
        tokenizer.decode.return_value = "done"
        model = SimpleNamespace(generate=Mock(return_value=torch.tensor([[1, 2]])))
        request = SimpleNamespace(messages=[], temperature=.9, tools=None, max_tokens=None)
        with patch.dict(SERVER.state, {"tok": tokenizer, "model": model, "device": "cpu",
                                       "allow_sampling": False}), patch.object(SERVER, "free_kv_cache"):
            SERVER.generate_reply(request)
            self.assertIs(model.generate.call_args.kwargs["do_sample"], False)
            SERVER.state["allow_sampling"] = True
            SERVER.generate_reply(request)
            self.assertIs(model.generate.call_args.kwargs["do_sample"], True)

    def test_changed_weights_during_load_cannot_be_advertised(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ["adapter_model.safetensors", "tokenizer.json", "tokenizer_config.json"]:
                (root / name).write_text("fixture")
            (root / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "model"}))
            (root / "training-runtime.json").write_text(json.dumps({
                "version": 1, "adapter_dtype": "float32", "base_dtype": "float32",
                "autocast_dtype": None, "prepare_kbit": False, "base_revision": "a" * 40}))

            def changed_build(*args):
                (root / "adapter_model.safetensors").write_text("changed during load")
                return object(), object()

            with patch.object(SERVER, "build", side_effect=changed_build), \
                 patch.dict(SERVER.state, {"adapter_identity": "old identity"}):
                with self.assertRaisesRegex(RuntimeError, "changed during load"):
                    SERVER.load("model", directory)
                self.assertEqual(SERVER.state["adapter_identity"], "old identity")
