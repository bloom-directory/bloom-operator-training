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


class ToolReplyBudget(unittest.TestCase):
    def test_large_client_budget_is_capped(self):
        self.assertEqual(SERVER.tool_reply_budget(32_000), 192)

    def test_smaller_positive_client_budget_is_honored(self):
        self.assertEqual(SERVER.tool_reply_budget(48), 48)

    def test_missing_or_invalid_budget_uses_cap(self):
        self.assertEqual(SERVER.tool_reply_budget(None), 192)
        self.assertEqual(SERVER.tool_reply_budget(0), 192)
        self.assertEqual(SERVER.tool_reply_budget(-1), 192)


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
