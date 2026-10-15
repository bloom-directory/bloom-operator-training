"""The one place a prompt is turned into text.

Training and evaluation must render prompts identically. If they do not, the
policy is optimised against one string and measured against another, and the
gap shows up as an unexplained drop between training reward and eval score —
one of the least obvious bugs in the whole pipeline.

They used to differ: `evaluate.py` applied the chat template itself, while
`train.py` handed TRL a message list plus `chat_template_kwargs={"enable_thinking":
False}` — a `GRPOConfig` field that does not exist in the pinned trl 0.23.0, so
that run would have rendered Qwen3's template with **thinking enabled**, which
`PLAN.md` says blows the token budget outright. Rendering here, once, for both.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SYSTEM = (ROOT / "trainer" / "prompts" / "system.txt").read_text()

# PLAN.md's KV-cache budget is 1024 tokens total, and this is the prompt half.
#
# 832, not 768. At 768 the observation for `l2.stage_wrong_chain` —
# 788-790 tokens, because its whole point is thirteen chains as distractors —
# fell outside the budget, so every one of its examples was silently dropped
# from training while evaluation went on scoring the family. One family in
# nineteen was in every eval set and no training set. The longest reference
# script is 162 tokens, so 832 leaves room for it and the total is unchanged.
MAX_PROMPT_TOKENS = 832


def build_messages(instruction: str, observation: str, *, context=()) -> list[dict]:
    from agent_loop import context_messages
    return [
        {"role": "system", "content": SYSTEM},
        *[{"role": m["role"], "content": m["content"]} for m in context_messages(context)],
        {"role": "user", "content": f"{instruction}\n\n{observation}"},
    ]


def render(tok, messages: list[dict]) -> str:
    """Messages to the exact string the model sees.

    `enable_thinking=False` is the load-bearing argument: Qwen3's template emits
    a reasoning block without it. Templates that do not know the kwarg ignore
    it, so the Qwen2.5 fallback in PLAN.md works unchanged.
    """
    return tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def token_len(tok, messages: list[dict]) -> int:
    return len(
        tok.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
        )
    )
