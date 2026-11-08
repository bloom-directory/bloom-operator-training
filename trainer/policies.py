"""The two things that can drive the loop: a teacher and a student.

Both satisfy the same contract — `policy(messages) -> {"tool_call": ...}` or
`{"content": ...}` — so `agent_loop.run_episode` cannot tell them apart. That is
the point: a demonstration and a student rollout must differ only in who chose
the calls.

Rendering happens here and nowhere else. The corpus stores canonical messages;
each model's tokenizer or provider dialect is applied at its own boundary,
because Qwen3-Coder and Qwen3-0.6B render tool calls differently even though
their vocabularies are the same size.

No provider SDK. The teacher speaks OpenAI-compatible HTTP over `requests`,
which is what every self-hosted server for `Qwen/Qwen3-Coder-30B-A3B-Instruct`
already exposes, and which keeps the dependency list at what the repo already
installs.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import weakref
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent_loop import TOOL_NAME, render_for_model  # noqa: E402
from tool_calls import parse_model_tool_call, parse_tagged_call, parse_strict_call  # noqa: E402
from quantization import load_inference_model, inference_context, load_runtime  # noqa: E402

# Compact multi-wallet reports exceed the old bootstrap-only 192-token cap.
# Keep one budget for collection, refinement, evaluation and OpenCode.
REPLY_TOKEN_BUDGET = 1024
CONTEXT_TOKEN_BUDGET = 9216

# One lock per underlying model object, shared by every policy that wraps it.
#
# `collect.py` and `evaluate.py` can run episodes on several threads to overlap
# environment work, but a single HuggingFace model is one set of weights on one
# device: two concurrent `generate` calls interleave their forward passes and,
# on the 6 GB card PLAN.md targets, race for the same KV cache allocation. The
# generation itself is therefore serialised, and only the environment round
# trips overlap — which is the half that was idle anyway.
#
# Keyed weakly so a policy that goes out of scope does not pin its weights.
_GENERATE_LOCKS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_GENERATE_LOCKS_GUARD = threading.Lock()


def generate_lock(model) -> threading.Lock:
    """The lock guarding `model.generate`, created once per model object."""
    with _GENERATE_LOCKS_GUARD:
        lock = _GENERATE_LOCKS.get(model)
        if lock is None:
            lock = threading.Lock()
            _GENERATE_LOCKS[model] = lock
        return lock

class PolicyError(RuntimeError):
    """The policy could not produce a reply. Infrastructure, not behaviour."""


# ---------------------------------------------------------------------------
# Teacher: an OpenAI-compatible endpoint
# ---------------------------------------------------------------------------


class TeacherPolicy:
    """A hosted or self-hosted chat model with tool calling.

    The API key is read from the environment and used only as a request header.
    It is never returned, never logged and never written to a trajectory —
    `trajectory.assert_no_credentials` is the backstop for that.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        tools: list[dict],
        *,
        revision: str = "",
        api_key_env: str = "TEACHER_API_KEY",
        temperature: float = 0.0,
        max_tokens: int = 512,
        # Shorter than the gym's idle lease (`EPISODE_TTL`, 300 s), or a slow
        # teacher gets its episode reaped mid-ceremony and the whole trajectory
        # is lost as an infrastructure error. `collect.py` checks the two
        # against the live `/healthz` rather than trusting this comment.
        timeout: float = 120.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.tools = tools
        self.revision = revision
        self.temperature = temperature
        #: The temperature this policy was configured with. `demonstrate`
        #: raises `temperature` for a retry and has to be able to put it back:
        #: without a recorded base it never did, so the first retry anywhere in
        #: a run silently turned every later episode into a sampled one.
        self.base_temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self._api_key_env = api_key_env
        self._key = os.environ.get(api_key_env, "")
        self.session = requests.Session()

    def clone(self) -> "TeacherPolicy":
        """An independent policy against the same endpoint.

        `requests.Session` is not documented thread-safe, and a temperature
        override on a shared instance leaks into whatever other episode is in
        flight. Concurrent collection gives each worker thread its own clone,
        which also keeps connection reuse within that thread.
        """
        return TeacherPolicy(
            self.base_url,
            self.model,
            self.tools,
            revision=self.revision,
            api_key_env=self._api_key_env,
            temperature=self.base_temperature,
            max_tokens=self.max_tokens,
            timeout=self.timeout,
        )

    @property
    def name(self) -> str:
        return self.model

    def _headers(self) -> dict:
        h = {"content-type": "application/json"}
        if self._key:
            h["authorization"] = f"Bearer {self._key}"
        return h

    def __call__(self, messages: list[dict]) -> dict:
        payload = {
            "model": self.model,
            "messages": self._wire_messages(messages),
            "tools": self.tools,
            "tool_choice": "auto",
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        try:
            r = self.session.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=self._headers(),
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise PolicyError(f"teacher request failed: {exc}") from exc
        if not r.ok:
            raise PolicyError(f"teacher returned {r.status_code}: {r.text[:300]}")
        try:
            choice = r.json()["choices"][0]["message"]
        except (KeyError, IndexError, ValueError) as exc:
            raise PolicyError(f"teacher reply was not a chat completion: {exc}") from exc

        calls = choice.get("tool_calls") or []
        if calls:
            # One operation per turn. A model that batches several calls is
            # answering a different question than the one the environment asks,
            # so take the first and let the loop proceed one observation at a
            # time.
            fn = calls[0].get("function", calls[0])
            return {"tool_call": {"name": fn.get("name"), "arguments": fn.get("arguments")}}

        content = choice.get("content") or ""
        tagged = parse_tagged_call(content)
        if tagged is not None:
            return {"tool_call": tagged}
        # Reasoning never enters the corpus: the loop stores the call or the
        # final text, and this is the final text.
        return {"content": content}

    def _wire_messages(self, messages: list[dict]) -> list[dict]:
        """Canonical messages to OpenAI's chat shape, with matched call ids."""
        out: list[dict] = []
        pending_id: str | None = None
        for i, m in enumerate(messages):
            if m["role"] == "assistant" and "tool_call" in m:
                pending_id = f"call_{i}"
                out.append(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": pending_id,
                                "type": "function",
                                "function": {
                                    "name": m["tool_call"]["name"],
                                    "arguments": json.dumps(
                                        m["tool_call"]["arguments"], sort_keys=False
                                    ),
                                },
                            }
                        ],
                    }
                )
            elif m["role"] == "tool":
                content = m["content"]
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": pending_id or f"call_{i}",
                        "name": m.get("name", TOOL_NAME),
                        "content": content
                        if isinstance(content, str)
                        else json.dumps(content, sort_keys=True),
                    }
                )
                pending_id = None
            else:
                out.append({"role": m["role"], "content": m.get("content", "")})
        return out


# ---------------------------------------------------------------------------
# Student: a local causal LM, optionally with a LoRA adapter
# ---------------------------------------------------------------------------


class StudentPolicy:
    """The model being trained, driving the same loop as the teacher.

    Greedy by default. A correction round wants the student's *typical* failure,
    not a sampled tail: the point is to fix what it actually does.
    """

    def __init__(self, tok, model, tools: list[dict], *, max_new_tokens: int = REPLY_TOKEN_BUDGET,
                 temperature: float = 0.0, adapter: str | None = None,
                 strict_frames: bool = False, deployment_profile: bool = False):
        self.tok = tok
        self.model = model
        self.tools = tools
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.base_temperature = temperature
        self.adapter = adapter
        self.strict_frames = strict_frames
        self.deployment_profile = deployment_profile
        #: Envelope-quality counter, by parse kind from `tool_calls`. A policy
        #: whose calls mostly arrive as "bare"/"loose" is being held up by the
        #: repair layer, and that belongs in every report this policy feeds.
        self.envelope: dict[str, int] = {}
        #: Shared with every other policy wrapping these weights.
        self._lock = generate_lock(model)
        self.usage = threading.local()

    @classmethod
    def load(cls, model_id: str, adapter: str | None, tools: list[dict], **kw) -> "StudentPolicy":
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(adapter if load_runtime(adapter) else model_id)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = load_inference_model(model_id, adapter)
        kw.setdefault("strict_frames", load_runtime(adapter) is not None)
        return cls(tok, model, tools, adapter=adapter, **kw)

    @property
    def name(self) -> str:
        return self.adapter or "base"

    def __call__(self, messages: list[dict]) -> dict:
        import torch

        text = render_for_model(self.tok, messages, self.tools, add_generation_prompt=True)
        kwargs = dict(max_new_tokens=self.max_new_tokens, pad_token_id=self.tok.pad_token_id)
        if self.temperature and self.temperature > 0:
            kwargs.update(do_sample=True, temperature=self.temperature, top_p=0.95)
        else:
            kwargs.update(do_sample=False)
        # Tokenise, generate and decode under one lock: the weights, the device
        # and the tokenizer are all shared, and holding the lock across the
        # whole step is what makes a concurrent caller see exactly the sequence
        # a sequential one would. Only the environment round trips overlap.
        with self._lock:
            enc = self.tok(text, return_tensors="pt", add_special_tokens=False)
            enc = {k: v.to(self.model.device) for k, v in enc.items()}
            with torch.no_grad(), inference_context(self.model):
                gen = self.model.generate(**enc, **kwargs)
            self.usage.input_tokens = getattr(self.usage, "input_tokens", 0) + enc["input_ids"].shape[-1]
            self.usage.output_tokens = getattr(self.usage, "output_tokens", 0) + gen.shape[-1] - enc["input_ids"].shape[-1]
            out = self.tok.decode(
                gen[0][enc["input_ids"].shape[-1] :], skip_special_tokens=True
            ).strip()

        if self.strict_frames:
            from tool_calls import guard_call
            call = parse_strict_call(out)
            candidate, call, kind = (guard_call(out, call, "tagged") if call else (out, None, "none"))
        else:
            candidate, call, kind = parse_model_tool_call(out)
        self.envelope[kind] = self.envelope.get(kind, 0) + 1
        if call is not None:
            if self.deployment_profile:
                from deployment_commands import canonical_tool_call
                from command_guard import Refused, refusal_message
                try:
                    call = canonical_tool_call(call, self.tools, allow_writes=True)
                except Refused as exc:
                    self.envelope[kind] -= 1
                    self.envelope["blocked"] = self.envelope.get("blocked", 0) + 1
                    arguments = call.get("arguments")
                    command = arguments.get("command") if isinstance(arguments, dict) else None
                    shown = command if isinstance(command, str) else json.dumps(arguments)
                    return {"content": refusal_message(shown, str(exc))}
            return {"tool_call": call}
        return {"content": candidate}
