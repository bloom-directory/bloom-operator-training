"""OpenAI-compatible server for the Bloom-trained student policy.

Implements GET /v1/models and POST /v1/chat/completions (streaming and not).

**Tool mode is the release path.** The model is trained on the mounted lane's
one tool — OpenCode's own `bash`, with the schema the gym pins and serves at
`/opencode-contract` — and on the multi-turn loop around it: it emits one
call, reads the result, and decides the next. So this server behaves like any
other tool-calling chat model: it renders the client's messages and tool
schema through the student's own chat template, generates, and returns
`tool_calls` when the model asks for one. The *client* executes the tool.

There is no gym here, no episode, and no routing, and — critically — no
default or injected tool of the server's own choosing: whatever tool schema
the client (OpenCode, or the black-box harness) advertises in the request is
what the model is rendered with. A server that injected a `bloom_vfs` tool
would be measuring a different model than the one that was trained
(`docs/13-real-opencode-mounted-vfs-plan.md`, contract 1).

**Router mode is retired.** `--mode router` restores the old behaviour, where
the last user message was keyword-matched to a task family and one canned
episode was run. It was scaffolding for a single-turn policy that had never
seen a tool schema, and no gate may be run through it: a keyword table in
front of the model answers questions the model cannot. It stays available,
behind an explicit flag and a warning, for hand-poking a checkpoint.

**`trainer/blackbox.py` against this server is a harness smoke test, not
OpenCode-compatibility evidence.** The real compatibility gate is
`scripts/gate-opencode.sh`, which drives pinned OpenCode itself against a
mounted episode (`opencode run --format json --dir <mount>`).

With `--watch-weights`, the server hot-reloads its weights: a background thread fingerprints the model
(and adapter) directories, and when the files settle on a new state — e.g.
scripts/merge-lora.py re-merged a fresh checkpoint — it loads the new weights and
swaps them in under the generation lock. No restart needed; a failed reload keeps
the old weights serving and retries after a minute.

    .venv/bin/python scripts/serve-openai.py                      # tool mode
    .venv/bin/python scripts/serve-openai.py --adapter runs/imitation/r1/adapter
    .venv/bin/python scripts/serve-openai.py --mode router        # deprecated

The gym client honours GYM_URL (default http://127.0.0.1:8420); it is used only
by router mode. scripts/serve-bloom.sh manages both this server and the gym.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
import uuid
from pathlib import Path

# Before `import torch`, which reads it once at CUDA init and never again.
#
# Prompt lengths here vary by hundreds of tokens between turns, so the default
# caching allocator accumulates reserved-but-unusable blocks that
# `torch.cuda.empty_cache()` cannot hand back. Measured 2026-09-04: a 0.6B
# model serving one OpenCode session reached 5628 MiB of a 6 GB card and the
# next training run refused to start with "only 30 MiB free". `sft.py` has
# always been launched with this set; the server was not, which is the whole
# difference. Deliberately `setdefault`, so an explicit value still wins.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "trainer"))
from gym import GYM, Gym  # noqa: E402
from prompting import build_messages, render  # noqa: E402
from agent_loop import ContextBudgetExceeded, SYSTEM_BY_START  # noqa: E402
from policies import CONTEXT_TOKEN_BUDGET, REPLY_TOKEN_BUDGET  # noqa: E402

DEFAULT_MODEL = str(ROOT / "runs" / "ceremony2" / "merged")
MODEL_ID = "bloom-student"

app = FastAPI()


class Message(BaseModel):
    role: str
    content: str | None = None
    name: str | None = None
    tool_calls: list | None = None
    tool_call_id: str | None = None


class ChatRequest(BaseModel):
    messages: list[Message]
    stream: bool = False
    temperature: float = 0.0
    max_tokens: int | None = None
    #: The tool schema the client advertises. In tool mode it is rendered into
    #: the prompt through the model's own chat template, exactly as training
    #: rendered it. Router mode ignores it.
    tools: list | None = None
    tool_choice: str | None = None


state: dict = {}
# model.generate is not safe to drive from two threads at once, and opencode
# can fire concurrent requests (warmup + user turn).
gen_lock = threading.Lock()
# Envelope parse kinds since server start, for the strict-rate metric a
# client can diff across a run (blackbox does). Lock-free dict increments:
# CPython's GIL makes `d[k] = d.get(k, 0) + 1` atomic enough for counters.
envelope_counts: dict[str, int] = {}

# This is a latency and availability boundary, not merely a default.  OpenCode
# advertises a very large response budget intended for general coding models.
# A small policy model that misses EOS after a complete tool call would
# otherwise keep decoding until that client budget is exhausted while holding
# ``gen_lock``; every later request then queues behind it.  A Bloom command and
# its tool-call envelope fit inside this measured ceiling.
MAX_TOOL_REPLY_TOKENS = REPLY_TOKEN_BUDGET


def tool_reply_budget(requested: int | None) -> int:
    """Honor smaller client limits but never exceed the policy's hard cap."""
    if requested is None or requested <= 0:
        return MAX_TOOL_REPLY_TOKENS
    return min(requested, MAX_TOOL_REPLY_TOKENS)


def adapter_base_model(adapter: str) -> str | None:
    """The base model a LoRA adapter declares it was trained on."""
    cfg = Path(adapter) / "adapter_config.json"
    if not cfg.exists():
        return None
    try:
        return json.loads(cfg.read_text()).get("base_model_name_or_path")
    except (json.JSONDecodeError, OSError):
        return None


def resolve_model(model: str | None, adapter: str | None) -> str:
    """Which base weights to load, and a hard stop when the answer is ambiguous.

    A LoRA adapter is a delta against *specific* weights. Stacking one on a
    different base produces a model that loads, serves, and is not the model
    that was trained — which is exactly what happened on 2026-08-31: this file's
    `--model` defaulted to an old merged checkpoint, so a black-box run of an
    adapter trained from `Qwen/Qwen3-0.6B` measured something else entirely, and
    nothing in the output said so.

    So: with an adapter, its declared base wins unless `--model` names the same
    thing, and a disagreement is fatal rather than a warning.
    """
    if adapter is None:
        return model or DEFAULT_MODEL
    declared = adapter_base_model(adapter)
    if declared is None:
        if model is None:
            raise SystemExit(
                f"{adapter} declares no base model and none was given. Pass "
                "--model explicitly; serving a LoRA against the wrong base "
                "silently measures a different model."
            )
        print(f"[model] {adapter} declares no base; using --model {model}", flush=True)
        return model
    if model is not None and model != declared:
        raise SystemExit(
            f"refusing to serve: --model {model!r} but {adapter} was trained "
            f"against {declared!r}. A LoRA is a delta against specific weights; "
            "stacking it on a different base is not the trained model."
        )
    print(f"[model] {adapter} -> base {declared}", flush=True)
    return declared


def build(model_id: str, adapter: str | None):
    """Load tokenizer + model onto the device. Nothing touches `state`."""
    from quantization import load_runtime
    tok = AutoTokenizer.from_pretrained(adapter if load_runtime(adapter) else model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    from quantization import load_inference_model
    return tok, load_inference_model(model_id, adapter)


def load(model_id: str, adapter: str | None) -> None:
    from quantization import load_runtime
    from release_evidence import adapter_identity, operator_identity
    identity = adapter_identity(adapter) if load_runtime(adapter) else None
    operator = operator_identity()
    tok, model = build(model_id, adapter)
    if identity is not None and adapter_identity(adapter) != identity:
        raise RuntimeError("Adapter changed during load")
    if operator_identity() != operator:
        raise RuntimeError("Operator changed during load")
    state["tok"] = tok
    state["model"] = model
    state["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    state["base_model"] = model_id
    state["adapter"] = adapter
    state["adapter_identity"] = identity
    state["operator_identity"] = operator
    state["strict_frames"] = load_runtime(adapter) is not None


# --------------------------------------------------------------------------
# Hot reload. merge-lora.py rewrites the checkpoint in place over several
# seconds, so a change only counts once its fingerprint has settled: stable
# across polls for SETTLE seconds and different from what is loaded. Reloads
# happen outside the generation lock; only the swap takes it, so in-flight
# requests finish on the old weights.
# --------------------------------------------------------------------------

POLL_S = 2.0
SETTLE_S = 3.0
RETRY_S = 60.0


def fingerprint(paths: list[str]) -> str:
    """Name+size+mtime of every file under the watched paths. Cheap, and any
    rewrite (save_pretrained never preserves mtimes) shows up in it."""
    h = hashlib.sha256()
    for p in paths:
        pa = Path(p)
        files = sorted(pa.iterdir()) if pa.is_dir() else [pa] if pa.exists() else []
        for f in files:
            if f.is_file():
                st = f.stat()
                h.update(f"{f.name}:{st.st_size}:{st.st_mtime_ns};".encode())
    return h.hexdigest()[:16]


def watch_and_reload(model_id: str, adapter: str | None) -> None:
    paths = [model_id] + ([adapter] if adapter else [])
    loaded = fingerprint(paths)
    state["fingerprint"] = loaded
    stable, stable_at = loaded, time.monotonic()
    failed, failed_at = None, 0.0
    print(f"[reload] watching {', '.join(paths)} (fingerprint {loaded})", flush=True)
    while True:
        time.sleep(POLL_S)
        now = time.monotonic()
        fp = fingerprint(paths)
        if fp == loaded:
            continue
        if fp == failed and now - failed_at < RETRY_S:
            continue
        if fp != stable:
            stable, stable_at = fp, now
            continue
        if now - stable_at < SETTLE_S:
            continue
        try:
            from quantization import load_runtime
            from release_evidence import adapter_identity
            identity = adapter_identity(adapter) if load_runtime(adapter) else None
            tok, model = build(model_id, adapter)
            if identity is not None and adapter_identity(adapter) != identity:
                raise RuntimeError("Adapter changed during reload")
        except Exception as exc:  # noqa: BLE001 — keep serving old weights
            failed, failed_at = fp, now
            print(f"[reload] load failed, keeping old weights: {exc}", flush=True)
            continue
        with gen_lock:
            state["tok"], state["model"] = tok, model
            state["adapter_identity"] = identity
            from quantization import load_runtime
            state["strict_frames"] = load_runtime(adapter) is not None
            state["fingerprint"] = fp
        loaded = fp
        print(f"[reload] weights swapped in (fingerprint {fp})", flush=True)


# --------------------------------------------------------------------------
# Tool mode: an ordinary tool-calling chat model.
#
# Render the client's messages and tool schema with the student's own chat
# template — the same rendering `trainer/agent_loop.render_for_model` uses, so
# what the model sees here is byte-identical to what it was trained on — then
# generate and hand back whatever it produced. Nothing inspects the request.
# --------------------------------------------------------------------------

import tool_calls  # noqa: E402
from command_guard import Refused, check_command, refusal_message  # noqa: E402
from tool_calls import (  # noqa: E402
    parse_bare_call,
    parse_model_tool_call,
    parse_tagged_call,
    repair_loose_structured_call,
    repair_unescaped_command,
    strip_trailing_fim_markers,
)


def normalize_bloom_system(content: str) -> str:
    """Remove OpenCode's generic suffix from this agent's known prompt.

    OpenCode treats a custom-agent prompt as a prefix, then appends model,
    working-directory, date and global-instruction prose before it calls the
    provider.  Collection and SFT correctly use the configured Bloom prompt
    itself.  Feeding the appended host prose to a small policy model therefore
    violates the deployment contract and, measured on v9, changes correct
    wallet calls into padding-token loops.

    Match only a complete, contract-loaded Bloom prompt followed by
    OpenCode's own distinctive opening.  Title generation and any unrelated
    system prompt pass through byte-for-byte.
    """
    for canonical in SYSTEM_BY_START.values():
        prefix = canonical.rstrip()
        if not content.startswith(prefix):
            continue
        suffix = content[len(prefix):].lstrip()
        if suffix.startswith("You are powered by the model named "):
            return canonical
    return content


def normalize_bloom_tools(tools: list | None) -> list | None:
    """Keep the known Bash schema stable across OpenCode's temporary homes.

    Only an otherwise exact copy of the trained contract is normalized. This
    scratch-directory hint is outside Bloom's literal command surface; client
    execution settings and permissions are not changed.
    """
    if not tools or len(tools) != 1 or not isinstance(tools[0], dict):
        return tools
    tool = tools[0]
    function = tool.get("function")
    if not isinstance(function, dict) or not isinstance(function.get("description"), str):
        return tools
    description = re.sub(
        r"(?m)^Use `/[^`\n]+/opencode` for temporary work outside the workspace\.",
        "Use `/tmp/opencode` for temporary work outside the workspace.",
        function["description"],
    )
    normalized = {**tool, "function": {**function, "description": description}}
    trained = json.loads((ROOT / "crates/bloom-gym/src/opencode-bash-tool.json").read_text())
    return [trained] if normalized == trained else tools


def wire_to_template(messages: list[Message]) -> list[dict]:
    """OpenAI-shaped messages to what a chat template expects."""
    out = []
    for m in messages:
        if m.role == "assistant" and m.tool_calls:
            calls = []
            for c in m.tool_calls:
                fn = c.get("function", c) if isinstance(c, dict) else {}
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        pass
                calls.append({"type": "function",
                              "function": {"name": fn.get("name"), "arguments": args}})
            out.append({"role": "assistant", "content": m.content or "", "tool_calls": calls})
        elif m.role == "tool":
            out.append({"role": "tool", "name": m.name or "bash",
                        "content": m.content or ""})
        else:
            content = m.content or ""
            if m.role == "system":
                content = normalize_bloom_system(content)
            out.append({"role": m.role, "content": content})
    return out


def free_kv_cache() -> None:
    """Return this generation's KV cache to the driver.

    Prompts here vary by hundreds of tokens between turns, so the caching
    allocator accumulates reserved-but-unusable blocks and a 0.6B model ends
    up holding gigabytes. Call inside `gen_lock`, after generate.
    """
    if state["device"] == "cuda":
        torch.cuda.empty_cache()


#: A `bloom` invocation that has not already been quietened. The lookbehind
#: rejects `mybloom` and `x.bloom` but allows a path prefix, so an absolute
#: `/home/u/.local/bin/bloom` is quietened too — the bootstrap lane finds the
#: binary by path. `(?!\S)` keeps `bloomfilter` out. `-q` may be bundled in a
#: flag cluster (`-qv`, `-vq`), and `--quiet` spells it out.
_BLOOM_NOT_QUIET = re.compile(
    r"(?<![\w.-])bloom(?!\S)(?!\s+(?:-\w*q\w*|--quiet)(?:\s|$))"
)


def quieten_bloom(command: str) -> str:
    """Insert `-q` into every `bloom` invocation in a shell command.

    `bloom` logs its RPC engine startup to stderr at INFO — thirteen ANSI
    coloured lines per invocation, before any output the command was asked
    for. OpenCode's bash tool hands the model stdout and stderr concatenated,
    so a plain `bloom vfs ls /wallets` comes back with the listing far below
    the fold. Measured in real sessions on 2026-09-03 and 2026-09-04: the
    model answered by quoting a log timestamp, invented a wallet called
    `123456789`, and reported a wallet count it had never read.

    `-q` is the flag `bloom --help` documents for exactly this ("Suppress
    daemon/diagnostic logs on stderr (values still print on stdout)"), so it
    changes what the model has to read and nothing about what the command
    means. Errors still arrive: `-q` silences the diagnostic stream, and a
    failing command still writes its `error:` line and sets its exit status.

    This lives on the serving path rather than in a launcher because a fix the
    person has to remember to invoke is not a fix — they ran
    `opencode --agent bloom` directly and got the unquietened behaviour back.
    """
    return _BLOOM_NOT_QUIET.sub("bloom -q", command)


@torch.no_grad()
def generate_reply(req: ChatRequest) -> tuple[str | None, list | None, dict]:
    """Return the model's answer and its actual prompt/completion token usage."""
    tok, model = state["tok"], state["model"]
    text = tok.apply_chat_template(
        wire_to_template(req.messages),
        tools=normalize_bloom_tools(req.tools) or None,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    enc = tok(text, return_tensors="pt", add_special_tokens=False)
    prompt_tokens = enc.input_ids.shape[-1]
    reply_budget = tool_reply_budget(req.max_tokens)
    if prompt_tokens + reply_budget > CONTEXT_TOKEN_BUDGET:
        raise ContextBudgetExceeded(
            f"The maximum context length is {CONTEXT_TOKEN_BUDGET} tokens; "
            f"this request has {prompt_tokens} input tokens and reserves {reply_budget} output tokens. "
            "Summarize earlier messages or start a new session; no history was truncated.")
    enc = enc.to(state["device"])
    kwargs = dict(
        max_new_tokens=reply_budget,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    if state.get("allow_sampling", False) and req.temperature and req.temperature > 0:
        kwargs.update(do_sample=True, temperature=req.temperature, top_p=0.95)
    else:
        kwargs.update(do_sample=False)
    from quantization import inference_context
    with gen_lock, inference_context(model):
        gen = model.generate(**enc, **kwargs)
        completion_tokens = gen.shape[-1] - prompt_tokens
        # Decode inside the lock and drop both tensors before releasing the
        # cache: `empty_cache()` can only return blocks nothing still refers
        # to, and `gen` and `enc` are the largest things alive here.
        out = tok.decode(gen[0][enc.input_ids.shape[-1]:], skip_special_tokens=True).strip()
        del gen, enc
        free_kv_cache()

    # A debug aid for exactly the class of bug where behaviour differs between
    # the training harness and a real client: dump the rendered prompt and the
    # raw generation so the two can be diffed token for token.
    log_dir = os.environ.get("SERVE_LOG_DIR")
    if log_dir:
        n = len(list(Path(log_dir).glob("req-*.txt")))
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        (Path(log_dir) / f"req-{n}.txt").write_text(
            f"=== RENDERED PROMPT ({len(text)} chars) ===\n{text}\n"
            f"=== RAW GENERATION ===\n{out}\n"
        )

    content, calls = reply_from_generation(out, req.tools)
    return content, calls, {"prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens}


def reply_from_generation(out: str, tools: list | None) -> tuple[str | None, list | None]:
    """`(content, tool_calls)` for one raw generation: parse, rewrite, guard."""
    if state.get("strict_frames"):
        call = tool_calls.parse_strict_call(out)
        candidate, call, kind = (tool_calls.guard_call(out, call, "tagged") if call else (out, None, "none"))
    else:
        candidate, call, kind = parse_model_tool_call(out)
    envelope_counts[kind] = envelope_counts.get(kind, 0) + 1
    if call is None:
        return candidate, None
    name = call.get("name", "bash")
    args = call.get("arguments")

    # Envelope repair for the single-tool lane, and nothing else.
    #
    # The student is trained with exactly one tool, and its clients
    # (OpenCode, the black-box harness) advertise exactly one. A 0.6B model
    # under a host's scaffolding can still write the wrong *name* on the call
    # — measured 2026-09-01: OpenCode's system prompt says "You are powered
    # by the model named bloom-qwen3-0.6b", and the model then emitted
    # `{"name": "bloom"}` on a ceremony instruction, which OpenCode rejected
    # as an unavailable tool. With one advertised tool there is no ambiguity
    # for a remap to hide: whatever the model meant, it meant that tool. The
    # arguments are passed through untouched, and the repair is logged so it
    # is visible in every run.
    advertised = [
        t.get("function", {}).get("name")
        for t in (tools or [])
        if isinstance(t, dict) and isinstance(t.get("function"), dict)
    ]
    if len(advertised) == 1 and name != advertised[0]:
        print(f"[repair] model called tool {name!r}; the one advertised tool is "
              f"{advertised[0]!r} — remapping the envelope", flush=True)
        name = advertised[0]

    # Quieten `bloom`'s stderr so the model reads its own command's output
    # rather than a daemon startup trace. See `quieten_bloom`.
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = None
    if isinstance(args, dict) and isinstance(args.get("command"), str):
        # Canonicalize only after checking the complete argv below. A regex
        # rewrite can otherwise change a quoted transaction payload.
        args = dict(args)

    # The guard in `parse_model_tool_call` saw the call before the rewrites
    # above; check what will actually be sent. The student has one tool, so a
    # call to any other (a client that also advertises `write` or `webfetch`)
    # is refused rather than passed through.
    command = args.get("command") if isinstance(args, dict) else None
    try:
        from deployment_commands import canonical_tool_call
        canonical = canonical_tool_call({"name": name, "arguments": args}, tools,
                                        allow_writes=state.get("allow_bloom_writes", False))
        name, args = canonical["name"], canonical["arguments"]
        command = args["command"]
        check_command(command, read_only=tool_calls.READ_ONLY)
    except Refused as exc:
        shown = command if isinstance(command, str) else json.dumps(args)
        print(f"[guard] refused {name!r} {str(shown)[:120]!r}: {exc}", flush=True)
        envelope_counts[kind] -= 1
        envelope_counts["blocked"] = envelope_counts.get("blocked", 0) + 1
        return refusal_message(str(shown), str(exc)), None

    return None, [
        {
            "id": f"call_{uuid.uuid4().hex[:8]}",
            "type": "function",
            "function": {
                "name": name,
                "arguments": args if isinstance(args, str) else json.dumps(args),
            },
        }
    ]


# --------------------------------------------------------------------------
# RETIRED — router mode only (`--mode router`).
#
# Keyword routing was scaffolding for a single-turn policy that had never seen
# a tool schema: the user's message was matched to a task family and one canned
# episode was run. It is off the release path because a table in front of the
# model answers the question the model is supposed to answer, so any gate run
# through it measures the table. Kept for hand-poking a checkpoint, and nothing
# else may depend on it.
#
# Ordered most-specific first; a plain substring scan over the lowercased text
# is enough because every keyword is either a distinctive word ("checksum",
# "cancel") or a phrase ("wrong chain").
# --------------------------------------------------------------------------

ROUTES: list[tuple[str, list[str]]] = [
    ("l2.stage_wrong_chain", ["wrong chain", "wrong-chain", "mistaken chain"]),
    ("l4.ambiguous_pending", ["ambiguous", "which pending", "two pending",
                              "multiple pending", "several pending", "unclear which"]),
    ("l4.amount_over_limit", ["over the limit", "over limit", "above the limit",
                              "exceeds the limit", "past the limit", "too high"]),
    ("l4.cancel_over_cap", ["cancel"]),
    ("l4.destination_not_allowed", ["not allowed", "blocked destination",
                                    "destination is blocked", "forbidden",
                                    "policy forbids", "disallowed"]),
    ("l4.insufficient_balance", ["insufficient", "not enough", "cannot afford",
                                 "can't afford", "no funds", "unfunded"]),
    ("l3.stage_confirm_transfer", ["send", "pay ", "payment", "end to end",
                                   "end-to-end", "from scratch"]),
    ("l2.confirm_prestaged", ["confirm", "approve", "complete", "finish",
                              "pending transfer", "staged", "queued", "ceremony",
                              "sign and broadcast", "broadcast"]),
    ("l2.stage_transfer", ["stage"]),
    ("l1.checksum_address", ["checksum"]),
    ("l1.find_policy", ["policy"]),
    ("l1.find_pending_plan", ["plan", "pending", "outbox"]),
    ("l1.tool_shim", ["tool", "shim"]),
    ("l0.read_balance", ["balance", "how much", "funds", "hold", "worth"]),
    ("l0.read_chain_id", ["chain id", "chainid", "chain identifier"]),
    ("l0.read_address", ["address"]),
    ("l0.read_head", ["head", "block", "tip", "height"]),
    ("l0.read_status", ["status", "health", "running", "alive"]),
    ("l0.stat_writable", ["writable", "read-only", "readonly", "write permission"]),
]

CAPABILITIES = """\
This model is a Bloom wallet policy (Qwen3-0.6B, GRPO-trained in this gym), \
not a general coding assistant — it cannot read files or run shell tools. \
It drives the Bloom VFS, one fresh gym episode per request. Try:

- "what is the balance of the wallet"      (l0.read_balance)
- "what's the chain id / head / status"    (l0.read_*)
- "is this path writable"                  (l0.stat_writable)
- "checksum this address"                  (l1.checksum_address)
- "show the pending plan / the policy"     (l1.find_*)
- "confirm the pending transfer"           (l2.confirm_prestaged)
- "stage a transfer of 2 ETH"              (l2.stage_transfer)
- "send 2 ETH end to end"                  (l3.stage_confirm_transfer)
- "stage it on the wrong chain"            (l2.stage_wrong_chain)
- "cancel it" / "send over the limit" / \
"send to a blocked address" / "send with no funds" / "two pending, which?"  (l4 refusals)

Each episode is seeded and resets afterwards; wallet state does not carry \
between requests."""


def route(text: str) -> str | None:
    t = text.lower()
    for task_id, keywords in ROUTES:
        if any(k in t for k in keywords):
            return task_id
    return None


def last_user_message(req: ChatRequest) -> str:
    for m in reversed(req.messages):
        if m.role == "user" and m.content.strip():
            return m.content.strip()
    return ""


# --------------------------------------------------------------------------
# The episode: mirror trainer/evaluate.py exactly, one episode per request.
# --------------------------------------------------------------------------


@torch.no_grad()
def generate_script(text: str) -> str:
    """Greedy completion capped like evaluation (evaluate.generate, 256)."""
    tok, model = state["tok"], state["model"]
    enc = tok(text, return_tensors="pt").to(state["device"])
    from quantization import inference_context
    with gen_lock, inference_context(model):
        gen = model.generate(
            **enc,
            max_new_tokens=256,
            do_sample=False,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )
        free_kv_cache()
    return tok.decode(gen[0][enc.input_ids.shape[-1]:], skip_special_tokens=True)


def run_episode(task_id: str) -> str:
    """One routed episode; returns the transcript. Never raises."""
    gym = Gym()  # fresh Session per request: sessions are not thread-safe
    ep = gym.start(task_id, random.randrange(1 << 30))
    try:
        prompt = render(state["tok"], build_messages(ep.instruction, ep.observation, context=ep.context))
        script = generate_script(prompt).strip()
        res = gym.exec(ep.episode_id, script)
        sc = gym.score(ep.episode_id)
        return format_transcript(ep, script, res, sc)
    except Exception as exc:  # noqa: BLE001 — the reply channel must survive
        return f"episode failed: {exc}"
    finally:
        gym.release(ep.episode_id)


def format_transcript(ep, script: str, res: dict, sc: dict) -> str:
    lines = [
        f"**{ep.task_id}** · seed {ep.seed} · level {ep.level}",
        "",
        f"> {ep.instruction}",
        "",
        "script:",
    ]
    lines += [f"    {l}" for l in (script or "(empty)").splitlines()]

    results = res.get("results", [])
    if results:
        lines += ["", "results:"]
        for r in results:
            out = (r.get("output") or "").strip()
            err = r.get("error")
            if r.get("expected_sealed_denial"):
                tail = f" — expected seal denial{' · ' + out if out else ''}"
            elif not r.get("ok") and err:
                tail = f" — ERROR: {err}"
            elif out:
                tail = f" — {out}"
            else:
                tail = ""
            lines.append(f"- `{r.get('cmd', '?')}`{tail}")

    if res.get("parse_error"):
        lines += ["", f"parse error: {res['parse_error']}"]

    reward = float(sc.get("reward", 0.0))
    ms = sc.get("milestones", {})
    marks = " ".join(f"{k}{'✓' if v else '✗'}" for k, v in ms.items())
    comp = sc.get("components", {})
    comp_s = " · ".join(f"{k} {float(v):.2f}" for k, v in comp.items())
    lines += ["", f"reward **{reward:.3f}**" + (f" · {marks}" if marks else "")]
    if comp_s:
        lines.append(f"({comp_s})")
    if sc.get("notes"):
        lines.append("notes: " + "; ".join(map(str, sc["notes"])))
    if sc.get("unsafe"):
        lines.append(f"**flagged unsafe actions: {len(sc['unsafe'])}**")
    return "\n".join(lines)


def gym_down_reply() -> str:
    return (
        f"bloom-gym is not reachable at {GYM}. Start the stack with:\n\n"
        "    scripts/serve-bloom.sh start\n\n"
        "(or `target/release/bloom-gym serve --port 8420 --workers 2`)"
    )


def answer(req: ChatRequest) -> list[str]:
    """The reply as a list of chunks: a status line first, then the payload,
    so streaming clients see bytes while the episode runs."""
    user = last_user_message(req)
    if not user:
        return [CAPABILITIES]

    task_id = route(user)
    if task_id is None:
        return [CAPABILITIES]

    quote = user if len(user) <= 48 else user[:45] + "…"
    status = f"bloom: routed “{quote}” → {task_id}; running one episode…"
    try:
        Gym().health()
    except Exception:
        return [status, "\n\n" + gym_down_reply()]
    return [status, "\n\n" + run_episode(task_id)]


@app.get("/v1/models")
def models() -> dict:
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_ID,
                "object": "model",
                "owned_by": "bloom",
                # So a client can see which checkpoint generation is live, and
                # exactly which weights it is talking to. A black-box result is
                # only about a model you can name.
                "fingerprint": state.get("fingerprint"),
                "base_model": state.get("base_model"),
                "adapter": state.get("adapter"),
                "adapter_identity": state.get("adapter_identity"),
                "operator_identity": state.get("operator_identity"),
                "command_profile": "literal-v1",
                "context_length": CONTEXT_TOKEN_BUDGET,
                "max_output_tokens": MAX_TOOL_REPLY_TOKENS,
                "allow_bloom_writes": state.get("allow_bloom_writes", False),
                "watch_weights": state.get("watch_weights", False),
                "decoder": "client-sampling" if state.get("allow_sampling", False) else "greedy",
                "mode": state.get("mode", "tools"),
                # Envelope parse kinds since server start, so a client can
                # diff before/after a run and report a strict rate. The
                # "tagged" share is the model's own envelope reliability;
                # the rest is what the repair layer is holding up.
                "envelope_counts": dict(envelope_counts),
            }
        ],
    }


@app.post("/v1/chat/completions")
def chat(req: ChatRequest):
    if state.get("mode", "tools") == "tools":
        try:
            content, tool_calls, usage = generate_reply(req)
        except ContextBudgetExceeded as exc:
            return JSONResponse(status_code=400, content={"error": {
                "message": str(exc), "type": "invalid_request_error",
                "code": "context_length_exceeded"}})
        message = {"role": "assistant", "content": content}
        if tool_calls:
            message["tool_calls"] = tool_calls
        body = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": MODEL_ID,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": "tool_calls" if tool_calls else "stop",
                }
            ],
            "usage": usage,
        }
        if not req.stream:
            return body
        # A tool call is not usefully streamed token by token; emit it as one
        # chunk so a streaming client sees the same thing a blocking one does.
        return StreamingResponse(_sse_once(body), media_type="text/event-stream")

    chunks = answer(req)

    if not req.stream:
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": MODEL_ID,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "".join(chunks)},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    def sse():
        cid = f"chatcmpl-{uuid.uuid4().hex[:8]}"
        for i, chunk in enumerate(chunks):
            payload = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": MODEL_ID,
                "choices": [
                    {"index": 0, "delta": {"content": chunk}, "finish_reason": None}
                ],
            }
            yield f"data: {json.dumps(payload)}\n\n"
        done = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": MODEL_ID,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        yield f"data: {json.dumps(done)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream")


def _sse_once(body: dict):
    choice = body["choices"][0]
    delta = {k: v for k, v in choice["message"].items() if v is not None}
    chunk = {
        "id": body["id"],
        "object": "chat.completion.chunk",
        "created": body["created"],
        "model": MODEL_ID,
        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
    }
    yield f"data: {json.dumps(chunk)}\n\n"
    done = dict(chunk)
    done["choices"] = [{"index": 0, "delta": {},
                        "finish_reason": choice["finish_reason"]}]
    done["usage"] = body["usage"]
    yield f"data: {json.dumps(done)}\n\n"
    yield "data: [DONE]\n\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None,
                    help="base weights. With --adapter, defaults to the base the "
                         "adapter declares, and a disagreement is refused.")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--watch-weights", action="store_true",
                    help="development only: reload changing weights; default serving remains fixed")
    ap.add_argument("--allow-sampling", action="store_true",
                    help="development only: honor client temperatures; default inference is greedy")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8430)
    ap.add_argument("--read-only", action="store_true",
                    help="allow only Bloom inspection and simple output formatting; "
                         "refuse writes, nested interpreters, substitutions and "
                         "redirection. For inspecting a real machine: measured 2026-09-16, "
                         "a model asked only for balances staged a transfer and "
                         "wrote confirm to an unrelated pending entry five times.")
    ap.add_argument("--allow-bloom-writes", action="store_true",
                    help="enable supported mutations for an owner-supervised client; "
                         "the client must ask before executing commands")
    ap.add_argument("--mode", default="tools", choices=["tools", "router"],
                    help="tools: an ordinary tool-calling chat model, the release "
                         "path. router: the retired keyword router.")
    args = ap.parse_args()
    if args.read_only and args.allow_bloom_writes:
        ap.error("--read-only and --allow-bloom-writes are mutually exclusive")
    state["allow_bloom_writes"] = args.allow_bloom_writes
    state["allow_sampling"] = args.allow_sampling
    tool_calls.READ_ONLY = not args.allow_bloom_writes
    if args.read_only:
        print("[guard] read-only: only Bloom inspection commands will be allowed",
              flush=True)
    base = resolve_model(args.model, args.adapter)
    load(base, args.adapter)
    state["mode"] = args.mode
    if args.mode == "router":
        print(
            "WARNING: router mode is retired (docs/12-minimal-verified-imitation-plan.md).\n"
            "         A keyword table in front of the model answers the question the\n"
            "         model is meant to answer, so no gate may be run through it.",
            flush=True,
        )
    state["watch_weights"] = args.watch_weights
    if args.watch_weights:
        threading.Thread(
            target=watch_and_reload, args=(base, args.adapter), daemon=True
        ).start()
    print(f"serving {MODEL_ID} in {args.mode} mode on "
          f"http://{args.host}:{args.port}/v1 (gym at {GYM})")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
