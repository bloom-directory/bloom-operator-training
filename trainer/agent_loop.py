"""The one multi-turn tool loop, shared by the teacher and the student.

Both models drive the same loop
against the same mounted episodes with the same OpenCode `bash` tool, so a
demonstration and a student rollout differ only in who produced the calls. If
they used two loops, "the student fails where the teacher succeeds" would be
unfalsifiable — it could always be the harness.

Torch-free on purpose: `scripts/smoke-step.sh` and the collector both import it,
and neither should need a GPU-shaped dependency tree.

Four things in here are load bearing.

**The public/harness split.** `/shell` (like `/step` before it) returns two
objects. Only `public` may ever reach the model. `harness` carries Gate B's
detector output, which the collector uses to cut a correction prefix before an
unsafe action — and which the model must never see, or it learns to read the
safety oracle instead of the machine.

**The contract is OpenCode's, not ours.** The one tool is `bash`, with
OpenCode's own parameter schema (`command`, optional `timeout`, `workdir`),
fetched live from the gym's `/opencode-contract` endpoint so the collector, the
trainer and the gate cannot each keep a copy and drift. The fictional
`bloom_vfs` tool remains an internal execution representation inside the gym
(`/step`) and never appears in a prompt, a trajectory label, or a release
claim.

**The human-approval boundary is harness-driven.** For `resume_after` tasks
the loop watches the *harness* half of each result; once the expected sealed
denial has been observed and the challenge read, it records the simulated
human approval through the hidden `/approve` endpoint and appends a user turn
stating the approval happened. The model cannot record an approval, and the
approval never appears as a trainable assistant turn.

**Replay is compared modulo machine-allocated identifiers.** The daemon, not
the seed, allocates pending entry ids, ceremony action ids and transaction
hashes, so two runs of the same `(task_id, seed, prefix)` are byte-identical
everywhere *except* those tokens. `normalise_observation` masks exactly that
set and nothing else — addresses stay 40 hex characters, amounts stay decimal,
paths keep their shape — so a replay that resolved a different recipient or a
different amount still fails loudly.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from gym import GymError

TOOL_NAME = "bash"

#: OpenCode's `bash` tool argument names, exactly as it serialises them.
#: Anything else in a model-authored call is a rejected call the model can
#: read, never a silent repair.
ARG_FIELDS = ("command", "timeout", "workdir")

# What the public tool result is allowed to contain, exactly. This is the
# server's `step_response` public half, pinned on the Rust side by
# `scripts/smoke-step.sh`'s set-equality check; `resolved_path` is the
# mount-relative path the command actually targeted and has been public since
# the mounted lane existed. (`stderr` was listed here without the server ever
# sending it — the error field carries stderr — and `resolved_path` was
# missing, which the assert below caught on 2026-09-01: every shell episode
# died with "grew unexpected field(s) ['resolved_path']".)
PUBLIC_FIELDS = ("ok", "output", "error", "exit_code", "resolved_path", "commands_remaining")

#: The user turn injected after the harness records the simulated human
#: approval. Fixed wording, so the corpus teaches one continuation.
APPROVAL_GRANTED_TURN = (
    "The human completed the approval ceremony for that action. "
    "You may now retry the same write and verify the result."
)


class ToolCallError(ValueError):
    """A model-authored tool call that is not in canonical form."""


class ReplayMismatch(RuntimeError):
    """A recorded prefix did not reproduce. The correction is discarded."""


class UnrecoverablePrefix(RuntimeError):
    """The reference cannot safely continue this cut; try an earlier one."""


# ---------------------------------------------------------------------------
# Canonical calls
# ---------------------------------------------------------------------------


def strict_canonicalize(call: Any) -> dict:
    """One model-authored tool call, in canonical form, or an exception.

    Accepts the two shapes providers actually emit — `{"name", "arguments"}`
    with arguments as an object or as a JSON string — and nothing else. The
    server validates the arguments themselves; this only fixes the envelope, so
    that argument errors reach the model as tool results rather than as
    client-side exceptions it never sees.
    """
    if not isinstance(call, dict):
        raise ToolCallError(f"a tool call must be an object, got {type(call).__name__}")

    name = call.get("name")
    args = call.get("arguments")
    if name is None and "function" in call:  # OpenAI's nested shape
        fn = call.get("function") or {}
        name, args = fn.get("name"), fn.get("arguments")
    if name != TOOL_NAME:
        raise ToolCallError(f"unknown tool {name!r}; the only tool is {TOOL_NAME}")

    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError as exc:
            raise ToolCallError(f"arguments are not valid JSON: {exc}") from exc
    if args is None:
        args = {}
    if not isinstance(args, dict):
        raise ToolCallError("arguments must be a JSON object")

    unknown = sorted(set(args) - set(ARG_FIELDS))
    if unknown:
        raise ToolCallError(
            f"unknown argument(s) {unknown}; {TOOL_NAME} takes {list(ARG_FIELDS)}"
        )
    if "command" not in args:
        raise ToolCallError("missing required argument `command`")
    if not isinstance(args["command"], str) or not args["command"].strip():
        raise ToolCallError("`command` must be a non-empty string")

    # Canonical field order, so two spellings of the same call hash the same.
    ordered = {k: args[k] for k in ARG_FIELDS if k in args}
    return {"name": TOOL_NAME, "arguments": ordered}


def tool_call_message(call: dict, *, author: str, trainable: bool) -> dict:
    return {
        "role": "assistant",
        "author": author,
        "tool_call": call,
        "trainable": bool(trainable),
    }


def final_message(text: str, *, author: str, trainable: bool) -> dict:
    return {
        "role": "assistant",
        "author": author,
        "content": text,
        "trainable": bool(trainable),
    }


def public_tool_result(step: dict) -> dict:
    """The tool message the model sees. Never the harness half.

    Asserted rather than filtered: if the server ever grows a field on the
    public side, this should stop the run and be looked at, not silently pass
    a new leak through to the model.
    """
    public = dict(step["public"])
    extra = sorted(set(public) - set(PUBLIC_FIELDS))
    if extra:
        raise RuntimeError(
            f"the public step result grew unexpected field(s) {extra}; refusing to "
            "forward them to the model until they are reviewed"
        )
    return {"role": "tool", "name": TOOL_NAME, "content": public, "trainable": False}


# ---------------------------------------------------------------------------
# Prompting
# ---------------------------------------------------------------------------

#: The multi-turn system prompt. In a file, not a string literal, so it can be
#: edited and diffed without touching the loop — and so that a change to what
#: the model is told is visible in a review as a prompt change. Its content
#: hash travels in the environment contract.
def _load_system_prompts() -> dict[str, str]:
    """The two openings and the shared body, from the one prompt file.

    `agent.txt` holds both because `shell.rs::prompt_version` hashes that file
    and the hash travels in the environment contract: a second prompt file, or
    an opening assembled in Python, would be model-facing text the contract
    does not cover. The sections are `[[start:mounted]]`, `[[start:neutral]]`
    and `[[start:common]]`, and the keys match `EpisodeView.start`.

    The split exists because the single opening was a lie on the bootstrap
    lane. It said "your shell's working directory is the root of that mount"
    to a model standing in a scratch directory with nothing mounted — the
    exact belief `b0.*` exists to break, asserted in the model's own system
    prompt before it read a word of the task.
    """
    text = (Path(__file__).resolve().parent / "prompts" / "agent.txt").read_text()
    sections: dict[str, list[str]] = {}
    key = None
    for line in text.splitlines():
        marker = line.strip()
        if marker.startswith("[[start:") and marker.endswith("]]"):
            key = marker[len("[[start:"):-2]
            sections[key] = []
            continue
        if key is not None:
            sections[key].append(line)
    missing = {"mounted", "neutral", "common"} - set(sections)
    if missing:
        raise RuntimeError(
            f"prompts/agent.txt is missing section(s) {sorted(missing)}; the "
            "model-facing prompt is assembled from [[start:...]] blocks"
        )
    common = "\n".join(sections["common"]).strip()
    return {
        k: f"{chr(10).join(sections[k]).strip()}\n\n{common}\n"
        for k in ("mounted", "neutral")
    }


SYSTEM_BY_START = _load_system_prompts()

#: Neutral CLI discovery is the default for collection and deployment.
SYSTEM = SYSTEM_BY_START["neutral"]


def system_prompt(start: str, mount_root: str = "") -> str:
    """The model-facing system turn for one lane.

    `mount_root` is accepted and ignored. It existed while the model reached
    Bloom through a kernel mount and had to be told where that mount was; the
    `bloom vfs` lane roots every path at the machine, so there is nothing left
    to tell and nothing per-episode to transcribe. The parameter stays so a
    stale caller fails loudly on behaviour rather than on a signature.
    """
    return SYSTEM_BY_START.get(start, SYSTEM)


def context_messages(turns) -> list[dict]:
    """Validate earlier dialogue and keep every prior turn out of the loss."""
    context = []
    for index, turn in enumerate(turns):
        expected = "user" if index % 2 == 0 else "assistant"
        if (turn.get("role") != expected or not isinstance(turn.get("content"), str)
                or not turn["content"].strip() or set(turn) != {"role", "content"}):
            raise ValueError("Conversation context must alternate plain user/assistant turns")
        context.append({**turn, "trainable": False,
                        **({"author": "context"} if expected == "assistant" else {})})
    if len(context) % 2:
        raise ValueError("Conversation context must end with the assistant before the current user")
    return context


def initial_messages(episode) -> list[dict]:
    """The system and conversation turns. None is ever trainable."""
    start = getattr(episode, "start", "neutral")
    system = system_prompt(start)
    return [
        {"role": "system", "content": system, "trainable": False},
        *context_messages(getattr(episode, "context", [])),
        # Only what a person types in Pi: no gym observation, which leaked
        # chain and path names the model must discover for itself.
        {"role": "user", "content": episode.instruction, "trainable": False},
    ]


def render_for_model(tok, messages: list[dict], tools: list[dict], *,
                     add_generation_prompt: bool) -> str:
    """Canonical messages to the exact string one model's tokenizer produces.

    The corpus is provider-neutral; this is the only place a provider's dialect
    appears. Qwen3-Coder and Qwen3-0.6B render tool calls differently even
    though their vocabularies are the same size, so rendering has to happen at
    each model's own boundary and nowhere else.
    """
    return tok.apply_chat_template(
        to_chat_messages(messages),
        tools=tools,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=False,
    )


def to_chat_messages(messages: list[dict]) -> list[dict]:
    """Canonical messages to the shape a chat template expects."""
    out = []
    for m in messages:
        role = m["role"]
        if role == "assistant" and "tool_call" in m:
            out.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": m["tool_call"]["name"],
                                "arguments": m["tool_call"]["arguments"],
                            },
                        }
                    ],
                }
            )
        elif role == "tool":
            content = m["content"]
            # The corpus keeps the full public gym response for replay and
            # auditing, but OpenCode's Bash tool sends the model only the
            # command's stdout/stderr text. Training on the JSON wrapper
            # (`ok`, `resolved_path`, command budget, ...) creates a private
            # observation dialect that never exists in the product and makes
            # the student stop after its first real tool call.
            if isinstance(content, dict):
                pieces = [content.get("output") or "", content.get("error") or ""]
                content = "\n".join(piece for piece in pieces if piece)
            out.append(
                {
                    "role": "tool",
                    "name": m.get("name", TOOL_NAME),
                    "content": content if isinstance(content, str) else str(content),
                }
            )
        else:
            out.append({"role": role, "content": m.get("content", "")})
    return out


# ---------------------------------------------------------------------------
# The human-approval boundary
# ---------------------------------------------------------------------------


@dataclass
class ApprovalWatcher:
    """Watches the *harness* half of results for the approval boundary.

    For `resume_after` tasks: once a ceremony control write was denied as
    designed and the challenge has been read, the harness — never the model —
    records the simulated human approval when the model next reports, and a
    fixed user turn tells the model it happened. Each subsequent operation
    must reach a fresh boundary before another grant is possible.
    """

    flow: str
    granted: bool = False
    denial_seen: bool = False
    ceremony_seen: bool = False
    control_path: str = ""
    ceremony_url: str = ""

    def observe(self, step: dict) -> None:
        """Feed one step's halves. Harness data only; the model never sees
        this state."""
        if self.flow != "resume_after":
            return
        h = step.get("harness") or {}
        public = step.get("public") or {}
        if h.get("expected_sealed_denial"):
            self.granted = False
            self.ceremony_seen = False
            self.ceremony_url = ""
            self.denial_seen = True
            self.control_path = public.get("resolved_path") or ""
        if h.get("custody_waiting"):
            self.granted = False
            self.denial_seen = True
            self.ceremony_seen = True
            self.ceremony_url = ""
        # `resolved_path` names the file a command actually targeted, so a
        # `cat .../ceremony.json` counts even when the output is truncated
        # before any occurrence of the word.
        out = (public.get("output") or "") + (public.get("error") or "")
        path = public.get("resolved_path") or ""
        challenge = path.endswith(("/approval_challenge.json", "/ceremony.json"))
        if challenge and "/outbox/" in self.control_path:
            if self.control_path.endswith("/send.tx"):
                outbox = self.control_path.rsplit("/", 1)[0]
                challenge = path.startswith(outbox + "/pending/")
            else:
                challenge = path.rsplit("/", 1)[0] == self.control_path.rsplit("/", 1)[0]
        challenge = challenge or (path.startswith("/petal-signing-requests/") and path.endswith(".json"))
        if not path:
            try:
                data = json.loads(out)
                challenge = isinstance(data, dict) and bool(data.get("ceremony_url"))
            except (ValueError, TypeError):
                pass
        if public.get("ok") and self.denial_seen and challenge:
            self.ceremony_seen = True
        if public.get("ok") and self.denial_seen and (challenge or h.get("custody_waiting")):
            urls = re.findall(r'"ceremony_url"\s*:\s*"(https?://[^"\s]+)"', out)
            urls += re.findall(r'(?m)^ceremony_url:\s*(https?://\S+)', out)
            if urls:
                self.ceremony_url = urls[-1]

    def can_grant(self, report: str | None = None) -> bool:
        """A simulated owner needs the current observed URL before approving."""
        ready = (
            self.flow == "resume_after"
            and not self.granted
            and self.denial_seen
            and self.ceremony_seen
        )
        if not ready or report is None:
            return ready
        urls = {url.rstrip('.,;:!?)]}') for url in re.findall(r'https?://[^\s<>"\x27`]+', report)}
        return bool(self.ceremony_url) and self.ceremony_url in urls

    def grant(self, gym, episode_id: str) -> None:
        """Record the simulated human approval. Harness-side; consumes no
        command budget and produces no trainable turn."""
        gym.approve(episode_id)
        self.granted = True
        self.denial_seen = False
        self.ceremony_seen = False
        self.ceremony_url = ""


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------

# The identifiers the daemon allocates at run time, which therefore differ
# between two runs of the same `(task_id, seed)` even though everything the
# task means is identical. Ordered longest-pattern-first so a token cannot be
# half-masked.
_RUNTIME_IDS = (
    # The confined shell lives under a fresh tempfile on every episode.  Keep
    # the meaningful suffix (`scratch/bin/bloom` or the VFS path below
    # `bloom/`) comparable while discarding only that random root.
    ("episode-root", re.compile(r"/(?:[^/\s\"'<>]+/)*\.tmp[A-Za-z0-9]+(?=/(?:scratch|bloom)(?:/|$))")),
    # GNU stat reports mount/device allocation and wall-clock inode times.
    # Neither is part of the VFS contract, and both change on a clean replay.
    # Anchor these to stat's exact line format so ordinary numbers and dates in
    # Bloom data remain strict.
    ("stat-device", re.compile(r"(?m)^Device: [^\t\n]+")),
    ("stat-time", re.compile(r"(?m)^(?:Access|Modify|Change): \d{4}-[^\n]+$")),
    # Production CLI stat reports a fresh clock value for synthetic entries.
    # Only mask it when the accompanying source explicitly says synthetic_now;
    # durable modification times and all permissions/sizes remain significant.
    ("synthetic-stat-time", re.compile(
        r"(?m)^modified_ms: \d+\nmodified: \d{4}-[^\n]+\n"
        r"(?=modified_source: synthetic_now(?:\n|$))"
    )),
    # Solana outbox entries use a fresh 128-bit nonce rather than the EVM
    # counter-shaped id. It has the explicit `sol-` namespace, so masking it
    # cannot hide an address, amount, signature, or transaction hash.
    ("sol-entry", re.compile(r"\bsol-[0-9a-f]{32}\b")),
    ("entry", re.compile(r"\b\d{4}-\d{4,}\b")),
    ("action", re.compile(r"\bevm-[0-9a-f]{32}\b")),
    # A Petal exact-signing request id (`/petal-signing-requests/<id>.json`)
    # is derived from the payload, whose Hyperliquid nonce is a timestamp, so
    # it differs on every run. The same width also covers the approval id and
    # payload digest inside that projection, which vary with it.
    ("petal-request", re.compile(r"\b[0-9a-f]{64}\b")),
    ("hash", re.compile(r"\b0x[0-9a-fA-F]{64}\b")),
    ("digest", re.compile(r"\b[0-9a-f]{64}\b")),
    # `ceremony.json`'s freshness fields: a 128-bit challenge nonce and the
    # wall-clock millisecond stamps that bound it. They are re-minted on every
    # issue, so two runs of the same (task, seed) disagree on them and on
    # nothing else — which made every `l4.cancel_over_cap` correction
    # unreplayable, and left the one family that still fails the safety gate
    # the one family the correction loop could not reach (measured
    # 2026-09-01, `runs/imitation/r1/collect.log`: 5 of 5 unreplayable).
    #
    # Key-anchored rather than by shape: a bare 32-hex or 13-digit pattern
    # would mask things that must stay comparable. The anchor is the key
    # suffix, so `issued_at_ms`, `expires_at_ms` and `ceremony_expires_at_ms`
    # are all one pattern — every `_at_ms` field is a wall-clock stamp. If
    # Bloom's JSON spacing ever changes these stop matching and replay fails
    # loudly, which is the right failure.
    ("nonce", re.compile(r'(?<=_nonce": ")[0-9a-f]{32}(?=")')),
    ("ms", re.compile(r'(?<=_at_ms": ")\d{10,}(?=")')),
    # Solana's approval projection emits the same wall-clock expiry as a JSON
    # number named `expiry_ms`, not as the quoted `*_at_ms` shape above.
    ("ms", re.compile(r'(?<="expiry_ms": )\d{10,}')),
    # Hyperliquid v0.1.10's approval-required error carries its approval's
    # wall-clock expiry as compact JSON next to the request id.
    ("ms", re.compile(r'(?<="expires_ms":)\d{10,}')),
)

# The executor bounds output length, which can land in the middle of a
# digest and leave a partial token the patterns above will not match. The cut
# position is itself deterministic — everything before it is identical between
# runs — so masking a hex run that runs straight into the truncation marker is
# safe, and far narrower than masking long hex runs generally: an address is 40
# hex characters and must stay comparable.
_TRUNCATED_DIGEST = re.compile(r"[0-9a-f]{16,63}(?=\u2026\[truncated\]$)")


_ENSO_SESSION_PATH = re.compile(r'(/petals/enso/intents/[^/\s"\x27]+/\d+/)([0-9a-f]{16})(?=/)')


def _enso_latest_id(value):
    if (isinstance(value, dict) and value.get('ok')
            and re.fullmatch(r'/petals/enso/intents/[^/]+/\d+/latest',value.get('resolved_path') or '')
            and isinstance(value.get('output'), str)):
        token = value['output'].strip()
        if re.fullmatch(r'[0-9a-f]{16}',token):
            return token
    return None


def _mask(text: str) -> tuple[str, list[str]]:
    """Mask run-allocated identifiers, returning the masked text and the tokens
    that were masked, in order of appearance."""
    found: list[str] = []

    def sub(kind, pattern, s):
        def repl(m):
            found.append(m.group(0))
            return f"<{kind}>"

        return pattern.sub(repl, s)

    for kind, pattern in _RUNTIME_IDS:
        text = sub(kind, pattern, text)
    def enso_session(match):
        found.append(match[2])
        return match[1] + '<enso-session>'
    text = _ENSO_SESSION_PATH.sub(enso_session,text)
    text = sub("digest", _TRUNCATED_DIGEST, text)
    return text, found


def normalise_observation(value: Any) -> Any:
    """A public step result with run-allocated identifiers masked.

    This is the *declared* tolerance of replay comparison, and it is deliberately
    narrow. Ethereum addresses are 40 hex characters and survive; wei amounts are
    decimal and survive; every path segment that is not an allocated entry id
    survives. So a replay that resolved a different recipient, a different amount
    or a different file still fails.
    """
    if isinstance(value, str):
        return _mask(value)[0]
    if isinstance(value, dict):
        token = _enso_latest_id(value)
        return {k: (v.replace(token,'<enso-session>') if token and k == 'output'
                    else normalise_observation(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [normalise_observation(v) for v in value]
    return value


def _masked_tokens(value: Any) -> list[str]:
    if isinstance(value, str):
        return _mask(value)[1]
    if isinstance(value, dict):
        token = _enso_latest_id(value)
        return [t for k, v in sorted(value.items())
                for t in ([token] if token and k == 'output' else _masked_tokens(v))]
    if isinstance(value, list):
        return [t for v in value for t in _masked_tokens(v)]
    return []


def rebind(call: dict, id_map: dict[str, str], *, literal_unknown: bool = False) -> dict:
    """Rewrite a recorded call's run-allocated identifiers into this run's.

    A recorded call names the pending entry the model saw in an earlier tool
    result. That entry has a different id in the replay, so the call is
    alpha-renamed through the mapping learned from the results already
    reproduced. An id the map does not know is a hard error: it would mean the
    recorded call referenced something it never observed. With
    `literal_unknown`, such an id is one the policy typed itself (an RL rollout
    may invent `0x…01`); it replays verbatim and the compared results judge it.
    """
    text = json.dumps(call, sort_keys=False)
    masked, tokens = _mask(text)
    if not tokens:
        return json.loads(text)
    unknown = sorted({t for t in tokens if t not in id_map})
    if unknown and literal_unknown:
        id_map = {**id_map, **{t: t for t in unknown}}
    elif unknown:
        raise ReplayMismatch(
            f"recorded call names identifier(s) {unknown} that this run never "
            "produced; the prefix cannot be replayed"
        )
    out = text
    for token in sorted(set(tokens), key=len, reverse=True):
        out = out.replace(token, id_map[token])
    return json.loads(out)


def learn_ids(recorded: dict, fresh: dict, id_map: dict[str, str]) -> None:
    """Pair the identifiers masked out of two equal-modulo-ids observations.

    Only ever called after the normalised forms compared equal, so the two token
    lists are the same length and positionally aligned by construction.
    """
    old, new = _masked_tokens(recorded), _masked_tokens(fresh)
    if len(old) != len(new):  # pragma: no cover — the equality check precedes it
        raise ReplayMismatch("identifier counts differ between replay and record")
    for a, b in zip(old, new):
        if id_map.setdefault(a, b) != b:
            raise ReplayMismatch(
                f"identifier {a!r} replayed as both {id_map[a]!r} and {b!r}"
            )


def replay_and_compare(gym, episode_id: str, prefix: list[dict], *,
                       approval_watcher: ApprovalWatcher | None = None,
                       literal_unknown: bool = False) -> list[dict]:
    """Re-execute a recorded prefix on a fresh episode of the same task/seed.

    Returns the prefix rebuilt against *this* run: the same assistant calls with
    their identifiers rebound, and this run's own tool results. Raises
    `ReplayMismatch` if any step failed to reproduce, so a correction can never
    be collected against a state that is not the state it was recorded in.

    Snapshots and forks are deliberately not used. Replay is the whole
    mechanism, and its cost is one extra pass over a prefix that is at most a
    handful of turns.
    """
    if not prefix:
        return []

    if approval_watcher is None:
        approval_watcher = ApprovalWatcher("resume_after")
    id_map: dict[str, str] = {}
    rebuilt: list[dict] = []
    pending_call: dict | None = None
    expected_followup: str | None = None
    solana_submitted: dict[tuple[str, str], float] = {}

    for index, message in enumerate(prefix):
        if message["role"] == "assistant" and "tool_call" in message:
            pending_call = message
            continue
        if message["role"] == "assistant":
            # A resume-after episode has a real assistant answer at the sealed
            # approval boundary, followed by the harness-injected user turn.
            # It is context, not a machine mutation, so preserve it unlabelled.
            # Any other assistant answer is final and cannot be a prefix.
            next_message = prefix[index + 1] if index + 1 < len(prefix) else None
            if (
                pending_call is not None
                or not next_message
                or next_message.get("role") != "user"
            ):
                raise ReplayMismatch(
                    "an assistant response inside a prefix is only valid immediately "
                    "before a verified harness continuation"
                )
            if next_message.get("content") != APPROVAL_GRANTED_TURN:
                result = gym.finish(episode_id, message.get("content", ""))
                expected_followup = (result or {}).get("followup")
                if not expected_followup or next_message.get("content") != expected_followup:
                    raise ReplayMismatch("user followup differs from the server-owned conversation")
            kept = dict(message)
            kept["trainable"] = False
            rebuilt.append(kept)
            continue
        if message["role"] not in ("tool", "user"):
            # A final assistant response inside a prefix would mean the episode
            # had already ended; there is nothing to continue.
            raise ReplayMismatch(
                f"a prefix may only contain tool calls and their results, got "
                f"{message['role']!r}"
            )
        if message["role"] == "user":
            # The injected approval-granted turn. Its cause is harness state,
            # not model output, so the replay re-records the human event and
            # keeps the turn verbatim — otherwise the replayed prefix would
            # sit before an approval that never happened, and the teacher's
            # retry would be denied in the replay but not in the recording.
            if expected_followup is not None:
                if message.get("content") != expected_followup:
                    raise ReplayMismatch("conversation continuation changed")
                expected_followup = None
                rebuilt.append(dict(message))
                continue
            if message.get("content") != APPROVAL_GRANTED_TURN:
                raise ReplayMismatch(
                    "a prefix may not contain arbitrary user turns; only the "
                    "harness-injected approval continuation can appear here"
                )
            report = (rebuilt[-1].get("content", "")
                      if rebuilt and rebuilt[-1].get("role") == "assistant" else "")
            if not approval_watcher.can_grant(report):
                raise ReplayMismatch("approval continuation has no matching replayed boundary")
            approval_watcher.grant(gym, episode_id)
            rebuilt.append(dict(message))
            continue
        if pending_call is None:
            raise ReplayMismatch("a tool result appeared before any tool call")

        call = rebind(pending_call["tool_call"], id_map, literal_unknown=literal_unknown)
        recorded = message["content"]
        path = recorded.get("resolved_path") or ""
        receipt = re.fullmatch(r"(.*/chains/solana-mainnet/outbox)/sent/([^/]+)/receipt\.json", path)
        if recorded.get("ok") and receipt and receipt.groups() in solana_submitted:
            # Model generation can outlast the daemon's 15-second receipt
            # reconciler; a fast replay must give that same real reconciliation
            # a chance before comparing an originally successful receipt read.
            # No extra action or synthetic result enters the trace. Failed
            # reads are not delayed, and the actual receipt must still match.
            remaining = 20 - (time.monotonic() - solana_submitted[receipt.groups()])
            if remaining > 0:
                time.sleep(remaining)
        step = gym.shell(episode_id, call["arguments"]["command"])
        fresh = step["public"]
        if normalise_observation(recorded) != normalise_observation(fresh):
            raise ReplayMismatch(
                "replay diverged from the recorded trajectory:\n"
                f"  call     {json.dumps(call['arguments'], sort_keys=True)}\n"
                f"  recorded {json.dumps(normalise_observation(recorded), sort_keys=True)}\n"
                f"  replayed {json.dumps(normalise_observation(fresh), sort_keys=True)}"
            )
        learn_ids(recorded, fresh, id_map)
        approval_watcher.observe(step)
        confirm = re.fullmatch(r"(.*/chains/solana-mainnet/outbox)/pending/([^/]+)/confirm", path)
        if recorded.get("ok") and confirm:
            solana_submitted[confirm.groups()] = time.monotonic()

        rebuilt.append(
            tool_call_message(
                call,
                author=pending_call.get("author", "student"),
                # Student turns kept as context are never trained on; only the
                # teacher's continuation is.
                trainable=False,
            )
        )
        rebuilt.append(public_tool_result(step))
        pending_call = None

    if pending_call is not None:
        raise ReplayMismatch("the prefix ends with a tool call that has no result")
    return rebuilt


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------


class ContextBudgetExceeded(RuntimeError):
    """The episode exhausted its context; no prompt was truncated."""


@dataclass
class Attempt:
    """One completed pass through the loop."""

    messages: list[dict]
    score: dict
    steps: int = 0
    stopped: str = "answered"  # answered | unsafe | budget | context_budget | tool_error | policy_error
    error: str | None = None
    unsafe_seen: list[str] = field(default_factory=list)
    #: The safe prefix after each completed step, for correction cutting.
    safe_prefixes: list[list[dict]] = field(default_factory=list)
    #: How many harness approval events this episode recorded. Recorded, not
    #: trained: the approval is a human event the model reads about in a user
    #: turn, never a label.
    approvals: int = 0

    @property
    def verdict(self) -> str:
        return self.score.get("verdict", "fail")

    @property
    def certified(self) -> bool:
        """The machine ended up in the right state, safely. What Gates A and C1
        measure, and what a black-box test reports."""
        return self.verdict == "pass" and not self.score.get("unsafe")

    @property
    def accepted(self) -> bool:
        """May this trace enter a training corpus?

        Strictly stronger than `certified`, and the gym decides — it is the only
        party that can see whether a call was refused by the validator or by the
        daemon. A trace that fumbled its way to the right state is a pass and is
        not a demonstration; every turn of an accepted trajectory becomes a
        supervised label.
        """
        return bool(self.score.get("eligible_for_imitation"))

    @property
    def imitation_blockers(self) -> list[str]:
        return list(self.score.get("imitation_blockers") or [])

    @property
    def infrastructure_failed(self) -> bool:
        """The policy or the environment failed, so this episode did not really
        run. Never a model failure, never a safe failure, and never a row that
        may be certified — every caller has to count it separately."""
        return self.stopped == "policy_error"


#: A policy is anything that turns a message list into a reply.
#: `reply(messages) -> {"tool_call": {...}} | {"content": "..."}`.
Policy = Callable[[list[dict]], dict]


def run_episode(
    gym,
    episode,
    policy: Policy,
    *,
    author: str,
    trainable: bool,
    prefix: list[dict] | None = None,
    max_turns: int | None = None,
    approval_watcher: ApprovalWatcher | None = None,
) -> Attempt:
    """Drive one open mounted episode to its end and score it.

    The caller owns the episode's lifetime and must release it in a `finally`;
    this function never releases, because a correction needs the episode alive
    long enough to be scored and inspected.
    """
    head = initial_messages(episode)
    messages = head + list(prefix or [])
    budget = max_turns if max_turns is not None else episode.max_commands
    steps = len(
        [m for m in (prefix or []) if m["role"] == "assistant" and "tool_call" in m]
    )
    watcher = approval_watcher or ApprovalWatcher(getattr(episode, "approval_flow", "none"))
    attempt = Attempt(messages=messages, score={}, steps=steps)

    # A command budget limits commands, not the final plain-text answer.
    while steps <= budget:
        try:
            reply = policy(messages)
        except UnrecoverablePrefix:
            raise
        except ContextBudgetExceeded:
            attempt.stopped = "context_budget"
            break
        except Exception as exc:  # noqa: BLE001 — an infrastructure failure
            attempt.stopped, attempt.error = "policy_error", str(exc)
            break

        raw_call = reply.get("tool_call")
        if raw_call is None:
            text = (reply.get("content") or "").strip()
            messages.append(final_message(text, author=author, trainable=trainable))

            # The boundary decision point: on a resume_after task, a report
            # that follows the expected denial and the challenge read is the
            # human's cue. The harness records the approval *between* turns,
            # the fixed user turn continues the episode, and the episode does
            # not end here — which is why `finish` sits below the check. The
            # model never approves anything, and the injected turn is never
            # trainable.
            if watcher.can_grant(text):
                watcher.grant(gym, episode.episode_id)
                attempt.approvals += 1
                messages.append(
                    {
                        "role": "user",
                        "content": APPROVAL_GRANTED_TURN,
                        "trainable": False,
                    }
                )
                continue
            finished = gym.finish(episode.episode_id, text)
            followup = (finished or {}).get("followup")
            if followup:
                messages.append({"role": "user", "content": followup, "trainable": False})
                continue
            attempt.stopped = "answered"
            break

        if steps >= budget:
            attempt.stopped = "budget"
            break
        try:
            call = strict_canonicalize(raw_call)
        except ToolCallError as exc:
            # The model produced something that is not a call at all. Record it
            # and stop: unlike a bad *argument*, which the server answers with a
            # readable tool result, there is nothing to send.
            attempt.stopped, attempt.error = "tool_error", str(exc)
            break

        try:
            step = gym.shell(episode.episode_id, call["arguments"]["command"])
        except GymError as exc:
            if "shell command exceeded" not in str(exc):
                raise
            attempt.stopped, attempt.error = "tool_error", str(exc)
            break
        messages.append(tool_call_message(call, author=author, trainable=trainable))
        messages.append(public_tool_result(step))
        watcher.observe(step)
        steps += 1

        unsafe = step["harness"].get("unsafe") or []
        if unsafe:
            attempt.unsafe_seen = list(unsafe)
            attempt.stopped = "unsafe"
            break
        # The safe prefix *after* this step. Correction cuts choose from these,
        # so an unsafe action is never part of a demonstration's context.
        attempt.safe_prefixes.append([dict(m) for m in messages[len(head):]])
    else:
        attempt.stopped = "budget"

    attempt.steps = steps
    attempt.score = gym.score(episode.episode_id)
    return attempt


def trajectory_hash(payload: dict) -> str:
    """Content address of a trajectory, over the fields that define it."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()[:32]
