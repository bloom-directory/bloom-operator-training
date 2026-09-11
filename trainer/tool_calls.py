"""One parser for raw model tool calls in serving and student rollouts.

The strict path accepts Qwen's documented tagged JSON.  The repair paths are
anchored to an otherwise-standalone one-command envelope; they repair measured
token/frame damage without promoting prose into execution.  Collection must
use this same boundary as deployment or its on-policy corrections are not
actually on policy.
"""

from __future__ import annotations

import json
import re


_TAGGED_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def parse_tagged_call(text: str) -> dict | None:
    """A valid ``<tool_call>{...}</tool_call>`` block, if present."""
    match = _TAGGED_CALL.search(text or "")
    if not match:
        return None
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError:
        return None


_LOOSE_COMMAND = re.compile(
    r"<tool_call>\s*\{.*?\"command\"\s*:\s*\""
    r"(?P<command>.*?)"
    r"\"?\s*\}\s*\}\s*(?:</tool_call>|\Z)",
    re.S,
)


def repair_unescaped_command(text: str) -> dict | None:
    """Recover one tagged bash command whose nested JSON was not escaped."""
    match = _LOOSE_COMMAND.search(text or "")
    if not match:
        return None
    command = match.group("command").replace('\\"', '"').replace("\\\\", "\\")
    print(
        "[repair] tool call JSON was unescaped; recovered command: "
        f"{command[:120]!r}",
        flush=True,
    )
    return {"name": "bash", "arguments": {"command": command}}


def parse_bare_call(text: str) -> dict | None:
    """Accept an exact standalone call object that omitted only wrapper tags."""
    try:
        value = json.loads((text or "").strip())
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(value, dict) or set(value) != {"name", "arguments"}:
        return None
    if not isinstance(value.get("name"), str):
        return None
    arguments = value.get("arguments")
    if not isinstance(arguments, dict) or not isinstance(arguments.get("command"), str):
        return None
    if any(key not in {"command", "timeout", "workdir"} for key in arguments):
        return None
    print(
        f"[repair] model omitted tool_call tags; recovered {value['name']!r}",
        flush=True,
    )
    return value


_LOOSE_STRUCTURED_CALL = re.compile(
    r'^\s*(?:(?:<tool_call>|<[A-Za-z_][A-Za-z0-9_-]{0,15})\s*)?\{[^"]{0,16}'
    r'"(?:name|function)"\s*:\s*"(?P<name>[^"\r\n]+)"\s*,'
    r'\s*"arguments"\s*:\s*\{\s*"command"\s*:\s*"'
    r'(?P<command>.*?)"?\s*\}\s*\}\s*(?:</tool_call>)?\s*$',
    re.S,
)

_DAMAGED_FRAME_CALL = re.compile(
    r'^\s*(?P<prefix>[^{}"]{1,16})\s*'
    r'\{\s*"(?:name|function)"\s*:\s*"(?P<name>[^"\r\n]+)"\s*,'
    r'\s*"arguments"\s*:\s*\{\s*"command"\s*:\s*"'
    r'(?P<command>.*?)"\s*\}\s*\}'
    r'\s*(?P<suffix>[^{}"]{0,16})\s*$',
    re.S,
)


def repair_loose_structured_call(text: str) -> dict | None:
    """Recover measured short frame damage around one exact call object."""
    match = _LOOSE_STRUCTURED_CALL.match(text or "")
    damaged_frame = False
    if not match:
        match = _DAMAGED_FRAME_CALL.match(text or "")
        damaged_frame = match is not None
    if not match:
        return None
    if damaged_frame and not any(ord(char) > 127 for char in match.group("prefix")):
        return None
    command = match.group("command").replace('\\"', '"').replace("\\\\", "\\")
    print(
        "[repair] model emitted a malformed standalone tool envelope; "
        f"recovered {match.group('name')!r}",
        flush=True,
    )
    return {"name": match.group("name"), "arguments": {"command": command}}


_TRAILING_FIM_MARKERS = re.compile(
    r"(?:\s*<\|fim_(?:pad|prefix|middle|suffix)\|>)+\s*$"
)


def strip_trailing_fim_markers(text: str) -> str:
    """Drop only repeated Qwen FIM control markers at the response tail."""
    return _TRAILING_FIM_MARKERS.sub("", text or "").strip()


def parse_model_tool_call(text: str) -> tuple[str, dict | None]:
    """Return the cleaned generation and its safely recoverable call, if any."""
    candidate = strip_trailing_fim_markers(text)
    call = (
        parse_tagged_call(candidate)
        or parse_bare_call(candidate)
        or repair_unescaped_command(candidate)
        or repair_loose_structured_call(candidate)
    )
    return candidate, call
