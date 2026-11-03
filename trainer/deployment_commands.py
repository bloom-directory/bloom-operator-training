"""Literal command boundary for the installed operator, independent of training.

Only reconstruct commands whose complete argv is understood. This does not
authorize a transaction: clients must separately ask the owner about mutations.
"""
import re
import shlex
import json

from command_guard import Refused, check_command


def canonical_tool_call(call, tools, *, allow_writes=False):
    """The identical tool boundary used by serving and deployment evaluation."""
    advertised = [tool.get("function", {}).get("name") for tool in (tools or [])
                  if isinstance(tool, dict) and isinstance(tool.get("function"), dict)]
    name = call.get("name")
    if len(advertised) == 1:
        name = advertised[0]
    if name != "bash":
        raise Refused(f"the local Bloom model may only call `bash`, not {name!r}")
    if "bash" not in advertised:
        raise Refused("the client did not advertise a bash tool")
    arguments = call.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as exc:
            raise Refused("invalid bash arguments") from exc
    if not isinstance(arguments, dict) or set(arguments) - {"command", "description", "timeout"}:
        raise Refused("unsupported bash arguments; workdir overrides are not permitted")
    if "timeout" in arguments and (type(arguments["timeout"]) is not int
                                    or not 1 <= arguments["timeout"] <= 120000):
        raise Refused("timeout must be an integer between 1 and 120000 milliseconds")
    arguments = dict(arguments)
    arguments["command"] = canonical_command(arguments.get("command"), allow_writes=allow_writes)
    return {"name": name, "arguments": arguments}


def _path(value):
    if (not value.startswith("/") or any(c in value for c in "\x00\n\r")
            or "//" in value or any(p in {".", ".."} for p in value.split("/"))):
        raise Refused("expected an absolute canonical Bloom VFS path")
    if any(c in value for c in "*?[]"):
        raise Refused("wildcards are not supported in Bloom VFS paths; list parent directory first to discover exact paths. For balances read wallets/<w>/<n>/holdings.json.")
    return value


def command_operations(command):
    """Count Bloom reads inside a validated batch, not shell punctuation."""
    command = canonical_command(command, allow_writes=True)
    if command.startswith("for p in "):
        return len(shlex.split(command.split("; do ", 1)[0])[3:])
    return 1


def canonical_command(command, *, allow_writes=False):
    if not isinstance(command, str) or not command.strip():
        raise Refused("expected a literal command")
    # One fixed formatting loop keeps multi-wallet inspection efficient. No
    # other shell program, interpolation or caller-supplied loop body is run.
    loop = re.fullmatch(
        r"for p in (.+); do printf '%s: ' \"\$p\"; bloom(?: -q)? vfs cat \"\$p(/(?:[a-zA-Z0-9_\-\.]+))?\"(?: \|\| printf 'unknown')?; (?:printf '\\n'; )?done",
        command.strip(),
    )
    if loop:
        subpath = loop.group(2) or ""
        try:
            paths = shlex.split(loop.group(1))
        except ValueError as exc:
            raise Refused("invalid inspection loop quoting") from exc
        if not 1 <= len(paths) <= 128:
            raise Refused("inspection loop has too many paths")
        for path in paths:
            _path(path + subpath)
            check_command(shlex.join(["bloom", "vfs", "cat", path + subpath]), read_only=True)
        return ("for p in " + shlex.join(paths)
                + f"; do printf '%s: ' \"$p\"; bloom -q vfs cat \"$p{subpath}\" || printf 'unknown'; printf '\\n'; done")
    if command.strip().startswith("for "):
        raise Refused("inspection loop must follow: for p in <paths>; do printf '%s: ' \"$p\"; bloom vfs cat \"$p\" || printf 'unknown'; printf '\\n'; done (literal discovered paths only; wildcards are not supported)")
    try:
        argv = shlex.split(command)
    except ValueError as exc:
        raise Refused("invalid shell quoting") from exc
    if argv and argv[0].startswith("for "):
        raise Refused("shell loops must be run directly, not passed as an argument to bloom CLI")
    if argv == ["command", "-v", "bloom"]:
        return "command -v bloom"
    if (len(argv) == 2 and argv[0] == "sleep"
            and re.fullmatch(r"\d+(?:\.\d+)?", argv[1])
            and 0 <= float(argv[1]) <= 30):
        return shlex.join(argv)
    if not argv or argv.pop(0) != "bloom":
        raise Refused("only literal Bloom CLI commands are supported")
    if argv and argv[0] in {"-q", "--quiet"}:
        argv.pop(0)
    if argv and argv[0].startswith("for "):
        raise Refused("shell loops must be run directly, not passed as an argument to bloom CLI")
    inspection = argv in [["status"], ["--help"], ["-h"], ["--version"],
                          ["wallet", "list"], ["petals", "list"], ["petals", "ls"],
                          ["wallet", "--help"], ["petals", "--help"], ["vfs", "--help"]]
    if argv and argv[0] == "vfs" and len(argv) > 1 and argv[1] in {"ls", "cat", "stat"}:
        if len(argv) > 3:
            raise Refused('VFS paths contain no spaces; did you mean one path? Run "bloom vfs ls <parent>" to see exact names.')
        if len(argv) == 3:
            _path(argv[2])
            inspection = True
    mutation = False
    # Any absolute VFS write reaches Bloom. The daemon accepts or rejects the
    # route, and a fund movement still waits for the owner's ceremony. A
    # Python allowlist that blocks the write first hides that error.
    if len(argv) == 5 and argv[:2] == ["vfs", "write"] and argv[3] == "--data":
        _path(argv[2])
        mutation = True
    if len(argv) == 3 and argv[:2] == ["wallet", "import"]:
        mutation = bool(argv[2]) and not argv[2].startswith("-")
    if not inspection and not (allow_writes and mutation):
        accepted = "accepted forms: bloom vfs ls|cat|stat <path>, bloom wallet list, bloom status, the inspection loop"
        if not allow_writes:
            raise Refused(f"command is outside the permitted inspection profile; {accepted}")
        raise Refused(f"command not supported; {accepted}")
    canonical = shlex.join(["bloom", "-q", *argv])
    check_command(canonical, read_only=not allow_writes)
    return canonical
