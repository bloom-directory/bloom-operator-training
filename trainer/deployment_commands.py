"""Literal command boundary for the installed operator, independent of training.

Only reconstruct commands whose complete argv is understood. This does not
authorize a transaction: clients must separately ask the owner about mutations.
"""
import re
import shlex

from command_guard import Refused, check_command


def _path(value):
    if (not value.startswith("/") or any(c in value for c in "\x00\n\r")
            or "//" in value or any(p in {".", ".."} for p in value.split("/"))):
        raise Refused("expected an absolute canonical Bloom VFS path")
    return value


def canonical_command(command, *, allow_writes=False):
    if not isinstance(command, str) or not command.strip():
        raise Refused("expected a literal command")
    # One fixed formatting loop keeps multi-wallet inspection efficient. No
    # other shell program, interpolation or caller-supplied loop body is run.
    loop = re.fullmatch(
        r"for p in (.+); do printf '%s: ' \"\$p\"; bloom(?: -q)? vfs cat \"\$p\"; done",
        command.strip(),
    )
    if loop:
        try:
            paths = shlex.split(loop[1])
        except ValueError as exc:
            raise Refused("invalid inspection loop quoting") from exc
        if not 1 <= len(paths) <= 128:
            raise Refused("inspection loop has too many paths")
        for path in paths:
            _path(path)
            check_command(shlex.join(["bloom", "vfs", "cat", path]), read_only=True)
        return ("for p in " + shlex.join(paths)
                + "; do printf '%s: ' \"$p\"; bloom -q vfs cat \"$p\"; done")
    try:
        argv = shlex.split(command)
    except ValueError as exc:
        raise Refused("invalid shell quoting") from exc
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
    inspection = argv in [["status"], ["--help"], ["--version"],
                          ["wallet", "list"], ["petals", "list"],
                          ["wallet", "--help"], ["petals", "--help"], ["vfs", "--help"]]
    if len(argv) == 3 and argv[0] == "vfs" and argv[1] in {"ls", "cat", "stat"}:
        _path(argv[2])
        inspection = True
    mutation = False
    if len(argv) == 5 and argv[:2] == ["vfs", "write"] and argv[3] == "--data":
        path = _path(argv[2])
        mutation = bool(re.fullmatch(
            r"/wallets/new|/wallets/[^/]+/\d+/chains/[^/]+/outbox/(?:new\.tx|pending/[^/]+/confirm)"
            r"|/petals/hyperliquid/mainnet/exchange/[^/]+/order\.json", path))
    if len(argv) == 3 and argv[:2] == ["wallet", "import"]:
        mutation = bool(argv[2]) and not argv[2].startswith("-")
    if not inspection and not (allow_writes and mutation):
        raise Refused("command is outside the permitted inspection profile" if not allow_writes
                      else "command is outside the supported Bloom command surface")
    canonical = shlex.join(["bloom", "-q", *argv])
    check_command(canonical, read_only=not allow_writes)
    return canonical
