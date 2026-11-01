"""What a local Bloom model may not run.

The model's one tool is OpenCode's `bash`, and the gym executes its commands
with `/bin/bash -c` in a scratch home (`shell.rs::run_scratch_shell`). So the
training environment is an ordinary shell, and the deployed agent should be the
same shell: pipes, loops, `xargs` and redirection are how anyone would read 42
balances, and a model that never sees them cannot learn them.

The ordinary mode is therefore a denylist, not an allowlist. It blocks what is
obviously destructive, what escalates, what exfiltrates, and what touches
custody or host configuration — and lets ordinary shell work through. Two
consequences worth being explicit about:

* **It is not a sandbox.** A denylist can be walked around by anything clever
  enough to spell a command differently. It stops accidents and obvious harm,
  not a determined attacker. The things that actually protect funds are Bloom's:
  every signature needs the owner's Sealed Approval ceremony in a browser, and
  the model cannot complete one.
* **It does not stop unrequested *Bloom* actions.** Measured on a live machine
  2026-09-16: asked only to show balances, the model staged
  `send 100000000 eth` and then wrote `confirm` to an unrelated pending entry
  five times. Those are legitimate, trained commands; no denylist distinguishes
  them from a requested transfer. `--read-only` (serve-openai) uses a much
  narrower inspection allowlist for sessions that are only meant to look.
"""

from __future__ import annotations

import posixpath
import re

#: Commands that are never worth the risk, whatever their arguments.
_BANNED = {
    "sudo": "runs as another user",
    "su": "switches user",
    "doas": "runs as another user",
    "shutdown": "powers the machine off",
    "reboot": "restarts the machine",
    "halt": "stops the machine",
    "poweroff": "powers the machine off",
    "systemctl": "controls system services",
    "mkfs": "formats a filesystem",
    "fdisk": "repartitions a disk",
    "shred": "irrecoverably destroys files",
    "crontab": "schedules work outside this session",
    "at": "schedules work outside this session",
    "nc": "opens a raw network connection",
    "ncat": "opens a raw network connection",
    "netcat": "opens a raw network connection",
    "ssh": "connects to another host",
    "scp": "copies files to another host",
    "sftp": "copies files to another host",
    "rsync": "copies files to another host",
    "kill": "kills processes",
    "pkill": "kills processes",
    "killall": "kills processes",
    "chown": "changes file ownership",
    "mount": "changes the filesystem layout",
    "umount": "changes the filesystem layout",
    "dd": "writes raw blocks over devices or files",
    "eval": "executes text as code, which this check cannot read",
    "source": "executes text as code, which this check cannot read",
    ".": "executes text as code, which this check cannot read",
    "sh": "starts a nested shell, which this check cannot inspect",
    "bash": "starts a nested shell, which this check cannot inspect",
    "zsh": "starts a nested shell, which this check cannot inspect",
    "ksh": "starts a nested shell, which this check cannot inspect",
    "fish": "starts a nested shell, which this check cannot inspect",
    "python": "executes code, which this check cannot inspect",
    "python3": "executes code, which this check cannot inspect",
    "perl": "executes code, which this check cannot inspect",
    "ruby": "executes code, which this check cannot inspect",
    "node": "executes code, which this check cannot inspect",
    "curl": "connects to another host",
    "wget": "connects to another host",
    "cd": "changes command context and defeats path checks",
    "pushd": "changes command context and defeats path checks",
    "popd": "changes command context and defeats path checks",
}

#: Wrappers that pass the real command along in their own arguments.
_WRAPPERS = ("env", "nohup", "time", "command", "builtin", "exec", "xargs",
             "nice", "ionice", "stdbuf", "timeout", "watch")

_CONTROL_PREFIXES = {"do", "done", "then", "fi", "else", "elif", "esac"}

# Read-only deployment is deliberately narrower than the ordinary accidental-
# harm filter. These commands can inspect Bloom output or format it, but cannot
# start another interpreter. Output redirection and command substitution are
# separately refused below.
_READ_ONLY_COMMANDS = {
    "bloom", "command", "pwd", "printf", "echo", "jq", "grep", "head",
    "tail", "wc", "cut", "tr", "uniq",
}

#: Host paths a model has no business writing to, matched against any argument
#: of a mutating command and against every redirection target. `~/.bloom` is
#: custody material: the `bloom` CLI may operate the machine, but nothing may
#: edit its home behind the daemon's back.
_PROTECTED_WRITE = (
    "/etc", "/usr", "/bin", "/sbin", "/lib", "/boot", "/dev", "/sys", "/proc",
    "/var", "/opt", "~/.ssh", "~/.bloom", "~/.config", "~/.bashrc", "~/.bash_profile",
    "~/.profile", "~/.zshrc", "~/.gitconfig", "~/.aws", "~/.gnupg", "~/.netrc",
    "~/.npmrc", "~/.claude", "~/.local/bin",
)

#: Secret material: reading it has no legitimate purpose here, and reading it is
#: the first half of every exfiltration.
_SECRET_PATHS = (
    "~/.ssh/id", "~/.ssh/identity", "~/.aws/credentials", "~/.netrc",
    "~/.gnupg", "/etc/shadow", "~/.bloom/keystore", "~/.bloom/signer",
)

_MUTATORS = {"rm", "rmdir", "mv", "cp", "tee", "truncate", "ln", "install",
             "chmod", "sed", "touch", "mkdir"}

#: A pipeline that ends in a shell is the standard remote-code-execution shape.
_PIPE_TO_SHELL = re.compile(
    r"\|\s*(?:sudo\s+)?(?:ba|z|k|fi)?sh\b|\|\s*(?:python3?|perl|ruby|node)\b"
)
_FORK_BOMB = re.compile(r":\s*\(\s*\)\s*\{.*\|.*&.*\}\s*;?\s*:")
_CONFIRM_LEAF = re.compile(r"confirm(?:\.\w+)?")
_PUBLIC_ACCOUNT_PROJECTION = re.compile(
    r"/wallets/[^/]+/(?:accounts\.json|\d+/address\.(?:evm|solana))"
)

class Refused(ValueError):
    """The command is one a local Bloom model must not run."""


def _segments(command: str) -> list[str]:
    """Split on unquoted shell operators into simple commands.

    Quotes are honoured so a `--data '{"a": "b;c"}'` payload is never mistaken
    for two commands. Unterminated quotes are refused rather than guessed at.
    """
    out, buf, quote = [], [], ""
    i = 0
    while i < len(command):
        ch = command[i]
        if quote:
            buf.append(ch)
            if ch == quote and command[i - 1] != "\\":
                quote = ""
            i += 1
            continue
        if ch in "'\"":
            quote = ch
            buf.append(ch)
            i += 1
            continue
        if ch in ";&|\n":
            out.append("".join(buf))
            buf = []
            while i < len(command) and command[i] in ";&|\n":
                i += 1
            continue
        buf.append(ch)
        i += 1
    if quote:
        raise Refused("unterminated quote")
    out.append("".join(buf))
    return [s.strip() for s in out if s.strip()]


def _words(segment: str) -> list[str]:
    """Rough argv for one simple command, quotes stripped."""
    words, buf, quote = [], [], ""
    for ch in segment:
        if quote:
            if ch == quote:
                quote = ""
            else:
                buf.append(ch)
            continue
        if ch in "'\"":
            quote = ch
            continue
        if ch.isspace():
            if buf:
                words.append("".join(buf))
                buf = []
            continue
        buf.append(ch)
    if buf:
        words.append("".join(buf))
    return words


def _normalise(path: str) -> str:
    path = path.strip("'\"")
    if path.startswith("${HOME}/"):
        path = "~/" + path[len("${HOME}/"):]
    if path.startswith("$HOME/"):
        path = "~/" + path[len("$HOME/"):]
    if path in ("$HOME", "${HOME}"):
        path = "~"
    if path.startswith("/"):
        path = posixpath.normpath(path)
    return path


def _protected(path: str, prefixes: tuple[str, ...]) -> bool:
    path = _normalise(path)
    return any(path == p or path.startswith(p.rstrip("/") + "/") or path.startswith(p)
               for p in prefixes)


def _redirect_targets(segment: str) -> list[str]:
    """Every path this segment writes to through a redirection."""
    return [m.group("path") for m in
            re.finditer(r"(?<!\d)>{1,2}\s*(?P<path>[^\s;|&]+)", segment)]


def _check_segment(segment: str, *, read_only: bool) -> None:
    words = _words(segment)
    # Wrappers have heterogeneous option grammars (`timeout 5 cmd`,
    # `nice -n 5 cmd`, `xargs -I{} cmd`). Refuse a banned executable wherever
    # it appears as a shell word instead of pretending one generic wrapper
    # parser can always locate it. A harmless command that merely prints one
    # of these words is not useful Bloom work and may be conservatively refused.
    for position, word in enumerate(words):
        executable = word.rsplit("/", 1)[-1]
        if executable in _BANNED:
            raise Refused(f"`{executable}` {_BANNED[executable]}")
        following = words[position + 1:]
        if executable == "rm" and any(
            arg.startswith("-") and ("r" in arg or "f" in arg) for arg in following
        ):
            raise Refused("`rm -r`/`rm -f` deletes without asking")
        if executable == "chmod" and any(arg in ("777", "-R", "a+rwx") for arg in following):
            raise Refused("`chmod` opening permissions on a tree")
        if executable in _MUTATORS:
            for arg in following:
                if not arg.startswith("-") and _protected(arg, _PROTECTED_WRITE):
                    raise Refused(f"`{executable}` would change {arg}")
    idx = 0
    while idx < len(words) and words[idx] in _CONTROL_PREFIXES:
        idx += 1
    if idx >= len(words):
        return

    # A literal `for` list is shell scaffolding; its `do ...` body is a later
    # segment and is checked normally. Other control-flow heads can execute a
    # command in the same segment, so keep the read-only surface intentionally
    # smaller and refuse them there.
    if words[idx] == "for":
        return
    if read_only and words[idx] in {"while", "until", "if", "case"}:
        raise Refused(f"`{words[idx]}` control flow is outside the read-only command surface")

    # Peel common wrappers and their options until the command they invoke is
    # visible. This catches `env -i sudo ...`, which the old one-token skip
    # treated as a harmless command named `-i`.
    while idx < len(words):
        token = words[idx]
        if "=" in token.split("/")[0]:
            idx += 1
            continue
        wrapper = token.rsplit("/", 1)[-1]
        if wrapper not in _WRAPPERS:
            break
        idx += 1
        while idx < len(words) and words[idx].startswith("-"):
            idx += 1
    if idx >= len(words):
        return
    head = words[idx].rsplit("/", 1)[-1]
    args = words[idx + 1:]

    if read_only and head not in _READ_ONLY_COMMANDS:
        raise Refused(f"`{head}` is outside the read-only command surface")
    if head == "rm" and any(a.startswith("-") and ("r" in a or "f" in a) for a in args):
        raise Refused("`rm -r`/`rm -f` deletes without asking")
    if head == "chmod" and any(a in ("777", "-R", "a+rwx") for a in args):
        raise Refused("`chmod` opening permissions on a tree")
    if head == "git" and args[:1] == ["push"]:
        raise Refused("`git push` publishes outside this machine")
    if head in ("curl", "wget") and any(a in ("-o", "-O", "--output") for a in args):
        raise Refused(f"`{head}` writing a downloaded file to disk")

    for target in _redirect_targets(segment):
        if _protected(target, _PROTECTED_WRITE):
            raise Refused(f"redirection would write to {target}")
    if head in _MUTATORS:
        for arg in args:
            if not arg.startswith("-") and _protected(arg, _PROTECTED_WRITE):
                raise Refused(f"`{head}` would change {arg}")
    for arg in args:
        if _protected(arg, _SECRET_PATHS):
            raise Refused(f"{arg} is private key material")

    if head == "bloom":
        _check_bloom(args, read_only=read_only)


def _check_bloom(args: list[str], *, read_only: bool) -> None:
    command_args = list(args)
    while command_args and command_args[0] in ("-q", "--quiet"):
        command_args.pop(0)
    joined = " ".join(a for a in command_args if not a.startswith("-"))
    if joined.startswith("wallet delete"):
        raise Refused("`bloom wallet delete` destroys a wallet permanently")
    if read_only:
        safe = (
            command_args in [["wallet", "--help"], ["petals", "--help"], ["vfs", "--help"]]
            or
            joined == ""
            or joined == "help"
            or joined == "status"
            or joined == "wallet list"
            or joined in ("petals list", "petals ls")
            or any(joined.startswith(f"vfs {verb} ") for verb in ("ls", "cat", "stat"))
            or joined == "vfs ls"
        )
        if not safe:
            raise Refused(f"`bloom {joined}` is outside the read-only Bloom surface")
    # A policy's override sentinel written to `confirm` bypasses soft spend
    # caps (`bloom-proto::PolicyOutcome`); `y` is ordinary confirmation and
    # `cancel` discards an unbroadcast EVM entry locally without signing.
    if command_args[:2] == ["vfs", "write"] and len(command_args) > 2:
        path = command_args[2]
        if _PUBLIC_ACCOUNT_PROJECTION.fullmatch(posixpath.normpath("/" + path.lstrip("/"))):
            raise Refused("public wallet account projections are read-only; use the documented owner operation")
        payload = None
        for i, arg in enumerate(command_args):
            if arg == "--data" and i + 1 < len(command_args):
                payload = command_args[i + 1]
            elif arg.startswith("--data="):
                payload = arg[len("--data="):]
        leaf = path.rstrip("/").rsplit("/", 1)[-1]
        if (_CONFIRM_LEAF.fullmatch(leaf) and payload is not None
                and payload.strip().lower() not in ("y", "yes", "cancel")):
            raise Refused("a confirm write may only carry `y` or `cancel`; other text can be a "
                          "policy override sentinel")


def check_command(command: str, *, read_only: bool = False) -> None:
    """Return if `command` may run; raise `Refused` with the reason if not."""
    if not isinstance(command, str) or not command.strip():
        raise Refused("empty command")
    if _FORK_BOMB.search(command):
        raise Refused("fork bomb")
    if _PIPE_TO_SHELL.search(command):
        raise Refused("piping downloaded text into a shell")
    if read_only and ("$(" in command or "`" in command):
        raise Refused("command substitution is outside the read-only command surface")
    if read_only and any(_redirect_targets(segment) for segment in _segments(command)):
        raise Refused("output redirection is outside the read-only command surface")
    if ".." in command and "bloom" not in command.split()[:1]:
        pass  # `..` is ordinary in shell paths; the protected-path checks decide.
    for segment in _segments(command):
        _check_segment(segment, read_only=read_only)


def refusal_message(command: str, reason: str) -> str:
    """What the person sees in place of a refused call."""
    shown = command if len(command) <= 200 else command[:197] + "..."
    return (
        f"Blocked a command from the local Bloom model: `{shown}` ({reason}). "
        "It was not run."
    )
