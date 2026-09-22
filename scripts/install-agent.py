#!/usr/bin/env python3
"""Install the trained student as an OpenCode agent on this machine.

The agent block is built by `opencode_gate.opencode_config`, the same function
the gate uses, so the agent a person runs and the agent the numbers came from
cannot drift. Two things in it are load bearing and both were learned from a
real session on 2026-09-01:

* **One tool.** OpenCode's default agents expose `task`, `skill`, `read`,
  `glob` and the rest. The student was trained with exactly one, `bash`. Left
  on the default `build` agent it called `task`, which called `skill`, which
  picked an unrelated skill off the installed list and answered "Done." So the
  agent is defined with everything but `bash` switched off, and it must be
  selected explicitly — `opencode --agent bloom`, or picked in the TUI. It is
  never made `default_agent`: installing Bloom support must not change what
  `opencode` does in an unrelated repository.

* **No mount, no paths.** The model reaches Bloom only through `bloom vfs`,
  whose paths are rooted at the machine, so there is nothing machine-specific
  in the prompt and the agent works from any directory. What it does need is a
  `bloom` on PATH pointed at a running Machine, which on Linux means a triad
  (`scripts/triad-dev-launch.sh` in the bloom checkout) and its `triad.env`
  sourced into the shell OpenCode inherits.

    scripts/install-agent.py
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "trainer"))
from opencode_gate import AGENT_NAME, opencode_config  # noqa: E402


def served_model_id() -> str:
    """The model id `serve-openai.py` advertises on /v1/models.

    Read out of the source rather than imported: the file's name has a hyphen
    so it is not importable, and importing it would pull in torch and fastapi
    to write a config file. Raises if the constant moves, because a silently
    wrong id here means OpenCode resolves `bloom/<name>` to nothing and every
    turn fails with no useful message.
    """
    src = (Path(__file__).resolve().parent / "serve-openai.py").read_text()
    m = re.search(r'^MODEL_ID\s*=\s*["\'](.+?)["\']', src, re.M)
    if not m:
        raise SystemExit("cannot find MODEL_ID in scripts/serve-openai.py")
    return m.group(1)


SERVED_MODEL_ID = served_model_id()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="~/.config/opencode/opencode.json")
    ap.add_argument("--model-url", default="http://127.0.0.1:8430/v1")
    # Must be the id `serve-openai.py` actually advertises on /v1/models, or
    # OpenCode resolves `bloom/<name>` to nothing and every turn fails. Taken
    # from the server rather than repeated, so the two cannot drift.
    ap.add_argument("--model-name", default=SERVED_MODEL_ID)
    ap.add_argument("--bash", default="bloom", choices=["ask", "bloom", "allow"],
                    help="confirmation policy for the one tool the agent has: "
                         "'bloom' allows only `bloom ...` commands and asks for "
                         "everything else; 'ask' asks for every command; "
                         "'allow' allows every shell command")
    args = ap.parse_args()

    built = opencode_config(args.model_url, args.model_name, "neutral")
    # Scoped to the agent, not the global `permission` block: this merges into
    # the person's own config, and their other agents' policies are not ours to
    # change.
    if args.bash == "bloom":
        # OpenCode applies the last matching rule. The catch-all therefore
        # comes first and the two exact Bloom command shapes come after it.
        # This rule is a convenience, not the safety boundary: OpenCode strips
        # redirections before matching (`bloom vfs ls / > ~/.bashrc` matches
        # `bloom *`), and `bloom *` also covers raw IPC and Petal installs.
        # `trainer/command_guard.py` is a second accidental-harm filter applied
        # before a client sees the call. It is intentionally not a sandbox;
        # Bloom's owner ceremony remains the authorization boundary.
        bash_permission: str | dict[str, str] = {
            "*": "ask",
            "bloom": "allow",
            "bloom *": "allow",
        }
    else:
        bash_permission = args.bash
    built["agent"][AGENT_NAME]["permission"] = {"bash": bash_permission}
    # The student is a policy decoded greedily in training and evaluation; a
    # client-sent temperature only turns it into sampled garbage.
    built["agent"][AGENT_NAME]["temperature"] = 0

    # The agent is only useful if `bloom` can reach a running Machine. Say so
    # here rather than letting the model meet the failure mid-episode.
    try:
        probe = subprocess.run(
            ["bloom", "-q", "vfs", "ls", "/"], capture_output=True, timeout=10
        )
        probe_ok = probe.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        probe_ok = False
    if not probe_ok:
        print("warning: `bloom vfs ls /` does not work in this shell, so the "
              "agent will have nothing to operate.\n"
              "         Start a triad and source its triad.env "
              "(scripts/triad-dev-launch.sh --services-only ...), then run "
              "`bloom serve --endpoint \"$BLOOM_RPC_ENDPOINT\"`.",
              file=sys.stderr)

    path = Path(os.path.expanduser(args.config))
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg = {}
    if path.exists():
        cfg = json.loads(path.read_text())
        backup = path.with_suffix(f".json.bak-{time.strftime('%Y%m%d-%H%M%S')}")
        shutil.copy2(path, backup)
        print(f"backed up {path} -> {backup}")

    # Merge, never replace: this is the person's own config and it holds their
    # other providers and agents.
    cfg.setdefault("provider", {}).update(built["provider"])
    cfg.setdefault("agent", {})[AGENT_NAME] = built["agent"][AGENT_NAME]
    # Never the global default, and not offered as an option. This agent is a
    # 0.6B model with exactly one tool and a Bloom operator's system prompt;
    # making it answer every OpenCode session on the machine is wrong in every
    # case, including the gate's, which selects it explicitly with
    # `--agent bloom`. Installing Bloom support must not change what happens
    # when you run `opencode` in some unrelated repository.
    if cfg.get("default_agent") == AGENT_NAME:
        del cfg["default_agent"]
    path.write_text(json.dumps(cfg, indent=2) + "\n")

    print(f"wrote {path}")
    print(f"  agent        {AGENT_NAME} — select it with `opencode --agent bloom`")
    print(f"  model        {args.model_name} at {args.model_url}")
    try:
        v = subprocess.run(["opencode", "--version"], capture_output=True,
                           text=True, timeout=30).stdout.strip()
        print(f"  opencode     {v}")
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
