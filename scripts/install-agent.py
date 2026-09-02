#!/usr/bin/env python3
"""Install the trained student as an OpenCode agent on this machine.

The agent block is built by `opencode_gate.opencode_config`, the same function
the gate uses, so the agent a person runs and the agent the numbers came from
cannot drift. Two things in it are load bearing and both were learned from a
real session on 2026-09-01:

* **One tool.** OpenCode's default agents expose `task`, `skill`, `read`,
  `glob` and the rest. The student was trained with exactly one, `bash`. Left
  on the default `build` agent it called `task`, which called `skill`, which
  picked an unrelated skill off the installed list and answered "Done."
  `default_agent` is therefore set here too — an agent that is merely defined
  is an agent nobody selects.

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
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "trainer"))
from opencode_gate import AGENT_NAME, opencode_config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="~/.config/opencode/opencode.json")
    ap.add_argument("--model-url", default="http://127.0.0.1:8430/v1")
    ap.add_argument("--model-name", default="bloom-student")
    args = ap.parse_args()

    built = opencode_config(args.model_url, args.model_name, "mounted")

    # The agent is only useful if `bloom` can reach a running Machine. Say so
    # here rather than letting the model meet the failure mid-episode.
    probe = subprocess.run(["bash", "-lc", "bloom -q vfs ls / >/dev/null 2>&1"],
                           capture_output=True, timeout=60)
    if probe.returncode != 0:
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
    cfg["default_agent"] = AGENT_NAME
    path.write_text(json.dumps(cfg, indent=2) + "\n")

    print(f"wrote {path}")
    print(f"  agent        {AGENT_NAME} (default)")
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
