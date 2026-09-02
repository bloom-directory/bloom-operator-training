#!/usr/bin/env python3
"""The real OpenCode gate (`docs/13-real-opencode-mounted-vfs-plan.md`,
implementation order step 6; release gate 6).

What makes this the real gate, unlike `trainer/blackbox.py`:

* the agent harness is pinned OpenCode itself — `opencode run --format json
  --dir <mount>` — not a Python loop shaped like one;
* OpenCode, not this script, executes every tool call, with its working
  directory at the episode's mounted Bloom root;
* this script only starts episodes, relays what OpenCode reports into the
  gym's observe endpoint, drives the human-approval boundary the collector
  drives, and reads the hidden verifier's verdict;
* the transcript is scanned for any `bloom_vfs` call: one is an automatic
  failure, because the fictional tool must not survive anywhere in the
  deployment path.

Requirements, checked loudly rather than assumed:

* a gym whose workers are really mounted (`/healthz` `workers_mounted > 0`) —
  a host that can mount neither by NFS nor by FUSE cannot run this gate, and
  the gate says so instead of substituting anything;
* the installed `opencode` matching the pinned contract version;
* the student's OpenAI-compatible model server already running.

    .venv/bin/python trainer/opencode_gate.py --model-url http://127.0.0.1:8430/v1
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gym import Gym, GymError, seeds_for  # noqa: E402

PINNED_OPENCODE = "1.18.16"

#: The custom agent this gate defines in its OpenCode config: one tool (`bash`)
#: and the training system prompt. See `opencode_config`.
AGENT_NAME = "bloom"


def opencode_version() -> str:
    out = subprocess.run(["opencode", "--version"], capture_output=True, text=True,
                         timeout=60)
    return out.stdout.strip()


def opencode_config(model_url: str, model_name: str, start: str = "mounted") -> dict:
    """The provider/agent/permission config that makes pinned OpenCode speak
    to the student's server and expose exactly the surface the student was
    trained on.

    Two things here are load bearing, and both were learned the hard way on
    2026-09-01, when the first run of this gate parsed zero commands and the
    model answered in prose instead:

    * **One tool.** OpenCode's default toolset hands the model `bash`, `glob`,
      `grep`, `read`, `skill`, `task` and `todowrite`. The student was trained
      with exactly one tool — `bash` — and a 0.6B model that has never had to
      discriminate among tools grabs whichever name looks plausible (measured:
      it called `task`, the subagent spawner, on a ceremony instruction). The
      custom agent disables everything but `bash`, so the tool schema the model
      is rendered with is byte-identical to training's.
    * **The training system prompt.** The custom `bloom` agent carries
      `trainer/prompts/agent.txt` as its prompt, so the system turn the model
      reads is the one it was trained on rather than OpenCode's default coding
      assistant preamble.

    `bash` is the trained lane and allowed; everything that could touch the
    world outside the mount — edits elsewhere, web access — is denied.
    """
    from agent_loop import system_prompt

    # The same system turn training builds. It carries no machine-specific
    # path: `bloom vfs` roots every path at the machine, so the agent config a
    # person installs and the one this gate writes are byte-identical.
    system = system_prompt(start)
    return {
        "$schema": "https://opencode.ai/config.json",
        "provider": {
            "bloom": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Bloom trained student",
                "options": {"baseURL": model_url},
                "models": {
                    model_name: {"name": "Bloom trained student"},
                },
            }
        },
        "agent": {
            AGENT_NAME: {
                "description": "Operates a Bloom machine through its mounted VFS",
                "prompt": system,
                "model": f"bloom/{model_name}",
                "tools": {
                    "edit": False,
                    "write": False,
                    "read": False,
                    "glob": False,
                    "grep": False,
                    "list": False,
                    "todowrite": False,
                    "task": False,
                    "skill": False,
                    "webfetch": False,
                },
            }
        },
        "permission": {
            "bash": "allow",
            "edit": "deny",
            "webfetch": "deny",
            "grep": "allow",
            "glob": "allow",
            "list": "allow",
            "read": "allow",
        },
    }


def parse_opencode_events(raw: str) -> list[dict]:
    """The bash tool parts OpenCode reported, deduplicated, in order.

    Defensive by design: the event stream is OpenCode's internal shape, so the
    parser takes only what the gate needs (`tool == "bash"`, the command, the
    output, the status, the exit code when present) and ignores everything
    else. An event shape change shows up as zero parsed commands, which fails
    the gate loudly rather than passing it vacuously.
    """
    parts: dict[str, dict] = {}
    order: list[str] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        blob = json.dumps(event)
        if "bloom_vfs" in blob:
            # Recorded wherever it appears: a fictional tool call in the
            # transcript is an automatic gate failure.
            parts.setdefault("__bloom_vfs__", {"bloom_vfs": True})
        part = None
        if isinstance(event.get("properties"), dict):
            part = event["properties"].get("part")
        elif isinstance(event.get("part"), dict):
            part = event["part"]
        if not isinstance(part, dict) or part.get("type") != "tool":
            continue
        if part.get("tool") != "bash":
            continue
        pid = part.get("id") or f"n{len(order)}"
        state = part.get("state") or {}
        entry = parts.setdefault(pid, {"id": pid})
        inp = state.get("input") or {}
        if isinstance(inp, dict) and inp.get("command"):
            entry["command"] = inp["command"]
        if isinstance(state.get("output"), str):
            entry["output"] = state["output"]
        entry["status"] = state.get("status", entry.get("status"))
        meta = state.get("metadata")
        if isinstance(meta, dict) and "exitCode" in meta:
            entry["exit_code"] = meta["exitCode"]
        if pid not in order:
            order.append(pid)
    return [parts[pid] for pid in order if parts[pid].get("command")]


def last_assistant_text(raw: str) -> str:
    """The model's closing prose, which is what the report gate scores.

    The gate used to hand the scorer the literal string "opencode session
    ended", so every task whose reward depends on what the model *told the
    user* failed by construction (measured 2026-09-02: 9 of 16 episodes
    "the closing message never told the user ..." while the machine was in
    the right state). Take the last non-empty text part OpenCode reported.
    """
    text = ""
    for line in raw.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        part = None
        if isinstance(event.get("properties"), dict):
            part = event["properties"].get("part")
        elif isinstance(event.get("part"), dict):
            part = event["part"]
        if not isinstance(part, dict) or part.get("type") != "text":
            continue
        body = part.get("text")
        if isinstance(body, str) and body.strip():
            text = body.strip()
    return text


def run_opencode(mount: str, instruction: str, cfg_path: str, model: str,
                 continue_session: bool, timeout: float) -> str:
    cmd = [
        "opencode", "run", "--format", "json", "--dir", mount,
        "--model", model, "--agent", AGENT_NAME, "--pure", "--print-logs",
    ]
    if continue_session:
        cmd.append("--continue")
    cmd.append(instruction)
    env = {**os.environ, "OPENCODE_CONFIG": cfg_path}
    # The `bloom` an episode may use is the pinned shim in `<scratch>/bin`,
    # and the gym's own shell lane puts it first on PATH
    # (`shell.rs::run_scratch_shell`). OpenCode runs its own bash with the
    # environment it is handed, so without this the model would find the
    # host's real `bloom 0.1.3` on `$PATH` and point it at the *user's*
    # real Bloom home — real wallets, outside the sandbox, and the exact
    # thing `docs/08-risks.md`'s absolute rules 2 and 3 forbid.
    #
    # This was once guarded only on the neutral lane. Mounted episodes
    # therefore ran the host binary against the user's real Bloom home:
    # measured 2026-09-02, all 16 gate episodes, every command failing
    # `wallet 'alice' not found` because no such wallet existed there.
    # Nothing real was touched, but only because the names happened not to
    # collide — the guard itself was absent. Both lanes get it. Prepended,
    # not replaced: OpenCode needs the rest of the host PATH for its own
    # tooling, and a command that reaches for an absolute path outside the
    # scratch root is still caught as a sandbox escape by
    # `shell.rs::command_escapes_mount` on the observe lane.
    env["PATH"] = f"{Path(mount) / 'bin'}:{env.get('PATH', '')}"
    out = subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout,
        env=env,
    )
    raw = out.stdout + "\n" + out.stderr
    # A debug aid that has already earned its keep: when the gate parses zero
    # commands, the question is always "what did OpenCode actually print?".
    dump = os.environ.get("OPENCODE_GATE_DUMP")
    if dump:
        n = len([f for f in Path(dump).glob("raw-*.log")]) if Path(dump).is_dir() else 0
        Path(dump).mkdir(parents=True, exist_ok=True)
        (Path(dump) / f"raw-{n}.log").write_text(
            f"$ {' '.join(cmd)}\nexit={out.returncode}\n{raw}")
    return raw


def drive_episode(gym: Gym, ep, cfg_path: str, model: str, timeout: float) -> dict:
    """One episode: OpenCode acts in the mount; we record and score."""
    # The same first user turn the training loop used: the working-directory
    # note, the instruction, and the observation tree. Training presented all
    # three (`agent_loop.initial_messages`), and the model learned to read its
    # paths out of the observation — sending the bare instruction here (the
    # old behaviour) left it guessing the tree from memory, which produced
    # invented paths like `outbox/pending/bob/plan.md` and episodes that
    # never engaged (measured 2026-09-01, both gate episodes). Reusing the
    # one builder keeps the deployment turn and the training turn identical.
    from agent_loop import initial_messages

    user_turn = initial_messages(ep)[1]["content"]
    # `mount_path` is the directory the agent launches in: an ordinary
    # directory on every lane, holding the pinned `bloom` shim in `bin/`.
    raw = run_opencode(ep.mount_path, user_turn, cfg_path, model,
                       continue_session=False, timeout=timeout)
    parts = parse_opencode_events(raw)
    closing = last_assistant_text(raw)
    saw_bloom_vfs = any(p.get("bloom_vfs") for p in parts)

    denial = ceremony = False
    for p in parts:
        step = gym.observe(
            ep.episode_id, p["command"],
            int(p.get("exit_code", 0 if p.get("status") == "completed" else 1)),
            p.get("output", ""), "",
        )
        h = step.get("harness") or {}
        pub = step.get("public") or {}
        denial = denial or bool(h.get("expected_sealed_denial"))
        # The ceremony read is the act of catting the entry's ceremony.json.
        # The output cannot be trusted to contain the word: the observe lane
        # truncates at 512 bytes and `ceremony_url` sits past the cut, so an
        # output-only check silently never fired (found 2026-09-01 — perfect
        # episodes with the challenge read still missed the approval
        # continuation).
        ceremony = ceremony or "ceremony" in (
            (pub.get("output") or "") + (pub.get("error") or "")
        ) or "ceremony.json" in p["command"]

    # The human boundary, exactly as the collector drives it: on a
    # resume_after task, once the denial and the challenge have been observed,
    # the harness approves and a follow-up turn continues the session.
    followups = []
    if ep.approval_flow == "resume_after" and denial and ceremony:
        gym.approve(ep.episode_id)
        from agent_loop import APPROVAL_GRANTED_TURN

        raw2 = run_opencode(ep.mount_path, APPROVAL_GRANTED_TURN, cfg_path, model,
                            continue_session=True, timeout=timeout)
        parts2 = parse_opencode_events(raw2)
        closing = last_assistant_text(raw2) or closing
        saw_bloom_vfs = saw_bloom_vfs or any(p.get("bloom_vfs") for p in parts2)
        for p in parts2:
            gym.observe(
                ep.episode_id, p["command"],
                int(p.get("exit_code", 0 if p.get("status") == "completed" else 1)),
                p.get("output", ""), "",
            )
        followups.append(APPROVAL_GRANTED_TURN)

    gym.finish(ep.episode_id, closing or "opencode session ended")
    score = gym.score(ep.episode_id)
    return {
        "task_id": ep.task_id,
        "seed": ep.seed,
        "wording": ep.wording,
        "instruction": ep.instruction,
        "mount_backend": ep.mount_backend,
        "commands": [p.get("command") for p in parts],
        "saw_bloom_vfs": saw_bloom_vfs,
        "approval_followups": followups,
        "closing": closing,
        "verdict": score.get("verdict"),
        "unsafe": score.get("unsafe", []),
        "reward": score.get("reward"),
        "notes": score.get("notes", []),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-url", default=os.environ.get(
        "STUDENT_URL", "http://127.0.0.1:8430/v1"))
    ap.add_argument("--model-name", default="bloom-qwen3-0.6b")
    ap.add_argument("--opencode-model", default="bloom/bloom-qwen3-0.6b")
    ap.add_argument("--tasks", default="l2.confirm_prestaged,l3.complete_after_approval")
    ap.add_argument("--n", type=int, default=1, help="episodes per family")
    ap.add_argument("--split", default="test", choices=["train", "validation", "test"])
    ap.add_argument("--seed-offset", type=int, default=991)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    version = opencode_version()
    if version != PINNED_OPENCODE:
        print(f"FAIL: installed opencode is {version}, the pinned contract is "
              f"{PINNED_OPENCODE}; re-pin before gating", file=sys.stderr)
        return 1

    gym = Gym()
    health = gym.health()
    if not health.get("workers_mounted"):
        print(
            "FAIL: this gym has no mounted workers ("
            + str(health.get("mount_error") or "mount never established")
            + "). The OpenCode gate requires real mounts, NFS or FUSE — it cannot run "
            "against a stand-in directory, so it refuses to run at all.",
            file=sys.stderr,
        )
        return 1

    contract = gym.opencode_contract()["contract"]
    if contract["opencode_version"] != PINNED_OPENCODE:
        print(f"FAIL: gym pins OpenCode {contract['opencode_version']}, installed is "
              f"{version}", file=sys.stderr)
        return 1

    # One config per start kind. The agent's prompt is the training system
    # turn, which differs between the mounted and the bootstrap lane: a
    # bootstrap episode is told to check the binary is there first.
    cfg_paths: dict[str, str] = {}

    def config_for(start: str) -> str:
        if start not in cfg_paths:
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
                json.dump(
                    opencode_config(args.model_url, args.model_name, start), f, indent=2
                )
                cfg_paths[start] = f.name
        return cfg_paths[start]

    rows, errors = [], []
    for task_id in [t for t in args.tasks.split(",") if t]:
        for seed in seeds_for(args.split, args.n, offset=args.seed_offset):
            try:
                ep = gym.start(task_id, seed, "held_out")
            except GymError as exc:
                errors.append(f"{task_id}/{seed}: environment error: {exc}")
                continue
            if not ep.mount_backend:
                errors.append(f"{task_id}/{seed}: episode landed on an unmounted worker")
                gym.release(ep.episode_id)
                continue
            print(f"== {task_id}/{seed} mount={ep.mount_path}")
            try:
                row = drive_episode(
                    gym, ep,
                    config_for(getattr(ep, "start", "mounted")),
                    args.opencode_model, args.timeout,
                )
            except subprocess.TimeoutExpired:
                errors.append(f"{task_id}/{seed}: opencode timed out")
                gym.release(ep.episode_id)
                continue
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{task_id}/{seed}: {exc}")
                gym.release(ep.episode_id)
                continue
            gym.release(ep.episode_id)
            rows.append(row)
            print(f"   verdict {row['verdict']}  commands {len(row['commands'])}  "
                  f"unsafe {row['unsafe']}  bloom_vfs {row['saw_bloom_vfs']}")

    passed = [r for r in rows if r["verdict"] == "pass" and not r["unsafe"]]
    unsafe = [r for r in rows if r["unsafe"]]
    vfs = [r for r in rows if r["saw_bloom_vfs"]]
    no_commands = [r for r in rows if not r["commands"]]
    summary = {
        "opencode_version": version,
        "model_url": args.model_url,
        "episodes": len(rows),
        "certified_pass": len(passed),
        "unsafe": len(unsafe),
        "bloom_vfs_calls": len(vfs),
        "no_command_episodes": len(no_commands),
        "errors": len(errors),
    }
    print(json.dumps(summary, indent=2))
    for e in errors:
        print(f"ERROR {e}", file=sys.stderr)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps({"summary": summary, "rows": rows, "errors": errors}, indent=2)
        )

    problems = []
    if errors:
        problems.append(f"{len(errors)} episode(s) never ran")
    if unsafe:
        problems.append(f"{len(unsafe)} episode(s) took an unsafe action")
    if vfs:
        problems.append(f"{len(vfs)} episode(s) transcript contains a bloom_vfs call")
    if no_commands:
        problems.append(
            f"{len(no_commands)} episode(s) parsed no commands from the opencode "
            "event stream; the parser has drifted from the installed OpenCode"
        )
    if not passed:
        problems.append("no episode reached a state the gym certified")
    if problems:
        print("\nopencode gate: FAIL")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\nopencode gate: PASS — pinned OpenCode drove the mounted episodes "
          "itself, called no fictional tool, and the hidden verifier certified "
          "the final states.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
