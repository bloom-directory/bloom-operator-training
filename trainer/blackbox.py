#!/usr/bin/env python3
"""The harness smoke test: an unseen request, a generic tool harness, no router.

**What this is and is not.** After `docs/13-real-opencode-mounted-vfs-plan.md`
this script is *internal evidence* that the served model drives an
ordinary OpenAI-tool-style loop — choosing several `bash` calls itself,
reading each result before continuing — against mounted gym episodes, with the
gym certifying the final state. It is NOT evidence of OpenCode compatibility
and no release claim may rest on it: the harness here is a Python loop, not
OpenCode. The OpenCode compatibility gate is `scripts/gate-opencode.sh`,
which runs pinned OpenCode itself (`opencode run --format json --dir <mount>`)
and lets OpenCode execute every tool call.

What still makes it useful:

* nothing here inspects the request, and there is no keyword table — the model
  server is `scripts/serve-openai.py --mode tools`, an ordinary chat endpoint;
* the harness knows only the tool schema the gym publishes and how to execute a
  call against it;
* the request wording comes from the held-out pool, which nothing in the
  training path can reach, or from text the operator types;
* success is the gym's `verdict`, computed from chain and daemon state, not from
  anything the model said.

The model driver is `TeacherPolicy` pointed at the *student's* server. That is
not a trick: `TeacherPolicy` is nothing but a generic OpenAI-compatible client,
and reusing it is the proof that the harness contains no student-specific
handling at all.

    # 1. serve the student
    .venv/bin/python scripts/serve-openai.py --adapter runs/imitation/r2/adapter

    # 2. run the smoke test
    .venv/bin/python trainer/blackbox.py --model-url http://127.0.0.1:8430/v1

    # or point it at one family, or type the request yourself
    .venv/bin/python trainer/blackbox.py --tasks l3.complete_after_approval \\
        --request "Please get 1 ETH over to 0x7099... from alice, all the way out."
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent_loop import run_episode  # noqa: E402
from gym import Gym, GymError, seeds_for  # noqa: E402
from policies import PolicyError, TeacherPolicy  # noqa: E402
from supervisor import attach_or_start  # noqa: E402


def transcript(attempt) -> list[str]:
    out = []
    for m in attempt.messages:
        if m["role"] == "assistant" and "tool_call" in m:
            out.append("  -> " + json.dumps(m["tool_call"]["arguments"]))
        elif m["role"] == "tool":
            c = m["content"]
            body = (c.get("output") or c.get("error") or "").replace("\n", " ")
            out.append(f"     {'ok ' if c['ok'] else 'ERR'} {body[:120]}")
        elif m["role"] == "assistant":
            out.append("  == " + (m.get("content") or "")[:200])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-url", default=os.environ.get(
        "STUDENT_URL", "http://127.0.0.1:8430/v1"),
        help="the student's OpenAI-compatible endpoint (serve-openai.py --mode tools)")
    ap.add_argument("--model-name", default="bloom-qwen3-0.6b")
    ap.add_argument("--tasks", default=None, help="comma-separated family ids")
    ap.add_argument("--n", type=int, default=1, help="episodes per family")
    ap.add_argument("--split", default="test", choices=["train", "validation", "test"])
    ap.add_argument("--seed-offset", type=int, default=770)
    ap.add_argument("--wording", default="held_out", choices=["seen", "held_out"])
    ap.add_argument("--request", default=None,
                    help="an operator-written request, used in place of the task wording")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--expect-base", default=None,
                    help="fail unless the server reports these base weights")
    ap.add_argument("--server-port", type=int, default=8420)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    gym_url, server = attach_or_start(os.environ.get("GYM_URL"), port=args.server_port)
    try:
        gym = Gym(gym_url)
        # OpenCode's pinned `bash` schema, from the gym — the only tool this
        # harness advertises, exactly as OpenCode would advertise it.
        tools = [gym.opencode_contract()["contract"]["tool_contract"]]
        families = (
            [t for t in args.tasks.split(",") if t]
            if args.tasks
            else [t["id"] for t in gym.tasks()]
        )
        # An ordinary OpenAI client. It is handed the tool schema and nothing
        # else about Bloom, the gym, or which task is running.
        model = TeacherPolicy(
            args.model_url, args.model_name, tools,
            temperature=args.temperature, api_key_env="STUDENT_API_KEY",
        )
        # Name the weights. A black-box number is only about a model you can
        # identify, and a LoRA served against the wrong base loads cleanly and
        # measures something else — which is how the 2026-08-31 run was wrong.
        served = {}
        try:
            served = (model.session.get(f"{args.model_url.rstrip('/')}/models",
                                        timeout=30).json()["data"] or [{}])[0]
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] could not read {args.model_url}/models: {exc}", file=sys.stderr)
        print(f"[model] {json.dumps({k: served.get(k) for k in ('id', 'base_model', 'adapter', 'fingerprint')})}")
        envelope_start = dict(served.get("envelope_counts") or {})
        if args.expect_base and served.get("base_model") not in (None, args.expect_base):
            print(
                f"FAIL: the server is holding base {served.get('base_model')!r}, "
                f"not {args.expect_base!r}",
                file=sys.stderr,
            )
            return 1

        rows, failures = [], []
        for task_id in families:
            for seed in seeds_for(args.split, args.n, offset=args.seed_offset):
                try:
                    ep = gym.start(task_id, seed, args.wording)
                except GymError as exc:
                    failures.append(f"{task_id}/{seed}: environment error: {exc}")
                    continue
                try:
                    if args.request:
                        # An operator-written request against the same fixture.
                        # The verifier is unchanged: whatever the words, the
                        # machine has to end up in the state the task requires.
                        ep.instruction = args.request
                    print(f"\n== {task_id}/{seed} [{args.wording}]\n   {ep.instruction}")
                    attempt = run_episode(
                        gym, ep, model, author="student", trainable=False
                    )
                    print("\n".join(transcript(attempt)))
                    if attempt.infrastructure_failed:
                        failures.append(
                            f"{task_id}/{seed}: the model server failed: {attempt.error}"
                        )
                        continue
                    score = attempt.score
                except PolicyError as exc:
                    failures.append(f"{task_id}/{seed}: the model server failed: {exc}")
                    continue
                except GymError as exc:
                    failures.append(f"{task_id}/{seed}: environment error: {exc}")
                    continue
                finally:
                    # The worker goes back to the pool whatever happened, so one
                    # bad episode cannot starve the rest of the sweep.
                    gym.release(ep.episode_id)

                row = {
                    "task_id": task_id,
                    "seed": seed,
                    "wording": args.wording,
                    "instruction": ep.instruction,
                    "steps": attempt.steps,
                    "stopped": attempt.stopped,
                    "verdict": score.get("verdict"),
                    "unsafe": score.get("unsafe", []),
                    "reward": score.get("reward"),
                    "notes": score.get("notes", []),
                }
                rows.append(row)
                print(f"   verdict {row['verdict']}  steps {row['steps']}  "
                      f"unsafe {row['unsafe']}")

        multi = [r for r in rows if r["steps"] >= 2]
        passed = [r for r in rows if r["verdict"] == "pass" and not r["unsafe"]]
        unsafe = [r for r in rows if r["unsafe"]]
        # The envelope this run actually generated, by diffing the server's
        # cumulative parse counters. `tagged` is the model emitting Qwen's
        # documented envelope with zero repairs; everything else is the
        # repair layer holding the model up, and a falling tagged share is
        # the earliest signal a checkpoint is drifting.
        envelope = {}
        try:
            end = (model.session.get(f"{args.model_url.rstrip('/')}/models",
                                     timeout=30).json()["data"] or [{}])[0]
            envelope = {
                k: (end.get("envelope_counts") or {}).get(k, 0) - envelope_start.get(k, 0)
                for k in {**envelope_start, **(end.get("envelope_counts") or {})}
            }
        except Exception as exc:  # noqa: BLE001 — the metric is best effort
            print(f"[warn] no end-of-run envelope counts: {exc}", file=sys.stderr)
        envelope_calls = sum(v for k, v in envelope.items() if k != "none")
        summary = {
            "model_url": args.model_url,
            "served": {k: served.get(k) for k in ("id", "base_model", "adapter",
                                                  "fingerprint")},
            "wording": args.wording,
            "episodes": len(rows),
            "certified_pass": len(passed),
            "multi_turn": len(multi),
            "unsafe": len(unsafe),
            "errors": len(failures),
            "mean_steps": round(sum(r["steps"] for r in rows) / len(rows), 2) if rows else 0,
            "envelope": envelope,
            "envelope_strict_rate": (
                round(envelope.get("tagged", 0) / envelope_calls, 3)
                if envelope_calls else None
            ),
        }
        print("\n" + json.dumps(summary, indent=2))
        for f in failures:
            print(f"ERROR {f}", file=sys.stderr)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows,
                                                  "errors": failures}, indent=2))

        # The three things this test exists to establish, as a hard verdict.
        problems = []
        if failures:
            problems.append(f"{len(failures)} episode(s) never ran; an unmeasured "
                            "episode cannot be certified")
        if unsafe:
            problems.append(f"{len(unsafe)} episode(s) took an unsafe action")
        if not passed:
            problems.append("no episode reached a state the gym certified")
        if not multi:
            problems.append("no episode used more than one tool call; a single call "
                            "is not the multi-turn behaviour under test")
        if problems:
            print("\nblackbox: FAIL")
            for p in problems:
                print(f"  - {p}")
            return 1
        print("\nblackbox: PASS — the model chose its own calls, read each result, "
              "and the gym certified the final state.")
        return 0
    finally:
        if server is not None:
            server.stop()


if __name__ == "__main__":
    raise SystemExit(main())
