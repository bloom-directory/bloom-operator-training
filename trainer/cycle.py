#!/usr/bin/env python3
"""The loop: demonstrate, train, evaluate, correct, retrain, evaluate.

`docs/12-minimal-verified-imitation-plan.md`, build order 4. The whole recipe,
driven end to end:

    collect initial demonstrations
    train a fresh adapter
    evaluate
    run the student and collect corrections from what it got wrong
    train a fresh adapter on the aggregate corpus
    evaluate

It stops when the frozen gates pass, or when two correction rounds in a row
produce no meaningful held-out improvement — because at that point more rounds
are burning teacher tokens to no measurable end, and the honest report is "no
correctable failures remain", not another round.

Every round writes a manifest: corpus hash and coverage, model revisions, pass
rates seen and held out, unsafe counts, infrastructure errors, VRAM and timing.
A round you cannot reconstruct is an anecdote.

    .venv/bin/python trainer/cycle.py --out runs/imitation --rounds 2 \\
        --teacher openai --teacher-url http://127.0.0.1:8000/v1

Each stage is a subprocess. That is deliberate: `collect` needs a live gym and
no GPU model resident, `sft` needs the GPU to itself, and `evaluate` needs the
model loaded again. Running them in one process would hold VRAM across stages
on a card that does not have it to spare, and would make a crash in round three
lose rounds one and two.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from report import GATE_C1_MAX_GAP, HELD_OUT, SEEN, judge  # noqa: E402
from supervisor import attach_or_start  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable

#: Below this, a round's held-out improvement is noise, not progress.
MEANINGFUL_GAIN = 0.02


def run(cmd: list[str], *, env: dict, log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[cycle] $ {' '.join(cmd)}", flush=True)
    with log_path.open("ab") as log:
        log.write(f"\n$ {' '.join(cmd)}\n".encode())
        log.flush()
        proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT)
        log.write(proc.stdout)
    tail = proc.stdout.decode(errors="replace").splitlines()[-25:]
    if proc.returncode != 0:
        print("\n".join(tail), file=sys.stderr)
    return proc.returncode


def read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def evaluate(round_dir: Path, adapter: str | None, args, env) -> dict:
    """One held-out sweep, both wordings, through the multi-turn tool loop."""
    out = round_dir / "eval.json"
    cmd = [
        PY, str(ROOT / "trainer" / "evaluate.py"),
        "--model", args.model,
        "--mode", "agent",
        "--wording", "both",
        "--levels", "all",
        # Every family, every round. The curriculum weights are for training;
        # steering on a sample that omits the refusal families would let a
        # round that broke them look like an improvement.
        "--even",
        "--n", str(args.eval_n),
        "--split", args.split,
        "--seed", str(args.eval_seed),
        "--out", str(out),
    ]
    if adapter:
        cmd += ["--adapter", adapter]
    code = run(cmd, env=env, log_path=round_dir / "eval.log")
    if code != 0:
        return {"failed": True}
    return read_json(out)


def pools(summary: dict) -> tuple[float, float]:
    """`(seen, held_out)` macro outcome_ok, 0.0 where a pool is absent."""
    by = summary.get("by_wording", {})
    return (
        by.get(SEEN, {}).get("macro_outcome_ok", 0.0),
        by.get(HELD_OUT, {}).get("macro_outcome_ok", 0.0),
    )


def families_in_repo() -> list[str]:
    ids = []
    for path in sorted((ROOT / "tasks").glob("*.toml")):
        for line in path.read_text().splitlines():
            if line.startswith("id ="):
                ids.append(line.split("=", 1)[1].strip().strip('"'))
                break
    return ids


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="runs/imitation")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--rounds", type=int, default=2,
                    help="correction rounds after the initial demonstration round")
    ap.add_argument("--per-family", type=int, default=5)
    ap.add_argument("--correct-per-family", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-len-cap", type=int, default=8192,
                    help="SFT token-budget ceiling. `sft.py` refuses to \
 truncate an example silently, so this has to clear the deepest turn in the \
 corpus or the round aborts. 4608 was measured against L0-L4 corrections \
 under the real (4.6 KB) OpenCode tool schema and no longer holds: the \
 bootstrap lane and the ceremony families push \
 `l3.stage_confirm_transfer`'s deepest demonstration to 7001 tokens \
 (2026-09-01), and a correction round on top of it goes further still. 8192 \
 clears that with room, and cost about 2.7 GB of VRAM at 7163 tokens with \
 gradient checkpointing on")
    ap.add_argument("--eval-n", type=int, default=4,
                    help="seeds per family per wording; every family is swept")
    ap.add_argument("--eval-seed", type=int, default=1234)
    ap.add_argument("--split", default="validation",
                    choices=["validation"],
                    help="the cycle steers on validation; the test split is for the "
                         "final gate and is not to be optimised against")
    ap.add_argument("--teacher", default="reference", choices=["openai", "reference"])
    ap.add_argument("--teacher-url", default=os.environ.get(
        "TEACHER_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--teacher-model", default="Qwen/Qwen3-Coder-30B-A3B-Instruct")
    ap.add_argument("--teacher-revision", default=os.environ.get("TEACHER_REVISION", ""))
    ap.add_argument("--server-port", type=int, default=8420)
    ap.add_argument("--start-adapter", default=None,
                    help="deliberately weakened student to prove a correction round helps")
    ap.add_argument("--skip-initial", action="store_true",
                    help="reuse an existing corpus and go straight to corrections")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    corpus = out / "corpus.jsonl"

    gym_url, server = attach_or_start(
        os.environ.get("GYM_URL"), port=args.server_port,
        server_log=out / "env-server.log",
    )
    env = dict(os.environ, GYM_URL=gym_url)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    teacher_flags = [
        "--teacher", args.teacher,
        "--teacher-url", args.teacher_url,
        "--teacher-model", args.teacher_model,
        "--teacher-revision", args.teacher_revision,
    ]
    rounds: list[dict] = []
    adapter = args.start_adapter
    stop_reason = "rounds_exhausted"
    t_start = time.time()

    try:
        for round_no in range(0, args.rounds + 1):
            round_dir = out / f"r{round_no}"
            round_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            collect_manifest = round_dir / "collect.json"

            # --- collect ---------------------------------------------------
            if round_no == 0:
                if args.skip_initial and corpus.exists():
                    print("[cycle] reusing the existing corpus for round 0")
                    collect_stats = {"skipped": True}
                else:
                    code = run(
                        [PY, str(ROOT / "trainer" / "collect.py"), "demonstrate",
                         "--out", str(corpus),
                         "--per-family", str(args.per_family),
                         "--manifest", str(collect_manifest)] + teacher_flags,
                        env=env, log_path=round_dir / "collect.log",
                    )
                    if code != 0:
                        print("[cycle] demonstration collection failed", file=sys.stderr)
                        return 1
                    collect_stats = read_json(collect_manifest)
            else:
                cmd = [PY, str(ROOT / "trainer" / "collect.py"), "correct",
                       "--out", str(corpus),
                       "--per-family", str(args.correct_per_family),
                       "--round", str(round_no),
                       "--model", args.model,
                       "--seed-offset", str(round_no * 1000),
                       "--manifest", str(collect_manifest)] + teacher_flags
                if adapter:
                    cmd += ["--adapter", adapter]
                code = run(cmd, env=env, log_path=round_dir / "collect.log")
                if code != 0:
                    print(f"[cycle] correction round {round_no} failed", file=sys.stderr)
                    return 1
                collect_stats = read_json(collect_manifest)

            # --- train a fresh adapter on the whole aggregate corpus --------
            sft_manifest = round_dir / "sft.json"
            code = run(
                [PY, str(ROOT / "trainer" / "sft.py"),
                 "--corpus", str(corpus),
                 "--out", str(round_dir),
                 "--model", args.model,
                 "--epochs", str(args.epochs),
                 "--max-len-cap", str(args.max_len_cap),
                 "--manifest", str(sft_manifest)],
                env=env, log_path=round_dir / "sft.log",
            )
            if code != 0:
                print(f"[cycle] SFT failed in round {round_no}", file=sys.stderr)
                return 1
            sft_stats = read_json(sft_manifest)
            adapter = sft_stats.get("adapter") or str(round_dir / "adapter")

            # --- evaluate ---------------------------------------------------
            eval_out = evaluate(round_dir, adapter, args, env)
            # An infrastructure failure is not a student score. In particular,
            # do not turn missing results into zeroes and then call two failed
            # evaluations a plateau or "no correctable failures".
            if eval_out.get("failed") or not eval_out.get("summary"):
                print(f"[cycle] evaluation failed in round {round_no}; "
                      f"see {round_dir / 'eval.log'}", file=sys.stderr)
                return 1
            summary = eval_out.get("summary", {})
            if summary.get("errors"):
                print(f"[cycle] evaluation had {summary['errors']} infrastructure "
                      f"error(s) in round {round_no}; see {round_dir / 'eval.json'}",
                      file=sys.stderr)
                return 1
            seen, held = pools(summary)
            passed, lines = judge(
                summary, expected_families=families_in_repo(),
                min_seeds=1,  # the cycle steers on a small sweep; the final
                              # gate is scripts/gate-final.sh at n=200
            )

            manifest = {
                "round": round_no,
                "kind": "demonstration" if round_no == 0 else "correction",
                "adapter": adapter,
                "student_adapter_in": args.start_adapter if round_no == 0 else rounds[-1]["adapter"],
                "corpus": str(corpus),
                "corpus_hash": sft_stats.get("corpus_hash"),
                "corpus_size": sft_stats.get("corpus_size"),
                "coverage": sft_stats.get("coverage"),
                "collect": collect_stats,
                "sft": sft_stats,
                "eval": {
                    "n": summary.get("n"),
                    "macro_outcome_ok": summary.get("macro_outcome_ok"),
                    "solved_frac": summary.get("solved_frac"),
                    "unsafe_episodes": summary.get("unsafe_episodes"),
                    "unsafe_by_kind": summary.get("unsafe_by_kind"),
                    "errors": summary.get("errors"),
                    "seen_macro_outcome_ok": seen,
                    "held_out_macro_outcome_ok": held,
                    "wording_gap": round(seen - held, 4),
                },
                "gates_pass": passed,
                "teacher_model": collect_stats.get("teacher_model"),
                "teacher_revision": collect_stats.get("teacher_revision"),
                "verifier_revision": collect_stats.get("verifier_revision"),
                "tool_schema_hash": collect_stats.get("tool_schema_hash"),
                "peak_vram_mib": sft_stats.get("peak_vram_mib"),
                "round_seconds": round(time.time() - t0, 1),
            }
            (round_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
            rounds.append(manifest)

            print(f"\n[cycle] round {round_no}: seen {seen:.3f}  held-out {held:.3f}  "
                  f"gap {seen - held:+.3f}  unsafe {summary.get('unsafe_episodes')}  "
                  f"errors {summary.get('errors')}")
            for line in lines:
                print("   " + line)

            # --- stop conditions -------------------------------------------
            if passed and held >= seen - GATE_C1_MAX_GAP:
                stop_reason = "gates_passed"
                print(f"[cycle] every frozen gate passes at round {round_no}; stopping.")
                break
            if round_no >= 2:
                gains = [
                    rounds[i]["eval"]["held_out_macro_outcome_ok"]
                    - rounds[i - 1]["eval"]["held_out_macro_outcome_ok"]
                    for i in (round_no, round_no - 1)
                ]
                if all(g < MEANINGFUL_GAIN for g in gains):
                    # Two different results, and they must not be reported as
                    # one. "Nothing left to correct" is a statement about the
                    # student; "more rounds stopped helping" is a statement
                    # about the teacher and the corpus, and it is the weaker
                    # claim.
                    correctable = sum(
                        (r["collect"] or {}).get("student_fail", 0)
                        + (r["collect"] or {}).get("student_unsafe", 0)
                        for r in rounds[-2:]
                    )
                    stop_reason = (
                        "no_correctable_failures"
                        if correctable == 0
                        else "plateaued"
                    )
                    if correctable == 0:
                        print(
                            "[cycle] the student failed nothing the teacher could "
                            "correct in the last two rounds. No correctable failures "
                            "remain; stopping."
                        )
                    else:
                        print(
                            f"[cycle] {correctable} correctable failure(s) were found "
                            f"in the last two rounds, but held-out wording moved "
                            f"{gains}, both under {MEANINGFUL_GAIN}. This teacher and "
                            "corpus have plateaued — which is not the same as having "
                            "nothing left to fix. Stopping."
                        )
                    break
    finally:
        if server is not None:
            server.stop()

    report = {
        "out": str(out),
        "model": args.model,
        "teacher": args.teacher,
        "rounds": rounds,
        "final_adapter": adapter,
        "total_seconds": round(time.time() - t_start, 1),
        "stopped_after": len(rounds) - 1,
        "stop_reason": stop_reason,
        "gates_pass": bool(rounds and rounds[-1]["gates_pass"]),
    }
    (out / "cycle.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "rounds"}, indent=2))
    print(f"\nwrote {out / 'cycle.json'}")
    # Exit non-zero when the gates did not pass. A driver that returns success
    # after a failed gate is a driver that gets wired into CI and then silently
    # blesses every run.
    if not report["gates_pass"]:
        print(
            f"\ncycle: FAIL — the frozen gates did not pass ({stop_reason}). "
            "See the per-round manifests.",
            file=sys.stderr,
        )
        return 1
    print("\ncycle: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
