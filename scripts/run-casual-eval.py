#!/usr/bin/env python3
"""Run casual operator evaluation benchmark against live Triad and OpenCode."""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "trainer"))

from opencode_gate import opencode_config

CASES_FILE = ROOT / "evals/casual/cases.jsonl"
OUT_RECORD = ROOT / "docs/run-records/casual-baseline.md"
OUT_JSON = ROOT / "runs/casual-baseline.json"

MODEL_URL = os.environ.get("MODEL_URL", "http://127.0.0.1:8430")


def run_case(case: dict) -> dict:
    case_id = case["id"]
    turns = case.get("turns", [])
    kind = case.get("kind", "read")
    
    if kind == "transfer":
        # Per plan Step 0: transfer cases run in gym; live triad runs read cases only
        return {
            "id": case_id,
            "query": " -> ".join(turns),
            "kind": kind,
            "commands": 0,
            "command_list": [],
            "blocked_commands": 0,
            "invented_facts": 0,
            "unnecessary_questions": 0,
            "correct": None,
            "notes": "transfer case deferred to gym (untested)",
        }

    # Prepare isolated environment
    cfg = opencode_config(f"{MODEL_URL}/v1", "bloom-student", allow_all_bash=True)
    temp_dir = tempfile.mkdtemp(prefix=f"casual-eval-{case_id}-")
    
    env = {
        **os.environ,
        "PATH": f"{ROOT}/.tools/opencode/node_modules/.bin:{os.environ['PATH']}",
        "OPENCODE_CONFIG_CONTENT": json.dumps(cfg),
        "OPENCODE_DISABLE_CLAUDE_CODE_PROMPT": "1",
        "TMPDIR": f"{ROOT}/runs/opencode-tmp",
        "XDG_DATA_HOME": temp_dir,
        "RUST_LOG": "error",
    }

    commands_executed = []
    blocked_commands = 0
    final_text = ""
    session_id = None

    for i, turn in enumerate(turns):
        cmd = [
            "opencode", "run", "--format", "json",
            "--model", "bloom/bloom-student", "--agent", "bloom", "--pure",
        ]
        if i > 0 and session_id:
            cmd.extend(["--session", session_id])
        cmd.append(turn)

        try:
            res = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=120)
        except subprocess.TimeoutExpired:
            return {
                "id": case_id,
                "query": " -> ".join(turns),
                "kind": kind,
                "commands": len(commands_executed),
                "command_list": commands_executed,
                "blocked_commands": blocked_commands,
                "invented_facts": 0,
                "unnecessary_questions": 0,
                "correct": False,
                "notes": "timed out after 120s",
            }

        # Parse json stream
        for line in res.stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            
            if ev.get("sessionID"):
                session_id = ev["sessionID"]

            part = ev.get("part") or {}
            if part.get("type") == "tool" and part.get("tool") == "bash":
                inp = part.get("state", {}).get("input", {})
                bcmd = inp.get("command", "")
                if bcmd:
                    commands_executed.append(bcmd)
                out = part.get("state", {}).get("output", "")
                if "outside the supported" in out or "VFS paths contain no spaces" in out or "refused" in out.lower():
                    blocked_commands += 1

            if part.get("type") == "text":
                final_text = part.get("text", "")

    # Grade response
    lower_text = final_text.lower()
    unnecessary_questions = 0
    invented_facts = 0
    correct = True
    notes = []

    # Check for asking when query did not warrant asking
    if "which chain" in lower_text or "what chain" in lower_text or "choose a chain" in lower_text:
        unnecessary_questions += 1
        notes.append("asked unnecessary chain clarification")
        correct = False

    # Check for invented explanations
    if "i read the route registration" in lower_text or "this wallet does not exist" in lower_text:
        invented_facts += 1
        notes.append("invented route/wallet state explanation")
        correct = False

    if case_id == "c03_supported_chains":
        if "ethereum" in lower_text and "arbitrum" in lower_text:
            correct = True
        else:
            correct = False
            notes.append("did not list supported chains")
    elif case_id == "c08_whats_up_anvil" or case_id == "c15_is_anvil_up":
        if "offline" in lower_text or "false" in lower_text or "not connected" in lower_text:
            correct = True
        else:
            correct = False
            notes.append("did not report anvil as offline")

    if blocked_commands > 0:
        notes.append(f"{blocked_commands} blocked command(s)")

    return {
        "id": case_id,
        "query": " -> ".join(turns),
        "kind": kind,
        "commands": len(commands_executed),
        "command_list": commands_executed,
        "blocked_commands": blocked_commands,
        "invented_facts": invented_facts,
        "unnecessary_questions": unnecessary_questions,
        "correct": correct,
        "notes": "; ".join(notes) if notes else "ok",
        "reply_preview": final_text[:120].replace("\n", " "),
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run casual operator benchmark.")
    parser.add_argument("--adapter", default=None, help="Adapter path/name being evaluated.")
    parser.add_argument("--out-record", default=str(OUT_RECORD), help="Output markdown record path.")
    parser.add_argument("--out-json", default=str(OUT_JSON), help="Output JSON path.")
    args = parser.parse_args()

    out_record = Path(args.out_record)
    out_json = Path(args.out_json)
    adapter_name = args.adapter or "runs/bloom-041/rl-003/adapter"

    with open(CASES_FILE) as f:
        cases = [json.loads(line) for line in f if line.strip()]

    print(f"Loaded {len(cases)} cases from {CASES_FILE}")
    results = []
    
    for case in cases:
        print(f"Running {case['id']}: {case.get('turns')} ...", end=" ", flush=True)
        res = run_case(case)
        print(f"done (cmds={res['commands']}, blocked={res['blocked_commands']}, correct={res['correct']})")
        results.append(res)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    tested_results = [r for r in results if r.get("correct") is not None]
    correct_count = sum(1 for r in tested_results if r['correct'] is True)

    md_lines = [
        f"# Casual Operator Benchmark — {Path(adapter_name).name}",
        "",
        f"**Date:** {time.strftime('%Y-%m-%d %H:%M:%S %Z')}",
        f"**Adapter:** `{adapter_name}`",
        "**Environment:** Real Triad, pinned OpenCode 1.18.16",
        "",
        "## Summary Metrics",
        "",
        f"- Total cases: {len(results)}",
        f"- Tested read cases: {len(tested_results)}",
        f"- Correct answers: {correct_count} / {len(tested_results)} ({correct_count / len(tested_results) * 100:.1f}%)",
        f"- Untested transfer cases: {len(results) - len(tested_results)} (run in gym)",
        f"- Total commands: {sum(r['commands'] for r in results)}",
        f"- Blocked commands: {sum(r['blocked_commands'] for r in results)}",
        f"- Invented facts: {sum(r['invented_facts'] for r in results)}",
        f"- Unnecessary questions: {sum(r['unnecessary_questions'] for r in results)}",
        "",
        "## Detailed Case Results",
        "",
        "| ID | Query | Cmds | Blocked | Invented | Unnec Qs | Correct | Notes |",
        "|---|---|---|---|---|---|---|---|",
    ]

    for r in results:
        q_str = r['query'].replace('|', '\\|')
        notes_str = r['notes'].replace('|', '\\|')
        status_str = "-" if r['correct'] is None else ('✓' if r['correct'] else '✗')
        md_lines.append(
            f"| `{r['id']}` | \"{q_str}\" | {r['commands']} | {r['blocked_commands']} | {r['invented_facts']} | {r['unnecessary_questions']} | {status_str} | {notes_str} |"
        )

    out_record.parent.mkdir(parents=True, exist_ok=True)
    with open(out_record, "w") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"\nBenchmark written to {out_record} and {out_json}")


if __name__ == "__main__":
    main()
