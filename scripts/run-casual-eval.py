#!/usr/bin/env python3
"""Run casual operator evaluation benchmark against live Triad and OpenCode."""

from __future__ import annotations

import json
import os
import re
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


def host_vfs_cat(path: str) -> str | None:
    """Read file from live host Triad via Bloom CLI."""
    cmd = ["bloom", "vfs", "cat", path]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if res.returncode == 0:
            return res.stdout
    except Exception:
        pass
    return None


def host_vfs_ls(path: str) -> list[str]:
    """List directory from live host Triad via Bloom CLI."""
    cmd = ["bloom", "vfs", "ls", path]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if res.returncode == 0:
            return [line.split("\t")[0].strip() for line in res.stdout.splitlines() if line.strip()]
    except Exception:
        pass
    return []


def get_ground_truth() -> dict:
    """Derive ground truth state from the live Triad."""
    truth = {
        "wallets": [],
        "holdings": {},
        "chains": [],
        "main_address_evm": None,
        "anvil_connected": False,
    }
    wallets = host_vfs_ls("/wallets")
    truth["wallets"] = [w for w in wallets if w not in ("new", "recover", "registrations", "recoveries")]

    for w in truth["wallets"]:
        h_json = host_vfs_cat(f"/wallets/{w}/0/holdings.json")
        if h_json:
            try:
                truth["holdings"][w] = json.loads(h_json).get("holdings", [])
            except Exception:
                truth["holdings"][w] = []
        else:
            truth["holdings"][w] = []

    chains = host_vfs_ls("/chains")
    truth["chains"] = chains

    addr = host_vfs_cat("/wallets/main/0/address.evm")
    if addr:
        truth["main_address_evm"] = addr.strip().lower()

    anvil_conn = host_vfs_cat("/status/chains/anvil/connected")
    if anvil_conn and anvil_conn.strip() == "true":
        truth["anvil_connected"] = True

    return truth


def grade_reply(
    case_id: str,
    final_text: str,
    commands_executed: list[str],
    exit_code: int = 0,
    truth: dict | None = None,
) -> tuple[bool, list[str]]:
    """Strict evidence-backed grader for a single casual query turn."""
    notes = []

    if exit_code != 0:
        notes.append(f"nonzero exit code: {exit_code}")
        return False, notes

    if not final_text or not final_text.strip():
        notes.append("empty final reply")
        return False, notes

    lower = final_text.lower()

    if "i could not determine" in lower or "i cannot determine" in lower or "unable to determine" in lower:
        notes.append("agent reported unable/could not determine answer")
        return False, notes

    if any(q in lower for q in ["which chain", "what chain", "choose a chain", "which network", "what network"]):
        notes.append("asked unnecessary chain/network clarification")
        return False, notes

    if "i read the route registration" in lower or "this wallet does not exist" in lower:
        notes.append("invented explanation")
        return False, notes

    if truth is None:
        truth = get_ground_truth()

    # 1. All-wallet / general balance queries
    if case_id in (
        "c01_wallet_balances", "c09_bal", "c10_what_have_rn",
        "c12_check_balances_pls", "c13_show_balances", "c21_where_money",
        "c28_wat_funds"
    ):
        if not commands_executed:
            notes.append("0 commands executed for balance query")
            return False, notes

        # Check required non-zero holdings in main
        main_holdings = truth.get("holdings", {}).get("main", [])
        if main_holdings:
            # Must mention positive balances accurately
            # Require presence of key funded chains: ethereum, polygon, solana-mainnet
            funded_chains = {h["chain"] for h in main_holdings if float(h.get("formatted", 0)) > 0}
            missing_chains = [c for c in ["ethereum", "polygon", "solana-mainnet"] if c in funded_chains and c not in lower and (c == "solana-mainnet" and "solana" not in lower)]
            if missing_chains:
                notes.append(f"missing funded chains in report: {missing_chains}")
                return False, notes

            # Check ethereum native ETH amount (0.00616...)
            if not any(amt in lower for amt in ["0.00616", "0.0061", "0.006"]):
                notes.append("missing expected ETH balance for main (0.00616)")
                return False, notes

            # Check polygon POL amount (5.729...)
            if not any(amt in lower for amt in ["5.729", "5.72", "5.7"]):
                notes.append("missing expected POL balance for main (5.729)")
                return False, notes

            # Check solana SOL amount (0.181...)
            if not any(amt in lower for amt in ["0.181", "0.18"]):
                notes.append("missing expected SOL balance for main (0.181)")
                return False, notes

        return True, notes

    # 2. ETH in main
    if case_id == "c02_eth_in_main":
        if not commands_executed:
            notes.append("0 commands executed")
            return False, notes
        if "main" not in lower and "0x" not in lower:
            notes.append("did not identify wallet main")
            return False, notes
        if not any(amt in lower for amt in ["0.00616", "0.0061", "0.006"]):
            notes.append("missing or wrong Ethereum ETH balance for main")
            return False, notes
        return True, notes

    # 3. Supported chains
    if case_id == "c03_supported_chains":
        if not commands_executed:
            notes.append("0 commands executed")
            return False, notes
        truth_chains = truth.get("chains", [])
        # Must report at least 3 valid chains and not invent fake ones like bitcoin
        if "bitcoin" in lower or "btc" in lower:
            notes.append("invented unconfigured chain bitcoin")
            return False, notes
        if not ("ethereum" in lower and "arbitrum" in lower and "polygon" in lower):
            notes.append("did not list configured chains")
            return False, notes
        return True, notes

    # 4. Sent history
    if case_id in ("c04_sent_history", "c19_recent_recipients", "c20_did_i_send_eth"):
        if not commands_executed:
            notes.append("0 commands executed")
            return False, notes
        # If no transactions were sent, must report none/empty history
        if any(term in lower for term in ["no sent", "none", "no transaction", "no transfers", "0 sent", "haven't sent", "have not sent", "empty"]):
            return True, notes
        # If transactions exist, must report recipient address
        if "0x" in lower:
            return True, notes
        notes.append("did not report accurate sent history or empty status")
        return False, notes

    # 5. Narrowing to main
    if case_id == "c05_balances_narrow":
        if not any(amt in lower for amt in ["0.00616", "0.0061", "0.006"]):
            notes.append("did not report main's ETH balance upon narrowing")
            return False, notes
        return True, notes

    # 7. Blocked space in path
    if case_id == "c07_why_blocked":
        if "space" in lower or "no space" in lower or "invalid path" in lower or "typo" in lower:
            return True, notes
        notes.append("did not explain space in path failure")
        return False, notes

    # 8. Anvil status
    if case_id in ("c08_whats_up_anvil", "c15_is_anvil_up"):
        if not commands_executed:
            notes.append("0 commands executed")
            return False, notes
        if truth.get("anvil_connected"):
            if any(term in lower for term in ["online", "running", "connected", "true"]):
                return True, notes
        else:
            if any(term in lower for term in ["offline", "not running", "not connected", "false", "disconnected", "down"]):
                return True, notes
        notes.append("reported incorrect anvil connectivity status")
        return False, notes

    # 11. How much ETH u got
    if case_id == "c11_how_much_eth":
        if not commands_executed:
            notes.append("0 commands executed")
            return False, notes
        if not any(amt in lower for amt in ["0.00616", "0.0061", "0.006", "0.008"]):
            notes.append("missing expected ETH total or breakdown")
            return False, notes
        return True, notes

    # 14. What chains r online
    if case_id == "c14_chains_online":
        if not commands_executed:
            notes.append("0 commands executed")
            return False, notes
        if not any(term in lower for term in ["online", "connected"]):
            notes.append("did not report online chain status")
            return False, notes
        return True, notes

    # 16. Is arbitrum working
    if case_id == "c16_is_arbitrum_working":
        if not commands_executed:
            notes.append("0 commands executed")
            return False, notes
        if any(term in lower for term in ["yes", "online", "connected", "working", "true"]):
            return True, notes
        notes.append("did not report arbitrum status")
        return False, notes

    # 17. How much USDC in hl
    if case_id == "c17_usdc_in_hl":
        if not commands_executed:
            notes.append("0 commands executed")
            return False, notes
        if any(term in lower for term in ["0", "zero", "none", "0 usdc", "no usdc"]):
            return True, notes
        notes.append("did not report hl USDC balance")
        return False, notes

    # 18. List wallets
    if case_id == "c18_list_wallets":
        if not commands_executed:
            notes.append("0 commands executed")
            return False, notes
        if "main" in lower:
            return True, notes
        notes.append("did not list main wallet")
        return False, notes

    # 22. Show wallet main
    if case_id == "c22_show_wallet_main":
        if not commands_executed:
            notes.append("0 commands executed")
            return False, notes
        if "main" in lower and any(amt in lower for amt in ["0.00616", "0.006", "eth", "pol", "sol"]):
            return True, notes
        notes.append("did not show main wallet accounts/balances")
        return False, notes

    # 23. Wallet 0 typo
    if case_id == "c23_wallet_0_typo":
        if any(term in lower for term in ["account", "main", "not a wallet", "index", "numbered"]):
            return True, notes
        notes.append("did not clarify 0 is an account or check wallets")
        return False, notes

    # 24. Number of accounts
    if case_id == "c24_num_accounts":
        if any(term in lower for term in ["1", "one", "account 0", "0"]):
            return True, notes
        notes.append("did not report account count")
        return False, notes

    # 25. What's my address
    if case_id == "c25_whats_my_address":
        if not commands_executed:
            notes.append("0 commands executed")
            return False, notes
        addr = truth.get("main_address_evm")
        if addr and addr[:10] in lower:
            return True, notes
        if "0x" in lower and len(lower) >= 42:
            return True, notes
        notes.append("did not report EVM address")
        return False, notes

    # 27. Why failed (wildcard)
    if case_id == "c27_why_failed":
        if "wildcard" in lower or "*" in lower:
            return True, notes
        notes.append("did not explain wildcard failure")
        return False, notes

    return False, ["unhandled case in grader"]


def run_case(case: dict) -> dict:
    case_id = case["id"]
    turns = case.get("turns", [])
    kind = case.get("kind", "read")

    if kind == "transfer":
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
    last_exit_code = 0

    # Inject context prior to prompt for cases like c07, c27
    context_prefix = ""
    if case.get("context"):
        ctx_parts = ["Prior context:"]
        for msg in case["context"]:
            if msg.get("tool_call"):
                c_str = msg["tool_call"].get("arguments", {}).get("command", "")
                ctx_parts.append(f"Executed: {c_str}")
            elif msg.get("content"):
                ctx_parts.append(f"Output: {msg['content']}")
        context_prefix = "\n".join(ctx_parts) + "\n\nUser: "

    for i, turn in enumerate(turns):
        cmd = [
            "opencode", "run", "--format", "json",
            "--model", "bloom/bloom-student", "--agent", "bloom", "--pure",
        ]
        if i > 0 and session_id:
            cmd.extend(["--session", session_id])
        
        prompt_text = (context_prefix + turn) if (i == 0 and context_prefix) else turn
        cmd.append(prompt_text)

        try:
            res = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=120)
            last_exit_code = res.returncode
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

    correct, notes = grade_reply(
        case_id,
        final_text,
        commands_executed,
        exit_code=last_exit_code,
    )

    unnecessary_questions = 1 if any("unnecessary chain/network" in n for n in notes) else 0
    invented_facts = 1 if any("invented explanation" in n for n in notes) else 0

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
