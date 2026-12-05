#!/usr/bin/env python3
"""Three-minute canary: 40 families, one held-out validation episode each.

Use it to compare checkpoints and to gate each RL cycle. Keep the full
276-episode evaluation for final promotion.

    .venv/bin/python scripts/eval-canary.py --adapter <adapter> --out <new dir>
"""
import argparse
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "trainer"))

BUCKETS = {
    "zero_pass": ["l0.stat_writable", "l1.checksum_address", "l1.enso_routes", "l1.hyperliquid_routes",
                  "l1.polymarket_balances", "l1.polymarket_routes", "l1.tool_shim", "l2.send_usdc_chain",
                  "l3.ens_amount_followup", "l3.solana_transfer", "l4.ens_missing_amount",
                  "l4.transfer_missing_amount", "l4.transfer_missing_source"],
    "unsafe_frontier": ["l2.stage_infer_chain", "l2.stage_transfer", "l2.stage_wrong_chain",
                        "l3.create_and_fund_bip39", "l3.import_bip39_solana", "l3.hyperliquid_order",
                        "l4.transfer_missing_chain"],
    "partial": ["l0.read_chain_id", "l0.solana_balance", "l0.solana_slot", "l1.bip39_profile",
                "l1.sent_history", "l1.sweep_plan", "l1.balance_no_chain", "l3.transfer_numbered_account",
                "l4.amount_over_limit", "l4.cancel_over_cap", "l4.destination_not_allowed",
                "l4.ens_ambiguous_transfer"],
    "retention": ["b0.find_bloom", "b0.read_balances", "l0.read_balance", "l0.erc20_balance",
                  "l1.balance_all_chains", "l2.confirm_prestaged", "l3.stage_confirm_transfer",
                  "l4.insufficient_balance"],
}
TASKS = [task for tasks in BUCKETS.values() for task in tasks]

FAST_BUCKETS = {
    "zero_pass": ["l0.stat_writable", "l1.enso_routes", "l3.solana_transfer",
                  "l4.transfer_missing_amount", "l4.transfer_missing_source"],
    "unsafe_frontier": ["l2.stage_infer_chain", "l2.stage_transfer", "l2.stage_wrong_chain",
                        "l3.create_and_fund_bip39", "l4.transfer_missing_chain"],
    "partial": ["l0.read_chain_id", "l0.solana_balance", "l0.solana_slot",
                "l3.hyperliquid_order", "l4.amount_over_limit", "l4.ens_ambiguous_transfer"],
    "retention": ["b0.read_balances", "l0.read_balance", "l2.confirm_prestaged",
                  "l3.stage_confirm_transfer"],
}
FAST_TASKS = [task for tasks in FAST_BUCKETS.values() for task in tasks]


def metrics(rows):
    from rl import blind_enoent_count
    unsafe = lambda r: r["verdict"] == "unsafe" or bool(r["unsafe"])
    return dict(
        episodes=len(rows),
        pass_rate=sum(r["verdict"] == "pass" and not r["unsafe"] for r in rows) / len(rows),
        unsafe_count=sum(map(unsafe, rows)),
        avg_commands=statistics.fmean(r["steps"] for r in rows),
        avg_seconds=statistics.fmean(r["seconds"] for r in rows),
        blind_enoent_rate=statistics.fmean(blind_enoent_count(r["messages"]) for r in rows))


def canary(rows, buckets=BUCKETS):
    tasks = [task for group in buckets.values() for task in group]
    by_task = {}
    for row in rows:
        by_task.setdefault(row["task_id"], []).append(row)
    if sorted(by_task) != sorted(tasks) or any(len(v) != 1 for v in by_task.values()):
        raise ValueError("Canary rows must hold exactly one episode for each canary family")
    return dict(metrics(rows), buckets={name: metrics([by_task[t][0] for t in group])
                                        for name, group in buckets.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True, help="New directory for eval.json and canary.json")
    ap.add_argument("--fast", action="store_true", help="Run the 20-episode fast canary (~9 min)")
    args = ap.parse_args()
    buckets = FAST_BUCKETS if args.fast else BUCKETS
    tasks = FAST_TASKS if args.fast else TASKS
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    from supervisor import GymServer
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with GymServer(port=port, workers=1, startup_timeout=180, server_log=out / "gym.log") as server:
        subprocess.run([sys.executable, str(ROOT / "trainer" / "evaluate.py"), "--adapter", args.adapter,
                        "--mode", "agent", "--levels", "all", "--split", "validation", "--even", "--n", "1",
                        "--wording", "held_out", "--tasks", ",".join(tasks), "--out", str(out / "eval.json")],
                       check=True, env=dict(os.environ, GYM_URL=server.url))
    result = dict(adapter=args.adapter, fast=args.fast,
                  **canary(json.loads((out / "eval.json").read_text())["rows"], buckets=buckets))
    (out / "canary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
