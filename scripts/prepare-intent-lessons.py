#!/usr/bin/env python3
"""Collect and independently replay short intent lessons; never start training."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "trainer"))
from supervisor import GymServer
from trajectory import Corpus

TASKS = (
    "l4.transfer_missing_amount", "l4.transfer_missing_source", "l4.transfer_missing_chain",
    "l4.ens_missing_amount", "l1.polymarket_positions", "l1.polymarket_balances",
    "l4.polymarket_not_onboarded", "l0.list_wallets", "l0.erc20_balance",
    "l1.balance_chain_followup", "l1.balance_single_chain", "l1.hyperliquid_balance",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--bloom-bin", required=True)
    parser.add_argument("--seed-offset", type=int, default=820000)
    args = parser.parse_args()
    os.chdir(ROOT)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    corpus_path = out / "corpus.jsonl"
    if corpus_path.exists():
        raise FileExistsError(f"Preserve existing corpus: {corpus_path}")
    os.environ.update(GYM_BLOOM_BIN=str(Path(args.bloom_bin).resolve()), GYM_TIMEOUT="600")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with GymServer(port=port, workers=1, startup_timeout=120, server_log=out / "gym.log") as server:
        os.environ["GYM_URL"] = server.url
        for operation, extra in [
            ("demonstrate", ["--teacher", "reference", "--tasks", ",".join(TASKS),
                             "--per-wording", "1", "--seed-offset", str(args.seed_offset)]),
            ("verify", []),
        ]:
            subprocess.run([sys.executable, "-u", "trainer/collect.py", operation,
                            "--out", str(corpus_path), "--require-clean",
                            "--manifest", str(out / f"{operation}.json"), *extra], check=True)
    corpus = Corpus(corpus_path)
    rows = corpus.balanced_sample(unique=True)
    missing = corpus.missing_families(TASKS)
    if missing:
        raise RuntimeError(f"Missing curriculum lessons: {missing}")
    prompts = [dict(task_id=row.task_id, seed=row.seed, wording=row.wording)
               for task in TASKS for row in rows if row.task_id == task]
    (out / "rl-prompts.json").write_text(json.dumps(dict(prompts=prompts), indent=2) + "\n")
    (out / "status.json").write_text(json.dumps(dict(phase="ready", corpus_hash=corpus.content_hash(),
        trajectories=len(rows), coverage=corpus.coverage(), training_started=False,
        source=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()), indent=2) + "\n")


if __name__ == "__main__":
    main()
