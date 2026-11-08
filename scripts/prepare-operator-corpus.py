#!/usr/bin/env python3
"""Replay report repairs and collect every missing family under the live contract."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "trainer"))
from gym import Gym, training_tasks
from supervisor import GymServer
from trajectory import Corpus


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--bloom-bin", required=True)
    p.add_argument("--tasks", default="b0.find_bloom,l0.solana_balance,l0.solana_slot,l3.solana_transfer,l3.hyperliquid_order")
    args = p.parse_args()
    os.chdir(ROOT)
    os.environ.update(GYM_BLOOM_BIN=str(Path(args.bloom_bin).resolve()), GYM_TIMEOUT="600")
    destination = Path(args.out).resolve()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with GymServer(port=port, workers=1, startup_timeout=120, server_log=destination.with_suffix(".gym.log")) as server:
        os.environ["GYM_URL"] = server.url
        subprocess.run([sys.executable, "-u", "scripts/repair-operator-corpus.py",
                        "--corpus", args.corpus, "--out", str(destination)], check=True)
        gym = Gym(server.url)
        families = sorted({row["id"] for row in training_tasks(gym.tasks())})
        missing = Corpus(destination).missing_families(families)
        tasks = sorted(set(missing) | set(args.tasks.split(",")))
        subprocess.run([sys.executable, "-u", "trainer/collect.py", "demonstrate", "--teacher", "reference",
                        "--out", str(destination), "--tasks", ",".join(tasks), "--per-wording", "2",
                        "--seed-offset", "1000", "--require-clean", "--manifest", str(destination.with_suffix(".demonstrate.json"))], check=True)
        remaining = Corpus(destination).missing_families(families)
        print(json.dumps({"families": len(families), "missing": remaining, "coverage": Corpus(destination).coverage()}), flush=True)
        if remaining:
            raise RuntimeError(f"No verified training data for {remaining}")


if __name__ == "__main__":
    main()
