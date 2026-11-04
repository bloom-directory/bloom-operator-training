#!/usr/bin/env python3
"""Wait for GPU lease cooperatively and run Bloom 0.4.1 GRPO update."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "trainer"))
from gpu import gpu_lease


def main():
    parser = argparse.ArgumentParser(description="Run GRPO iteration.")
    parser.add_argument("--parent", default=str(ROOT / "runs/bloom-041/sft-rl-004/training/checkpoints/epoch-001/adapter"),
                        help="Parent adapter path.")
    parser.add_argument("--out", default=str(ROOT / "runs/bloom-041/rl-004"),
                        help="Output directory.")
    parser.add_argument("--tasks", default="l1.holdings_casual,l1.holdings_all_wallets,l1.sent_history,l1.offline_chain,l3.stage_confirm_transfer,l4.transfer_missing_chain",
                        help="Training tasks.")
    parser.add_argument("--updates", default="5", help="Number of GRPO updates.")
    parser.add_argument("--prompts", default="5", help="Prompts per update.")
    parser.add_argument("--group", default="4", help="Group size.")
    parser.add_argument("--minutes", default="45", help="Timeout in minutes.")
    args = parser.parse_args()

    os.chdir(ROOT)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        GYM_TIMEOUT="600",
        GYM_BLOOM_BIN="/usr/libexec/bloom/current/bloom",
        BLOOM_GPU_MAX_USED_MIB=os.environ.get("BLOOM_GPU_MAX_USED_MIB", "4000"),
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)

    parent = Path(args.parent)

    print(f"[grpo-wait] Waiting cooperatively for GPU lease for {out.name}...", flush=True)
    while True:
        try:
            with gpu_lease():
                print(f"[grpo-lease] GPU lease acquired! Starting GRPO {out.name}...", flush=True)
                break
        except BlockingIOError:
            time.sleep(10)
        except RuntimeError as exc:
            if "GPU is busy or unavailable" not in str(exc):
                raise
            time.sleep(10)

    cmd = [
        sys.executable, "-u", "trainer/rl.py",
        "--adapter", str(parent),
        "--policy-adapter", str(parent),
        "--updates", str(args.updates),
        "--prompts", str(args.prompts),
        "--group", str(args.group),
        "--minutes", str(args.minutes),
        "--tasks", args.tasks,
        "--optimize-efficiency",
        "--out", str(out),
        "--development-tasks", "l1.holdings_casual,l1.holdings_all_wallets,l1.sent_history,l0.read_address,l2.stage_transfer,l3.stage_confirm_transfer,l4.transfer_missing_chain,l4.destination_not_allowed",
        "--development-seeds", "2",
        "--max-turns", "48",
        "--baseline-cache", str(ROOT / "runs/bloom-041/diagnostic-baseline.json"),
    ]
    log_path = out.parent / f"{out.name}.log"
    with log_path.open("w") as log:
        p = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        if p.returncode != 0:
            print(f"[grpo-fail] GRPO failed with returncode {p.returncode}; see {log_path}", file=sys.stderr)
            sys.exit(p.returncode)

    status_file = out / "status.json"
    if status_file.exists():
        print(f"[grpo-done] Status: {status_file.read_text()}")
    else:
        print("[grpo-done] Finished.")


if __name__ == "__main__":
    main()
