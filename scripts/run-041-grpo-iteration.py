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
    parser.add_argument("--tasks", default="l0.stat_writable,l1.checksum_address,l1.balance_no_chain",
                        help="Training tasks.")
    args = parser.parse_args()

    os.chdir(ROOT)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        GYM_TIMEOUT="600",
        GYM_BLOOM_BIN="/usr/libexec/bloom/current/bloom",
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
        "--updates", "2",
        "--prompts", "2",
        "--group", "4",
        "--tasks", args.tasks,
        "--optimize-efficiency",
        "--out", str(out),
        "--development-tasks", "l0.stat_writable,l1.balance_no_chain,l1.checksum_address,l0.erc20_balance,l0.read_address,l2.stage_transfer",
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
