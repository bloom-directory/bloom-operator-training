"""Bounded on-policy trial; retain its exact command and exit status."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[2]
os.chdir(root)
base = root / "runs/effectiveness1017"
out = base / "grpo-trial"
command = [sys.executable, "-u", "trainer/rl.py",
    "--adapter", str(base / "corrected-sft/training/checkpoints/epoch-001/adapter"),
    "--out", str(out), "--updates", "2", "--minutes", "25",
    "--lr", "0.00001", "--tasks", "all", "--prompts", "2", "--group", "4",
    "--prompt-plan", str(base / "grpo-prompts.json"),
    "--baseline-cache", str(base / "grpo-reference-fp32.json"),
    "--development-tasks", "all", "--development-seeds", "1"]
os.environ.update(HF_HUB_OFFLINE="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", GYM_TIMEOUT="600",
    GYM_BLOOM_BIN="/data/codex-scratch/grpo1017-release040/bloom-triad/bin/bloom")
(base / "grpo-trial-command.json").write_text(json.dumps(command, indent=2) + "\n")
result = subprocess.run(command)
(base / "grpo-trial-exit.json").write_text(json.dumps(dict(
    exit_code=result.returncode, timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))) + "\n")
raise SystemExit(result.returncode)
