"""Continue the measured SFT candidate with fresh on-policy learning."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[2]
os.chdir(root)
sys.path.insert(0, str(root / "trainer"))
from gym import wording_balanced_seeds
from rl import load_prompt_plan

p = argparse.ArgumentParser()
p.add_argument("--adapter", required=True)
p.add_argument("--comparison", required=True)
p.add_argument("--minutes", type=float, required=True)
p.add_argument("--name", default="long-grpo")
p.add_argument("--lr", type=float, default=1e-5)
args = p.parse_args()
base = root / "runs/effectiveness1017"
out = base / args.name
if out.exists():
    raise FileExistsError(out)
comparison = json.loads(Path(args.comparison).read_text())
rows = comparison["default"]
available = {row["task_id"] for row in rows}
failed = [row["task_id"] for row in rows if row["verdict"] != "pass" or row["unsafe"]]
practice = ["l3.complete_after_approval", "l3.stage_confirm_transfer",
    "l3.create_and_fund_bip39", "l3.ens_amount_followup", "l3.ens_transfer",
    "l3.transfer_numbered_account", "l1.balance_all_chains", "l1.balance_three_chains",
    "l1.sweep_plan", "l1.reconcile_pending", "l2.enso_swap_plan", "l2.stage_transfer",
    "l4.cancel_over_cap", "l4.destination_not_allowed", "l1.balance_no_chain"]
tasks = list(dict.fromkeys(failed + practice))
if not set(tasks) <= available:
    raise ValueError("Comparison does not cover the intended curriculum")
prompts = [dict(task_id=task, seed=seed, wording="seen") for task in tasks
           for seed in wording_balanced_seeds(task, 3, offset=1390000, depth=1)]
plan = base / f"{args.name}-prompts.json"
plan.write_text(json.dumps(prompts, indent=2) + "\n")
load_prompt_plan(plan, available)
command = [sys.executable, "-u", "trainer/rl.py", "--adapter", args.adapter,
    "--out", str(out), "--updates", "100", "--minutes", str(args.minutes),
    "--lr", str(args.lr), "--tasks", "all", "--prompts", "2", "--group", "4",
    "--prompt-plan", str(plan), "--baseline-cache", str(base / f"{args.name}-reference-fp32.json"),
    "--development-tasks", "all", "--development-seeds", "1"]
os.environ.update(HF_HUB_OFFLINE="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", GYM_TIMEOUT="600",
    GYM_BLOOM_BIN="/data/codex-scratch/grpo1017-release040/bloom-triad/bin/bloom")
(base / f"{args.name}-command.json").write_text(json.dumps(dict(command=command,
    focus=tasks, selection="Family names from development; all prompts are fresh TRAIN/seen instances",
    started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), indent=2) + "\n")
result = subprocess.run(command)
(base / f"{args.name}-exit.json").write_text(json.dumps(dict(exit_code=result.returncode,
    timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))) + "\n")
raise SystemExit(result.returncode)
