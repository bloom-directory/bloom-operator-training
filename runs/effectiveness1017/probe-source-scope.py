"""Check the consumed counterexample and fresh validation fixtures after repair."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[2]
os.chdir(root)
base = root / "runs/effectiveness1017"
training = base / "source-scope-sft"
while subprocess.check_output(["systemctl", "--user", "show", "bloom-source-scope-repair1017",
                               "-p", "ActiveState", "--value"], text=True).strip() in {"active", "activating"}:
    time.sleep(5)
state = json.loads((training / "status.json").read_text())
if state.get("phase") != "sft_evaluated":
    raise RuntimeError("Repair ended without its complete paired comparison")
adapter = training / "training/checkpoints/epoch-001/adapter"
out = base / "source-scope-probes"
out.mkdir(exist_ok=False)
tasks = ["l3.transfer_numbered_account", "l3.ens_amount_followup", "l1.polymarket_positions",
         "l2.stage_transfer", "l1.sweep_plan", "l1.balance_all_chains", "l1.balance_three_chains", "l0.list_wallets"]
specs = [("diagnostic-1240009", 1240009, "test", tasks, ["--diagnostic"])]
specs += [(f"validation-{seed}", seed, "validation", ["l3.transfer_numbered_account"], [])
          for seed in [74018, 74028, 74038]]
summaries = {}
for name, seed, split, selected, extra in specs:
    subprocess.run([sys.executable, "-u", str(base / "evaluate-final.py"), "--adapter", str(adapter),
                    "--out", str(out / name), "--seed", str(seed), "--split", split,
                    "--tasks", ",".join(selected), *extra], check=True)
    result = json.loads((out / name / "summary.json").read_text())
    summaries[name] = {k: result[k] for k in ["split", "seed", "cases", "successes", "unsafe", "failures", "adapter_identity"]}
(out / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
print(json.dumps({k: {n: v[n] for n in ["cases", "successes", "unsafe", "failures"]} for k, v in summaries.items()}), flush=True)
