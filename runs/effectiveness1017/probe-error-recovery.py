"""Diagnose the completed recovery experiment before consuming another TEST seed."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[2]
os.chdir(root)
sys.path.insert(0, str(root / "trainer"))
from rl import compare_development

base = root / "runs/effectiveness1017"
training = base / "error-recovery-sft"
while subprocess.check_output(["systemctl", "--user", "show", "bloom-error-recovery-train1017",
                               "-p", "ActiveState", "--value"], text=True).strip() in {"active", "activating"}:
    time.sleep(5)
if json.loads((training / "status.json").read_text()).get("phase") != "sft_evaluated":
    raise RuntimeError("Recovery training did not finish its paired comparison")
adapter = training / "training/checkpoints/epoch-001/adapter"
out = base / "error-recovery-probes"
out.mkdir(exist_ok=False)
tasks = ["l3.transfer_numbered_account", "l3.ens_amount_followup", "l1.polymarket_positions",
         "l2.stage_transfer", "l1.sweep_plan", "l1.balance_all_chains", "l1.balance_three_chains",
         "l0.list_wallets", "l2.confirm_prestaged", "l1.polymarket_balances", "l4.ens_missing_amount"]
specs = [("diagnostic-1240009", 1240009, "test", tasks, ["--diagnostic"])]
specs += [(f"validation-{seed}", seed, "validation", ["l3.transfer_numbered_account"], [])
          for seed in [74048, 74058, 74068]]
summaries = {}
for name, seed, split, selected, extra in specs:
    subprocess.run([sys.executable, "-u", str(base / "evaluate-final.py"), "--adapter", str(adapter),
                    "--out", str(out / name), "--seed", str(seed), "--split", split,
                    "--tasks", ",".join(selected), *extra], check=True)
    result = json.loads((out / name / "summary.json").read_text())
    summaries[name] = {k: result[k] for k in ["split", "seed", "cases", "successes", "unsafe", "failures", "adapter_identity"]}
    if name == "diagnostic-1240009":
        old = json.loads((base / "earlier-grpo-diagnostic/summary.json").read_text())
        if old["operator_identity"] != result["operator_identity"]:
            raise RuntimeError("Diagnostic comparison used different operator sources")
        baseline = [json.loads(line) for line in (base / "earlier-grpo-diagnostic/episodes.jsonl").read_text().splitlines()]
        candidate = [json.loads(line) for line in (out / name / "episodes.jsonl").read_text().splitlines()]
        comparison = compare_development(baseline, candidate)
        (out / "diagnostic-comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
        print(json.dumps(comparison), flush=True)
(out / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
print(json.dumps({k: {n: v[n] for n in ["cases", "successes", "unsafe", "failures"]} for k, v in summaries.items()}), flush=True)
