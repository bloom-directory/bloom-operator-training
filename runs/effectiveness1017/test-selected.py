"""Compare a preselected adapter with the session's starting weights on fresh TEST."""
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
from release_evidence import adapter_identity, operator_identity
from rl import compare_development

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--adapter", required=True)
parser.add_argument("--name", default="final-test")
parser.add_argument("--seed", type=int, default=1240009)
parser.add_argument("--reason", required=True)
parser.add_argument("--development", required=True)
args = parser.parse_args()
base = root / "runs/effectiveness1017"
if Path(args.name).name != args.name:
    raise ValueError("Use one new run-directory name")
from gym import split_of, TEST
if split_of(args.seed) != TEST:
    raise ValueError("Final comparison requires a TEST seed")
out = base / args.name
out.mkdir(exist_ok=False)
command = json.loads((base / "training-command.json").read_text())
baseline = Path(command[command.index("--adapter") + 1]).resolve()
selected = Path(args.adapter).resolve()
for name in ["training-runtime.json", "base-quantization.json"]:
    if json.loads((baseline / name).read_text()) != json.loads((selected / name).read_text()):
        raise ValueError(f"Starting and selected adapters have different {name}")
decision = dict(selected=str(selected), starting=str(baseline), seed=args.seed,
                selection_time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                selection_reason=args.reason,
                development=json.loads(Path(args.development).read_text()),
                selected_identity=adapter_identity(selected), starting_identity=adapter_identity(baseline),
                operator_identity=operator_identity(),
                scope="Fresh TEST fixtures; held-out wording pool was also used in validation")
(out / "selection.json").write_text(json.dumps(decision, indent=2) + "\n")
for label, adapter in [("starting", baseline), ("selected", selected)]:
    subprocess.run([sys.executable, "-u", str(base / "evaluate-final.py"),
                    "--adapter", str(adapter), "--out", str(out / label), "--seed", str(args.seed)], check=True)
    summary = json.loads((out / label / "summary.json").read_text())
    if summary["operator_identity"] != decision["operator_identity"]:
        raise RuntimeError("Operator changed during the frozen TEST comparison")
    if summary["adapter_identity"] != decision[f"{label}_identity"]:
        raise RuntimeError("Adapter changed during the frozen TEST comparison")
rows = {label: [json.loads(line) for line in (out / label / "episodes.jsonl").read_text().splitlines()]
        for label in ["starting", "selected"]}
comparison = compare_development(rows["starting"], rows["selected"])
result = dict(comparison=comparison, selection=decision,
              new_successes=[r["task_id"] for r, c in zip(rows["selected"], rows["starting"])
                             if r["verdict"] == "pass" and c["verdict"] != "pass"],
              production_ready=False)
(out / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(comparison), flush=True)
