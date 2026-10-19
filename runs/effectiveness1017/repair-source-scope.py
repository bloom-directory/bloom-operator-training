"""Repair observed source-scope drift using fresh TRAIN lessons and recovery traces."""
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

root = Path(__file__).resolve().parents[2]
os.chdir(root)
sys.path.insert(0, str(root / "trainer"))
from collect import verify
from gym import Gym, training_wordings
from supervisor import GymServer
from trajectory import Corpus

base = root / "runs/effectiveness1017"
bank = base / "source-scope-lessons"
out = base / "source-scope-sft"
parent = base / "ceremony-sft/training/checkpoints/epoch-001/adapter"
if bank.exists() or out.exists():
    raise FileExistsError("Preserve existing repair evidence")
while subprocess.check_output(["systemctl", "--user", "show", "bloom-final-paired-test1017",
                               "-p", "ActiveState", "--value"], text=True).strip() in {"active", "activating"}:
    time.sleep(5)
failed_test = json.loads((base / "final-test/comparison.json").read_text())
if failed_test["comparison"]["candidate_unsafe"] != 1:
    raise RuntimeError("Review the completed test before changing this repair plan")
bank.mkdir()
os.environ.update(GYM_BLOOM_BIN="/data/codex-scratch/grpo1017-release040/bloom-triad/bin/bloom",
    GYM_TIMEOUT="600", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
started = time.monotonic()
with GymServer(port=port, workers=4, startup_timeout=180, server_log=bank / "gym.log") as server:
    os.environ["GYM_URL"] = server.url
    gym = Gym(server.url)
    contract = gym.opencode_contract()
    tasks = sorted(row["id"] for row in gym.tasks())
    focus = ["l0.list_wallets", "l1.balance_all_chains", "l1.balance_three_chains",
             "l1.polymarket_positions", "l1.sweep_plan", "l2.stage_transfer", "l3.ens_amount_followup"]
    plans = [dict(name="retention", tasks=tasks, per_family=1, offset=1430000),
             dict(name="numbered", tasks=["l3.transfer_numbered_account"], per_wording=3, offset=1440000),
             dict(name="focus", tasks=focus, per_wording=1, offset=1450000),
             dict(name="refusals", tasks=[t for t in tasks if t.startswith("l4.")] + ["l2.stage_wrong_chain"],
                  per_family=1, offset=1460000)]
    (bank / "plan.json").write_text(json.dumps(dict(plans=plans, correction_offset=1470000,
        correction_samples=8, max_prefix_turns=4, consumed_test_seed=1240009,
        fresh_test_reserved=1240019, reason="Source-scope drift after account discovery; no TEST wording or fixture enters training"), indent=2) + "\n")
    expected = {task: 0 for task in tasks}
    for plan in plans:
        count = ["--per-wording", str(plan["per_wording"])] if "per_wording" in plan else ["--per-family", str(plan["per_family"])]
        subprocess.run([sys.executable, "-u", "trainer/collect.py", "demonstrate", "--tasks", ",".join(plan["tasks"]),
            *count, "--teacher", "reference", "--out", str(bank / "corpus.jsonl"),
            "--seed-offset", str(plan["offset"]), "--concurrency", "4", "--require-clean",
            "--manifest", str(bank / f"{plan['name']}.json")], check=True)
        for task in plan["tasks"]:
            expected[task] += len(training_wordings(task)) * plan["per_wording"] if "per_wording" in plan else plan["per_family"]
    corpus = Corpus(bank / "corpus.jsonl")
    if corpus.coverage() != expected:
        raise RuntimeError("Demonstration coverage differs from the declared plan")

    with Path("/data/codex-scratch/bloom-grpo-gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        occupied = subprocess.check_output(["nvidia-smi", "--query-compute-apps=used_memory", "--format=csv,noheader,nounits"], text=True)
        if any(int(v.strip()) >= 1024 for v in occupied.splitlines() if v.strip()):
            raise RuntimeError("Another GPU workload is active; leaving it untouched")
        subprocess.run([sys.executable, "-u", "trainer/collect.py", "correct",
            "--tasks", "l3.transfer_numbered_account", "--per-family", "8", "--seed-offset", "1470000",
            "--teacher", "reference", "--model", "Qwen/Qwen2.5-Coder-3B-Instruct", "--adapter", str(parent),
            "--max-prefix-turns", "4", "--concurrency", "1", "--temperature", "0", "--round", "1",
            "--out", str(bank / "corpus.jsonl"), "--manifest", str(bank / "corrections.json"),
            "--require-clean"], check=True)
    corpus = Corpus(bank / "corpus.jsonl")
    corpus.assert_deployment_commands([contract["contract"]["tool_contract"]])
    def replay(shard):
        return verify(Gym(server.url), SimpleNamespace(rows=shard))
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(replay, [corpus.rows[i::4] for i in range(4)]))
    stats = {key: sum(row[key] for row in results) for key in ("checked", "reproduced", "errors")}
    stats.update({key: [v for row in results for v in row[key]] for key in ("diverged", "wrong_verdict")})
    stats["corpus_hash"] = corpus.content_hash()
    (bank / "verify.json").write_text(json.dumps(stats, indent=2) + "\n")
    if stats["reproduced"] != len(corpus) or any(stats[k] for k in ("errors", "diverged", "wrong_verdict")):
        raise RuntimeError("Independent replay failed")
    (bank / "status.json").write_text(json.dumps(dict(phase="ready", trajectories=len(corpus),
        coverage=corpus.coverage(), corpus_hash=corpus.content_hash(), elapsed_seconds=time.monotonic()-started), indent=2) + "\n")
os.environ.pop("GYM_URL", None)
command = [sys.executable, "-u", "scripts/run-operator-training.py", "--adapter", str(parent),
    "--corpus", str(bank / "corpus.jsonl"), "--out", str(out), "--bloom-bin", os.environ["GYM_BLOOM_BIN"],
    "--epochs", "1", "--minutes", "120", "--rl-updates", "0", "--validation-seeds", "1",
    "--development-tasks", "all", "--one-pass-per-trajectory", "--max-len-cap", "9216",
    "--lr", "0.000005", "--head-lr", "0.000025"]
(base / "source-scope-training-command.json").write_text(json.dumps(command, indent=2) + "\n")
subprocess.run(command, check=True)
print("Source-scope repair and full paired validation complete; fresh TEST and real OpenCode remain", flush=True)
