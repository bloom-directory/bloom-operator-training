"""Fresh TRAIN collection after repairing contradictory Enso observations."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "trainer"))
from gym import Gym
from supervisor import GymServer
from trajectory import Corpus

out = ROOT / "runs/effectiveness1017/corrected-lessons"
out.mkdir(exist_ok=False)
corpus_path = out / "corpus.jsonl"
focus = ["l1.balance_all_chains", "l1.balance_three_chains", "l1.polymarket_balances",
         "l1.reconcile_pending", "l1.sweep_plan", "l2.enso_swap_plan", "l2.stage_transfer",
         "l3.ens_amount_followup", "l3.transfer_numbered_account", "l4.ens_missing_amount",
         "l4.enso_bridge_not_configured", "l4.enso_simulation_failed"]
os.environ.update(GYM_BLOOM_BIN="/data/codex-scratch/grpo1017-release040/bloom-triad/bin/bloom",
                  GYM_TIMEOUT="600")
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
with GymServer(port=port, workers=1, startup_timeout=120, server_log=out / "gym.log") as server:
    os.environ["GYM_URL"] = server.url
    tasks = sorted(row["id"] for row in Gym(server.url).tasks())
    for name, mode, extra in [
        ("retention", "demonstrate", ["--teacher", "reference", "--per-family", "2",
            "--seed-offset", "1320000"]),
        ("focus", "demonstrate", ["--teacher", "reference", "--per-wording", "2",
            "--seed-offset", "1330000", "--tasks", ",".join(focus)]),
        ("verify", "verify", []),
    ]:
        subprocess.run([sys.executable, "-u", "trainer/collect.py", mode,
            "--out", str(corpus_path), "--require-clean", "--manifest", str(out / f"{name}.json"),
            *extra], check=True)
        server.maybe_recycle()
corpus = Corpus(corpus_path)
verification = json.loads((out / "verify.json").read_text())
if (corpus.missing_families(tasks) or verification["reproduced"] != len(corpus)
        or any(verification[k] for k in ("errors", "diverged", "wrong_verdict"))):
    raise RuntimeError("Fresh lessons failed coverage or independent replay")
(out / "status.json").write_text(json.dumps(dict(phase="ready", trajectories=len(corpus),
    corpus_hash=corpus.content_hash(), coverage=corpus.coverage(), focus=focus,
    source=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()), indent=2) + "\n")
print("Fresh lessons independently verified", flush=True)
