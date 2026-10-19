"""Train only after fresh replay and GPU availability; never displace a holder."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "trainer"))
from trajectory import Corpus

base = ROOT / "runs/effectiveness1017"
bank = base / "corrected-lessons"
run = base / "corrected-sft"
parent = Path("/home/user/code/bloom/worktrees/codex-grpo1017/bloom-grpo-gym/train-full-task-suite/runs/full-suite1017/round-002/run/training/checkpoints/epoch-001/adapter")
if run.exists():
    raise FileExistsError(f"Preserve existing training: {run}")

def status(phase, **extra):
    data = dict(phase=phase, pid=os.getpid(), timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **extra)
    (base / "training-queue.json").write_text(json.dumps(data, indent=2) + "\n")
    print(phase, flush=True)

status("waiting_for_verified_data")
while not (bank / "status.json").exists():
    active = subprocess.check_output(["systemctl", "--user", "show", "bloom-effectiveness-data1017",
                                      "-p", "ActiveState", "--value"], text=True).strip()
    if active not in {"active", "activating"}:
        raise RuntimeError("Data collector ended without verified lessons")
    time.sleep(10)
ready = json.loads((bank / "status.json").read_text())
verified = json.loads((bank / "verify.json").read_text())
corpus = Corpus(bank / "corpus.jsonl")
if (ready["phase"] != "ready" or ready["corpus_hash"] != corpus.content_hash()
        or verified["corpus_hash"] != corpus.content_hash()
        or verified["reproduced"] != len(corpus)
        or any(verified[k] for k in ("errors", "diverged", "wrong_verdict"))):
    raise RuntimeError("Fresh lesson certificate does not match the corpus")
command = [sys.executable, "-u", "scripts/run-operator-training.py", "--adapter", str(parent),
    "--corpus", str(bank / "corpus.jsonl"), "--out", str(run),
    "--bloom-bin", "/data/codex-scratch/grpo1017-release040/bloom-triad/bin/bloom",
    "--epochs", "1", "--minutes", "60", "--rl-updates", "0", "--validation-seeds", "1",
    "--development-tasks", "all", "--one-pass-per-trajectory", "--max-len-cap", "9216",
    "--lr", "0.00002", "--head-lr", "0.0001"]
(base / "training-command.json").write_text(json.dumps(command, indent=2) + "\n")
status("waiting_for_gpu", corpus_hash=corpus.content_hash(), command=command)
while True:
    occupied = subprocess.check_output(["nvidia-smi", "--query-compute-apps=used_memory",
                                       "--format=csv,noheader,nounits"], text=True)
    if not any(int(v.strip()) >= 1024 for v in occupied.splitlines() if v.strip()):
        break
    time.sleep(10)
os.environ.update(HF_HUB_OFFLINE="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                  PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
status("training_and_comparison", corpus_hash=corpus.content_hash(), command=command)
try:
    subprocess.run(command, check=True)
except BaseException as error:
    status("failed", error=str(error))
    raise
status("comparison_complete", result=str(run / "status.json"),
       next_action="Assess paired outcomes, then launch the selected adapter with scripts/bloom-opencode.sh against the real Triad")
