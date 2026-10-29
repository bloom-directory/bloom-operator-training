"""Fresh full-wording lessons in the deployed command format, with independent replay."""
import json
import argparse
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

parser = argparse.ArgumentParser()
parser.add_argument("--name", default="aligned-lessons")
parser.add_argument("--tasks")
parser.add_argument("--per-family", type=int)
parser.add_argument("--seed-offset", type=int, default=1380000)
args = parser.parse_args()
out = root / "runs/effectiveness1017" / args.name
out.mkdir(exist_ok=False)
corpus_path = out / "corpus.jsonl"
os.environ.update(GYM_BLOOM_BIN="/data/codex-scratch/grpo1017-release040/bloom-triad/bin/bloom",
                  GYM_TIMEOUT="600", HF_HUB_OFFLINE="1")
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
started = time.monotonic()
with GymServer(port=port, workers=4, startup_timeout=180, server_log=out / "gym.log") as server:
    os.environ["GYM_URL"] = server.url
    gym = Gym(server.url)
    contract = gym.opencode_contract()
    tasks = args.tasks.split(",") if args.tasks else sorted(row["id"] for row in gym.tasks())
    selection = ["--tasks", ",".join(tasks)]
    count = ["--per-family", str(args.per_family)] if args.per_family else ["--per-wording", "1"]
    subprocess.run([sys.executable, "-u", "trainer/collect.py", "demonstrate", *selection, *count,
        "--teacher", "reference", "--out", str(corpus_path),
        "--seed-offset", str(args.seed_offset), "--concurrency", "4", "--require-clean",
        "--manifest", str(out / "demonstrate.json")], check=True)
    server.maybe_recycle()
    corpus = Corpus(corpus_path)
    corpus.assert_deployment_commands([contract["contract"]["tool_contract"]])
    expected = {task: args.per_family or len(training_wordings(task)) for task in tasks}
    if corpus.coverage() != expected:
        raise RuntimeError("Full seen-wording coverage is incomplete")
    before_hash = corpus.content_hash()
    replay_started = time.monotonic()

    def replay(shard):
        return verify(Gym(server.url), SimpleNamespace(rows=shard))

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(replay, [corpus.rows[i::4] for i in range(4)]))
    stats = {key: sum(row[key] for row in results) for key in ("checked", "reproduced", "errors")}
    stats.update({key: [value for row in results for value in row[key]] for key in ("diverged", "wrong_verdict")})
    stats.update(corpus_hash=before_hash, elapsed_seconds=time.monotonic() - replay_started)
    (out / "verify.json").write_text(json.dumps(stats, indent=2) + "\n")
    if (corpus.content_hash() != before_hash or stats["reproduced"] != len(corpus)
            or any(stats[key] for key in ("errors", "diverged", "wrong_verdict"))):
        raise RuntimeError("Independent replay failed")
    status = dict(phase="ready", trajectories=len(corpus), corpus_hash=before_hash,
        coverage=corpus.coverage(), command_history="deployment-canonical",
        verifier_revision=contract["contract"]["verifier_revision"],
        environment_contract_hash=contract["environment_contract_hash"],
        source=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        elapsed_seconds=time.monotonic() - started)
    (out / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    print(json.dumps(status), flush=True)
