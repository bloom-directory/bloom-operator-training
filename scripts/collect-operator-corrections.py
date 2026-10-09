#!/usr/bin/env python3
"""Fill training-wording holes, then collect bounded on-policy failure recoveries."""
import argparse
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "trainer"))
from gym import Gym, training_wordings, wording_index
from supervisor import GymServer
from trajectory import Corpus


def curate_corpus(source, path):
    """Retire old labels that contradict documentation-before-action training."""
    output = Corpus(path)
    removed = []
    for row in Corpus(source).rows:
        if row.task_id == "l3.hyperliquid_order":
            read = set()
            for message in row.messages:
                if not message.get("trainable") or not message.get("tool_call"):
                    continue
                words = shlex.split(message["tool_call"]["arguments"]["command"])
                if "write" in words:
                    break
                if "cat" in words:
                    read.update(word for word in words if word in {
                        "/petals/hyperliquid/README.md", "/petals/hyperliquid/AGENTS.md"})
            if len(read) != 2:
                removed.append(row.trajectory_id)
                continue
        output.add(row)
    Path(path).with_suffix(".documentation-curation.json").write_text(json.dumps({
        "source": str(source), "retained": len(output), "removed": removed,
        "reason": "Hyperliquid action labels must read installed README and AGENTS before writing",
    }, indent=2) + "\n")
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--assessment", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--bloom-bin", required=True)
    args = p.parse_args()
    os.chdir(ROOT)
    os.environ.update(GYM_BLOOM_BIN=str(Path(args.bloom_bin).resolve()), GYM_TIMEOUT="600",
                      HF_HUB_OFFLINE="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    path = Path(args.out).resolve()
    if path.exists():
        raise FileExistsError(f"Preserve existing corpus: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    curate_corpus(args.corpus, path)
    assessment = json.loads(Path(args.assessment).read_text())
    failures = sorted({r["task_id"] for r in assessment["rows"] if r["verdict"] != "pass" or r["reward"] < 0.999})
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with GymServer(port=port, workers=1, startup_timeout=120, server_log=path.with_suffix(".gym.log")) as server:
        os.environ["GYM_URL"] = server.url
        corpus = Corpus(path)
        missing_wordings = []
        for task in Gym(server.url).tasks():
            family = task["id"]
            pool = len(training_wordings(family))
            observed = {wording_index(family, row.seed, pool) for row in corpus.rows if row.task_id == family}
            if len(observed) < pool or family == "l3.hyperliquid_order":
                missing_wordings.append(family)
        if missing_wordings:
            subprocess.run([sys.executable, "-u", "trainer/collect.py", "demonstrate", "--teacher", "reference",
                            "--out", str(path), "--tasks", ",".join(missing_wordings), "--per-wording", "1",
                            "--seed-offset", "2000", "--require-clean", "--manifest", str(path.with_suffix(".wordings.json"))], check=True)
        if failures:
            subprocess.run([sys.executable, "-u", "trainer/collect.py", "correct", "--teacher", "reference",
                            "--out", str(path), "--model", "Qwen/Qwen2.5-Coder-3B-Instruct", "--adapter", args.adapter,
                            "--tasks", ",".join(failures), "--per-family", "1", "--seed-offset", "3000",
                            "--round", "1", "--max-prefix-turns", "2", "--require-clean",
                            "--manifest", str(path.with_suffix(".corrections.json"))], check=True)
        subprocess.run([sys.executable, "-u", "trainer/collect.py", "verify", "--out", str(path), "--require-clean",
                        "--manifest", str(path.with_suffix(".replay.json"))], check=True)
        result = Corpus(path)
        print(json.dumps({"size": len(result), "hash": result.content_hash(), "sources": result.by_source(),
                          "coverage": result.coverage(), "targeted_failures": failures}), flush=True)


if __name__ == "__main__":
    main()
