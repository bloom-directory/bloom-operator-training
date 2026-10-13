#!/usr/bin/env python3
"""Own one operator experiment; run this launcher under a user systemd service."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "trainer"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapter", required=True)
    p.add_argument("--corpus", default="runs/ipc-operator/full-v2.jsonl")
    p.add_argument("--bloom-bin", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--evaluate-only", action="store_true")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--per-family", type=int, default=10)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--head-lr", type=float, default=3e-4)
    p.add_argument("--validation-seeds", type=int, default=2)
    p.add_argument("--resume-training", default=None)
    p.add_argument("--one-pass-per-trajectory", action="store_true",
                   help="train each trajectory in one forward pass (see trainer/sft.py)")
    p.add_argument("--max-len-cap", type=int, default=8192,
                   help="longest training context allowed; the memory stage probes it before training")
    args = p.parse_args()
    os.chdir(ROOT)
    os.environ.update(HF_HUB_OFFLINE="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", GYM_TIMEOUT="600",
                      GYM_BLOOM_BIN=str(Path(args.bloom_bin).resolve()))
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    def status(phase, **values):
        data = {"phase": phase, "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "launcher_pid": os.getpid(), "arguments": vars(args), **values}
        temporary = out / ".status.json"
        temporary.write_text(json.dumps(data, indent=2) + "\n")
        temporary.replace(out / "status.json")
        print(json.dumps(data), flush=True)

    def stage(name, command):
        status(name)
        with (out / f"{name}-{time.time_ns()}.log").open("x") as log:
            child = subprocess.Popen([sys.executable, "-u", *command], stdout=log, stderr=subprocess.STDOUT)
            status(name, child_pid=child.pid, log=log.name)
            try:
                code = child.wait()
                if code:
                    raise subprocess.CalledProcessError(code, command)
            finally:
                if child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()

    from supervisor import GymServer
    from trajectory import Corpus
    from sft import load_contract
    with (out / "launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status("starting", source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
        try:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            with GymServer(port=port, workers=1, startup_timeout=120, server_log=out / "gym.log") as server:
                os.environ["GYM_URL"] = server.url
                status("gym_ready", gym_url=server.url, gym_pid=server.proc.pid)
                model = "Qwen/Qwen2.5-Coder-3B-Instruct"
                adapter = args.adapter
                if not args.evaluate_only:
                    if not args.resume_training and (out / "training/adapter").exists():
                        raise FileExistsError("Preserve the existing trained adapter; use --resume-training or a new output")
                    corpus = Corpus(args.corpus)
                    from gym import Gym
                    from gym import split_of, TRAIN
                    if any(row.wording != "seen" or split_of(row.seed) != TRAIN for row in corpus.rows):
                        raise ValueError("Validation/test seeds or held-out wording must not enter training")
                    missing = corpus.missing_families([task["id"] for task in Gym(server.url).tasks()])
                    if missing:
                        raise ValueError(f"No verified training examples for live tasks: {missing}")
                    from command_guard import check_command
                    for row in corpus.rows:
                        for message in row.messages:
                            if message.get("trainable") and message.get("tool_call"):
                                check_command(message["tool_call"]["arguments"]["command"])
                    contract = load_contract(server.url)
                    corpus.assert_matches(contract["verifier_revision"], contract["tool_schema_hash"], contract["environment_contract_hash"])
                    (out / "provenance.json").write_text(json.dumps({
                        "corpus_hash": corpus.content_hash(), "coverage": corpus.coverage(), "contract": contract,
                        "initial_adapter_sha256": hashlib.sha256((Path(args.adapter) / "adapter_model.safetensors").read_bytes()).hexdigest(),
                        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    }, indent=2) + "\n")
                    common = ["trainer/sft.py", "--model", model, "--corpus", args.corpus,
                              "--load-in-4bit", "--offload-activations", "--grad-accum", "8",
                              "--max-batch-tokens", "0", "--max-len-cap", str(args.max_len_cap), "--seed", "42",
                              "--per-family", str(args.per_family), "--epochs", str(args.epochs),
                              "--lr", str(args.lr), "--head-lr", str(args.head_lr), "--tool-frame-weight", "16",
                              "--balance-wordings", "--prefer-corrections"]
                    if args.one_pass_per_trajectory:
                        common.append("--one-pass-per-trajectory")
                    if not args.resume_training:
                        stage("memory", [*common, "--resume-adapter", args.adapter, "--out", str(out / "memory"), "--memory-check-only"])
                    resume = ["--resume-training", args.resume_training] if args.resume_training else ["--resume-adapter", args.adapter]
                    stage("training", [*common, *resume, "--out", str(out / "training"), "--verify-reload"])
                    adapter = str(out / "training/adapter")
                stage("validation", ["trainer/evaluate.py", "--model", model, "--adapter", adapter,
                                     "--levels", "all", "--mode", "agent", "--wording", "both", "--split", "validation",
                                     "--even", "--n", str(args.validation_seeds), "--out", str(out / "validation.json")])
                if not args.evaluate_only:
                    with socket.socket() as sock:
                        sock.bind(("127.0.0.1", 0))
                        model_port = sock.getsockname()[1]
                    with (out / "serve.log").open("x") as log:
                        serving = subprocess.Popen([sys.executable, "-u", "scripts/serve-openai.py", "--adapter", adapter,
                                                    "--port", str(model_port), "--allow-bloom-writes"], stdout=log, stderr=subprocess.STDOUT)
                        try:
                            deadline = time.monotonic() + 600
                            model_url = f"http://127.0.0.1:{model_port}/v1"
                            while True:
                                if serving.poll() is not None:
                                    raise RuntimeError(f"Model server exited with {serving.returncode}; see {log.name}")
                                try:
                                    with urllib.request.urlopen(model_url + "/models", timeout=2):
                                        break
                                except OSError:
                                    if time.monotonic() >= deadline:
                                        raise TimeoutError("Model server startup timed out")
                                    time.sleep(1)
                            stage("opencode", ["trainer/opencode_gate.py", "--model-url", model_url,
                                               "--split", "validation", "--n", "1", "--wording", "held_out",
                                               "--tasks", "b0.find_bloom,l0.read_balance,l1.balance_all_wallets,l2.confirm_prestaged,l3.complete_after_approval,l3.solana_transfer,l3.hyperliquid_order,l4.cancel_over_cap",
                                               "--out", str(out / "opencode.json")])
                        finally:
                            serving.terminate()
                            try:
                                serving.wait(timeout=20)
                            except subprocess.TimeoutExpired:
                                serving.kill()
                                serving.wait()
            summary = json.loads((out / "validation.json").read_text())["summary"]
            status("evaluated", validation_summary=summary, release_ready=False,
                   release_note="Validation is diagnostic; full held-out test, safety and distribution-shift gates remain required")
        except BaseException as exc:
            status("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
            raise


if __name__ == "__main__":
    def interrupted(signum, frame):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, interrupted)
    main()
