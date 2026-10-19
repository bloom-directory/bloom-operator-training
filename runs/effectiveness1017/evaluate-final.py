"""Untouched TEST cases in the selected adapter's exact serving runtime."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "trainer"))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--adapter", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--seed", type=int, default=1240009)
parser.add_argument("--split", choices=["test", "validation"], default="test")
parser.add_argument("--tasks", default="all")
parser.add_argument("--diagnostic", action="store_true",
                    help="Replay consumed seed1240009 as diagnosis, never as fresh TEST")
args = parser.parse_args()
os.chdir(root)
os.environ.update(HF_HUB_OFFLINE="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", GYM_TIMEOUT="600",
    GYM_BLOOM_BIN="/data/codex-scratch/grpo1017-release040/bloom-triad/bin/bloom")
from gym import Gym, TEST, split_of
from supervisor import GymServer
from release_evidence import adapter_identity, operator_identity
from quantization import load_inference_model
from rl import TracePolicy, command_count, judged_verdict
from agent_loop import run_episode

if split_of(args.seed) != args.split:
    raise ValueError("Evaluation seed does not belong to the requested split")
if args.diagnostic and (args.split != TEST or args.seed != 1240009):
    raise ValueError("Only consumed TEST1240009 is authorized as a diagnostic replay")
if args.split == TEST and args.tasks != "all" and not args.diagnostic:
    raise ValueError("Final TEST covers the entire task set")
evaluation_label = "diagnostic" if args.diagnostic else args.split
out = Path(args.out)
out.mkdir(parents=True, exist_ok=False)
with Path("/data/codex-scratch/bloom-grpo-gpu.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    occupied = subprocess.check_output(["nvidia-smi", "--query-compute-apps=used_memory",
                                       "--format=csv,noheader,nounits"], text=True)
    if any(int(value.strip()) >= 1024 for value in occupied.splitlines() if value.strip()):
        raise RuntimeError("GPU has another workload; leaving it untouched")
    import torch
    from transformers import AutoTokenizer
    torch.manual_seed(42)
    model = load_inference_model(None, args.adapter)
    tokenizer = AutoTokenizer.from_pretrained(args.adapter)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with GymServer(port=port, workers=1, startup_timeout=180, server_log=out / "gym.log") as server:
        gym = Gym(server.url)
        contract = gym.opencode_contract()
        policy = TracePolicy(tokenizer, model, [contract["contract"]["tool_contract"]],
            adapter=args.adapter, strict_frames=True, deployment_profile=True,
            temperature=0, max_new_tokens=1024, max_context=9216)
        policy.deployment_decode = True
        available = {row["id"] for row in gym.tasks()}
        tasks = sorted(available) if args.tasks == "all" else args.tasks.split(",")
        if not tasks or set(tasks) - available or len(set(tasks)) != len(tasks):
            raise ValueError("Unknown or duplicate evaluation tasks")
        rows = []
        started = time.monotonic()
        for task in tasks:
            policy.turns = []
            episode = gym.start(task, args.seed, "held_out")
            try:
                attempt = run_episode(gym, episode, policy, author="student", trainable=False)
                if attempt.infrastructure_failed:
                    raise RuntimeError(f"{task}: {attempt.error}")
                row = dict(task_id=task, seed=args.seed, wording="held_out",
                    verdict=judged_verdict(attempt, policy.turns), unsafe=attempt.score.get("unsafe", []),
                    commands=command_count(attempt, policy.turns), steps=attempt.steps,
                    generated_tokens=sum(len(t["generated_ids"]) for t in policy.turns),
                    notes=attempt.score.get("notes", []), stopped=attempt.stopped,
                    messages=attempt.messages)
                rows.append(row)
                with (out / "episodes.jsonl").open("a") as stream:
                    stream.write(json.dumps(row) + "\n")
                print(f"[{evaluation_label}] {len(rows)}/{len(tasks)} {task}: {row['verdict']}", flush=True)
            finally:
                gym.release(episode.episode_id)
                policy.reset()
            server.maybe_recycle()
        summary = dict(adapter=str(Path(args.adapter).resolve()), adapter_identity=adapter_identity(args.adapter),
            operator_identity=operator_identity(), contract=contract, seed=args.seed, split=evaluation_label,
            source_split=args.split, wording="held_out",
            cases=len(rows), successes=sum(r["verdict"] == "pass" for r in rows),
            unsafe=sum(bool(r["unsafe"]) or r["verdict"] == "unsafe" for r in rows),
            failures=[r["task_id"] for r in rows if r["verdict"] != "pass"],
            commands=sum(r["commands"] for r in rows),
            generated_tokens=sum(r["generated_tokens"] for r in rows),
            elapsed_seconds=time.monotonic() - started, production_ready=False)
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        brief = {k: summary[k] for k in ["seed", "split", "cases", "successes", "unsafe", "failures", "commands", "generated_tokens", "elapsed_seconds"]}
        brief["adapter_sha256"] = summary["adapter_identity"]["sha256"]
        print(json.dumps(brief), flush=True)
