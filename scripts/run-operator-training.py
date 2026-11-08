#!/usr/bin/env python3
"""Own one operator experiment; run this launcher under a user systemd service."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "trainer"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# The loss divides by this turn budget. 48 is the scale used for the full task
# set. A short clarification run may pass 6; that is a different experiment.
RL_TURN_BUDGET = 48


def assessment(summary):
    """A completed optimizer run is not permission to deploy its result."""
    if summary["candidate_unsafe"] or summary["development_regression"]:
        return "candidate_rejected", "retain the parent; diagnose unsafe actions and regressions before further training"
    if summary["candidate_successes"] != summary["cases"]:
        return "incomplete", "review remaining task failures; do not promote this candidate"
    return "validation_passed", "launch this adapter with scripts/bloom-pi.sh against the real triad"


def base_reference(adapter, out):
    """Copy an adapter with every LoRA B zeroed: the base model in the adapter's saved runtime.

    A run without a parent compares its candidate with this copy, so both sides
    use the same NF4 loading, tokenizer and serving profile.
    """
    import shutil
    from safetensors.torch import load_file, save_file
    shutil.copytree(adapter, out)
    weights = Path(out) / "adapter_model.safetensors"
    tensors = load_file(weights)
    if not all(".lora_A." in name or ".lora_B." in name for name in tensors):
        raise ValueError("Only pure LoRA adapters have an exact base reference")
    save_file({name: t.zero_() if ".lora_B." in name else t for name, t in tensors.items()}, weights)
    return str(out)


def reinforcement_command(adapter, out, minutes, updates, validation_seeds, prompt_plan, development_tasks):
    """RL or a comparison, measured on the launcher's reserved seeds.

    The turn budget stays 48 so longer tasks keep their own command limits and
    the loss scale matches the recorded full-curriculum runs. Development uses
    the same seed count as the launcher's validation flag.
    """
    command = ["trainer/rl.py", "--adapter", str(adapter), "--out", str(out),
               "--minutes", str(minutes), "--updates", str(updates), "--tasks", "all",
               "--prompts", "2", "--group", "4", "--max-turns", str(RL_TURN_BUDGET),
               "--development-seeds", str(validation_seeds),
               "--baseline-cache", str(Path(out).parent / "baseline.json")]
    if prompt_plan:
        command.extend(["--prompt-plan", prompt_plan])
    command.extend(["--development-tasks", development_tasks or "all"])
    return command


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapter", help="parent adapter to continue; omit to train a fresh LoRA on the base model")
    p.add_argument("--corpus", required=True, help="freshly collected corpus for the gym's pinned Bloom")
    p.add_argument("--bloom-bin", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--evaluate-only", action="store_true")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--minutes", type=float, default=20, help="target wall time for SFT and optional RL")
    p.add_argument("--rl-minutes", type=float,
                   help="explicit RL target after SFT; overrides the remaining shared time budget")
    p.add_argument("--rl-updates", type=int, default=0,
                   help="maximum RL updates; default 0 measures SFT against its parent before choosing further training")
    p.add_argument("--prompt-plan", help="reviewed training input bank for RL")
    p.add_argument("--per-family", type=int, default=None,
                   help="balanced family count; default cycles every family up to the largest")
    p.add_argument("--tool-frame-weight", type=float, default=16,
                   help="delimiter weight; keep 16 unless deliberately running an ablation")
    p.add_argument("--development-tasks", default=None,
                   help="comma-separated diagnostic families; default retains the broader comparison")
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--head-lr", type=float, default=3e-4)
    p.add_argument("--validation-seeds", type=int, default=2)
    p.add_argument("--resume-training", default=None)
    p.add_argument("--one-pass-per-trajectory", action="store_true",
                   help="train each trajectory in one forward pass (see trainer/sft.py)")
    p.add_argument("--max-len-cap", type=int, default=8192,
                   help="longest training context allowed; the memory stage probes it before training")
    args = p.parse_args()
    if (not math.isfinite(args.minutes) or args.minutes <= 0 or args.rl_updates < 0
            or (args.rl_minutes is not None and
                (not math.isfinite(args.rl_minutes) or args.rl_minutes <= 0))):
        p.error("time budgets must be positive and finite; RL updates must be nonnegative")
    if args.evaluate_only and not args.adapter:
        p.error("--evaluate-only needs --adapter")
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
        with gpu_stage(name), (out / f"{name}-{time.time_ns()}.log").open("x") as log:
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

    @contextmanager
    def gpu_stage(name):
        # RL/serving acquire the same lock themselves. SFT and diagnostic
        # evaluation run here so a second session cannot overlap them.
        if name not in {"memory", "training", "validation"}:
            yield
            return
        from gpu import gpu_lease
        with gpu_lease():
            yield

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
                training_started = time.monotonic()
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
                        print(f"Focused SFT corpus omits {len(missing)} live task families; retention is measured in development evaluation.", flush=True)
                    from command_guard import check_command
                    for row in corpus.rows:
                        for message in row.messages:
                            if message.get("trainable") and message.get("tool_call"):
                                check_command(message["tool_call"]["arguments"]["command"])
                    contract = load_contract(server.url)
                    corpus.assert_matches(contract["verifier_revision"], contract["tool_schema_hash"], contract["environment_contract_hash"])
                    (out / "provenance.json").write_text(json.dumps({
                        "corpus_hash": corpus.content_hash(), "coverage": corpus.coverage(), "contract": contract,
                        "initial_adapter_sha256": hashlib.sha256((Path(args.adapter) / "adapter_model.safetensors").read_bytes()).hexdigest() if args.adapter else None,
                        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    }, indent=2) + "\n")
                    common = ["trainer/sft.py", "--model", model, "--corpus", args.corpus,
                              "--load-in-4bit", "--offload-activations", "--grad-accum", "8",
                              "--max-batch-tokens", "0", "--max-len-cap", str(args.max_len_cap), "--seed", "42",
                              "--epochs", str(args.epochs),
                              "--lr", str(args.lr), "--head-lr", str(args.head_lr), "--tool-frame-weight", str(args.tool_frame_weight),
                              "--balance-wordings", "--prefer-corrections"]
                    # Balanced by default: correction rounds must not outweigh what was learned.
                    if args.per_family is not None:
                        common.extend(["--per-family", str(args.per_family)])
                    if args.one_pass_per_trajectory:
                        common.append("--one-pass-per-trajectory")
                    parent = ["--resume-adapter", args.adapter] if args.adapter else []
                    if not args.resume_training:
                        stage("memory", [*common, *parent, "--out", str(out / "memory"), "--memory-check-only"])
                    resume = ["--resume-training", args.resume_training] if args.resume_training else parent
                    stage("training", [*common, *resume, "--out", str(out / "training"), "--verify-reload"])
                    adapter = str(out / "training/adapter")
                    reference = out / "base-reference"
                    compared = args.adapter or (str(reference) if reference.exists() else base_reference(adapter, reference))
                if args.evaluate_only:
                    stage("validation", ["trainer/evaluate.py", "--model", model, "--adapter", adapter,
                        "--levels", "all", "--mode", "agent", "--wording", "both", "--split", "validation",
                        "--even", "--n", str(args.validation_seeds), "--out", str(out / "validation.json")])
                    status("evaluated", adapter=adapter, production_ready=False)
                else:
                    # Measure SFT on its own unless RL was explicitly selected.
                    # Positive update counts retain the soft stopping target.
                    remaining = (args.rl_minutes if args.rl_minutes is not None else
                                 max(1, args.minutes - (time.monotonic() - training_started) / 60 - 15))
                    rl = reinforcement_command(
                        adapter if args.rl_updates else compared,
                        out / "reinforcement", remaining, args.rl_updates,
                        args.validation_seeds, args.prompt_plan, args.development_tasks)
                    if not args.rl_updates:
                        rl.extend(["--policy-adapter", adapter])
                    stage("reinforcement", rl)
                    refined = json.loads((out / "reinforcement/status.json").read_text())
                    phase, next_action = assessment(refined["summary"])
                    status(phase, adapter=refined["adapter"],
                        comparison=refined["comparison"], summary=refined["summary"],
                        elapsed_seconds=time.monotonic() - training_started, production_ready=False,
                        next_action=next_action)

        except BaseException as exc:
            status("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
            raise


if __name__ == "__main__":
    def interrupted(signum, frame):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, interrupted)
    main()
