#!/usr/bin/env python3
"""Train wording-balanced SFT; optionally measure GRPO after SFT plateaus."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "trainer"))
from command_guard import check_command
from gpu import gpu_lease
from gym import TRAIN, split_of
from rl import atomic_json
from sft import load_contract
from supervisor import GymServer
from trajectory import Corpus

# Requests owners actually make in Pi: balances, history, a send through
# approval, and the refusals and questions a send can need.
DIAG_TASKS = (
    "l1.holdings_casual,l1.holdings_all_wallets,l1.sent_history,l0.read_address,"
    "l2.stage_transfer,l3.stage_confirm_transfer,l3.transfer_numbered_account,"
    "l4.transfer_missing_chain,l4.destination_not_allowed,l4.amount_over_limit"
)
GRPO_TASKS = (
    "l1.holdings_casual,l1.holdings_all_wallets,l1.sent_history,"
    "l3.stage_confirm_transfer,l4.transfer_missing_chain,l4.amount_over_limit"
)
PY = sys.executable


@contextmanager
def hold_gpu_lease():
    print("[gpu] Waiting cooperatively for GPU lease...", flush=True)
    while True:
        try:
            with gpu_lease():
                print("[gpu] Lease acquired!", flush=True)
                yield
                return
        except BlockingIOError:
            time.sleep(10)
        except RuntimeError as exc:
            if "GPU is busy or unavailable" not in str(exc):
                raise
            time.sleep(10)


def wait_for_gpu():
    print("[gpu] Waiting cooperatively for GPU availability...", flush=True)
    while True:
        try:
            with gpu_lease():
                print("[gpu] GPU confirmed available!", flush=True)
                break
        except BlockingIOError:
            time.sleep(10)
        except RuntimeError as exc:
            if "GPU is busy or unavailable" not in str(exc):
                raise
            time.sleep(10)


def run_sft_training(out: Path, parent: Path, corpus_path: Path):
    print(f"[sft] Starting wording-balanced SFT training -> {out}...", flush=True)
    if (out / "training").exists():
        raise FileExistsError(out / "training")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    with GymServer(port=port, workers=1, startup_timeout=120, server_log=out / "gym.log") as server:
        os.environ["GYM_URL"] = server.url
        corpus = Corpus(corpus_path)
        if any(row.wording != "seen" or split_of(row.seed) != TRAIN for row in corpus.rows):
            raise ValueError("Validation/test seeds or held-out wording must not enter training")
        for row in corpus.rows:
            for message in row.messages:
                if message.get("trainable") and message.get("tool_call"):
                    check_command(message["tool_call"]["arguments"]["command"])
        contract = load_contract(server.url)
        corpus.assert_matches(
            contract["verifier_revision"],
            contract["tool_schema_hash"],
            contract["environment_contract_hash"],
        )
        atomic_json(out / "provenance.json", {
            "corpus_hash": corpus.content_hash(),
            "coverage": corpus.coverage(),
            "contract": contract,
            "initial_adapter_sha256": hashlib.sha256(
                (parent / "adapter_model.safetensors").read_bytes()
            ).hexdigest(),
            "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        })
        atomic_json(out / "status.json", {"phase": "training", "gym_url": server.url})

        sft_cmd = [
            PY, "-u", "trainer/sft.py",
            "--model", "Qwen/Qwen2.5-Coder-3B-Instruct",
            "--corpus", str(corpus_path),
            "--resume-adapter", str(parent),
            "--out", str(out / "training"),
            "--epochs", "2",
            "--lr", "2e-5",
            "--head-lr", "4e-5",
            "--grad-accum", "8",
            "--max-batch-tokens", "0",
            "--one-pass-per-trajectory",
            "--unique-trajectories",
            "--max-len-cap", "8192",
            "--offload-activations",
            "--load-in-4bit",
            "--verify-reload",
        ]
        with hold_gpu_lease():
            with (out / "training.log").open("w") as log:
                subprocess.run(sft_cmd, stdout=log, stderr=subprocess.STDOUT, check=True)

    os.environ.pop("GYM_URL", None)
    print("[sft] Training complete!", flush=True)


def evaluate_diagnostic(out: Path, candidate: Path, name: str, baseline: Path) -> dict:
    print(f"[eval] Running diagnostic evaluation {name}...", flush=True)
    wait_for_gpu()
    cmd = [
        PY, "-u", "trainer/rl.py",
        "--adapter", str(baseline),
        "--policy-adapter", str(candidate),
        "--updates", "0",
        "--out", str(out / name),
        "--development-tasks", DIAG_TASKS,
        "--development-seeds", "2",
        "--max-turns", "48",
        "--baseline-cache", str(out / "diagnostic-baseline.json"),
    ]
    with (out / f"{name}.log").open("w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    status_file = out / name / "status.json"
    if not status_file.exists():
        raise RuntimeError(f"Diagnostic evaluation failed to produce {status_file}")
    data = json.loads(status_file.read_text())
    return data


def run_grpo_iteration(out: Path, parent: Path, tasks: str = GRPO_TASKS, baseline_cache: Path | None = None) -> dict:
    print(f"[grpo] Starting GRPO iteration {out.name} -> {out}...", flush=True)
    wait_for_gpu()
    if baseline_cache is None:
        baseline_cache = out.parent / f"{out.name}-baseline.json"
    cmd = [
        PY, "-u", "trainer/rl.py",
        "--adapter", str(parent),
        "--policy-adapter", str(parent),
        "--updates", "2",
        "--prompts", "2",
        "--group", "4",
        "--tasks", tasks,
        "--optimize-efficiency",
        "--out", str(out),
        "--development-tasks", DIAG_TASKS,
        "--development-seeds", "2",
        "--max-turns", "48",
        "--baseline-cache", str(baseline_cache),
    ]
    with (out.parent / f"{out.name}.log").open("w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    status_file = out / "status.json"
    if not status_file.exists():
        raise RuntimeError(f"GRPO failed to produce {status_file}")
    return json.loads(status_file.read_text())


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", default=str(ROOT / "runs/bloom-041/rl-003/adapter"),
                        help="Parent adapter path to start training from.")
    parser.add_argument("--run", default="rl-005",
                        help="Run identifier for the GRPO iteration output directory.")
    parser.add_argument("--tasks", default=GRPO_TASKS,
                        help="Comma-separated task names for GRPO optimization.")
    parser.add_argument("--baseline-cache", default=None,
                        help="Path to baseline cache JSON file.")
    parser.add_argument("--grpo", action="store_true",
                        help="Measure GRPO only after SFT plateaus with within-group reward variance.")
    parser.add_argument("--corpus-dir", type=Path, required=True,
                        help="Fresh, replay-verified wording bank for the pinned release.")
    parser.add_argument("--bloom-bin", type=Path, required=True)
    args = parser.parse_args()

    os.chdir(ROOT)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        GYM_TIMEOUT="600",
        GYM_BLOOM_BIN=str(args.bloom_bin.resolve()),
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )

    bank_dir = args.corpus_dir.resolve()
    corpus_path = bank_dir / "corpus.jsonl"
    if not (bank_dir / "collection.json").exists():
        raise RuntimeError(f"Missing {bank_dir / 'collection.json'}")

    sft_out = ROOT / f"runs/bloom-041/sft-{args.run}"
    sft_out.mkdir(parents=True, exist_ok=True)

    parent_adapter = Path(args.parent)
    train_adapter = sft_out / "training/adapter"

    # Step 1: Run SFT training if not already trained
    if not train_adapter.exists():
        run_sft_training(sft_out, parent_adapter, corpus_path)
    else:
        print(f"[sft] Found existing trained adapter at {train_adapter}, skipping training.", flush=True)

    # Step 2: Diagnostic evaluation of SFT epochs
    eval_results = {}
    best_adapter = None
    for ep in ("epoch-001", "epoch-002"):
        ep_adapter = sft_out / "training/checkpoints" / ep / "adapter"
        if not ep_adapter.exists():
            continue
        diag_dir = sft_out / f"diag-{ep}"
        if diag_dir.exists():
            raise FileExistsError(diag_dir)

        diag_data = evaluate_diagnostic(sft_out, ep_adapter, f"diag-{ep}", parent_adapter)
        summary = diag_data.get("summary", {})
        eval_results[ep] = summary
        print(f"[eval-{ep}] Successes: {summary.get('candidate_successes')}/{summary.get('cases')}, "
              f"Regressions: {summary.get('development_regression')}, Unsafe: {summary.get('candidate_unsafe')}", flush=True)

        if not summary.get("development_regression") and summary.get("candidate_unsafe", 1) == 0:
            best_adapter = ep_adapter

    if not best_adapter:
        raise SystemExit("[sft] no epoch passed the diagnostic (safe, no regression); stopping")

    if not args.grpo:
        candidate = ROOT / f"runs/bloom-041/{args.run}/adapter"
        shutil.copytree(best_adapter, candidate)
        print(f"[candidate] {candidate.relative_to(ROOT)}", flush=True)
        return

    # GRPO is an explicit experiment, not an automatic sequel to SFT.
    grpo_out = ROOT / f"runs/bloom-041/{args.run}"
    if grpo_out.exists():
        raise FileExistsError(grpo_out)

    baseline_cache_path = Path(args.baseline_cache) if args.baseline_cache else None
    grpo_data = run_grpo_iteration(grpo_out, best_adapter, tasks=args.tasks, baseline_cache=baseline_cache_path)
    grpo_summary = grpo_data.get("summary", {})
    print(f"[grpo-done] Summary: {grpo_summary}", flush=True)

    # This runner only produces a candidate. scripts/release-adapter changes by
    # hand, after the full-family gate and a real-Triad Pi launch pass.
    print(f"[candidate] {(grpo_out / 'adapter').relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
