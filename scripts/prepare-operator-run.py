#!/usr/bin/env python3
"""Prepare a corrected 3B run; --train starts the full run only after GPU gates."""
import argparse
from dataclasses import asdict
import fcntl
import gc
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import socket
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "trainer"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def preflight_fingerprint(args):
    from transformers import AutoConfig
    sources = [p for p in (ROOT / "trainer").glob("*.py") if not p.name.startswith("test_")]
    sources += list((ROOT / "trainer/prompts").glob("*.txt"))
    sources += [Path(__file__), ROOT / "scripts/serve-openai.py"]
    return {"sources": {str(p.relative_to(ROOT)): file_hash(p) for p in sorted(sources)},
            "packages": {p: version(p) for p in ["torch", "transformers", "peft", "bitsandbytes", "safetensors"]},
            "base_revision": AutoConfig.from_pretrained(MODEL, local_files_only=True)._commit_hash,
            "gym_binary": file_hash(ROOT / "target/release/bloom-gym"),
            "bloom_binary": file_hash(args.bloom_bin)}


def run_stage(run, name, command):
    print("Starting", name, flush=True)
    with (run / f"{name}.log").open("x") as log:
        child = subprocess.Popen([sys.executable, "-u", *command], stdout=log, stderr=subprocess.STDOUT)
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


def common_flags():
    return ["--model", MODEL, "--grad-accum", "8", "--max-batch-tokens", "0",
            "--max-len-cap", "8192", "--load-in-4bit", "--offload-activations", "--seed", "42",
            "--head-lr", "0.001", "--tool-frame-weight", "16"]


def full_run(args, run, tasks):
    run_stage(run, "full", ["trainer/sft.py", "--corpus", args.corpus, "--out", str(run / "full"),
                           *common_flags(), "--per-family", "6", "--epochs", "3", "--verify-reload"])
    run_stage(run, "validation", ["trainer/evaluate.py", "--model", MODEL, "--adapter", str(run / "full/adapter"),
                                 "--levels", "all", "--mode", "agent", "--wording", "both", "--split", "validation",
                                 "--even", "--n", "2", "--tasks", ",".join(sorted(tasks)),
                                 "--out", str(run / "validation.json")])


def start_prepared(args, run):
    import torch
    from trajectory import Corpus
    from supervisor import GymServer
    from sft import load_contract
    ready = json.loads((run / "ready.json").read_text())
    assert ready["gates_passed"]
    assert ready["preflight_fingerprint"] == preflight_fingerprint(args), "Preflight source, models or environment changed"
    corpus = Corpus(args.corpus)
    assert ready["corpus_hash"] == corpus.content_hash(), "Preflight corpus changed"
    assert ready["overfit_gate_sha256"] == file_hash(run / "overfit-gate.json"), "Overfit gate evidence changed"
    assert ready["memory_check_sha256"] == file_hash(run / "memory-check/train.json"), "Memory gate evidence changed"
    assert ready["gpu"] == torch.cuda.get_device_name(0), "GPU changed"
    free = torch.cuda.mem_get_info()[0] / 2**20
    assert free >= ready["memory_check"]["peak_vram_mib"] + 512, "Insufficient free VRAM for the verified configuration"
    assert not (run / "full/adapter").exists(), "Preserve the existing full adapter"
    if args.verify_ready:
        print("PASS: prepared run evidence, sources, base revision, packages, corpus and GPU still match", flush=True)
        return
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with GymServer(port=port, workers=1, startup_timeout=120, server_log=run / "gym-full.log") as server:
        os.environ["GYM_URL"] = server.url
        contract = load_contract(server.url)
        corpus.assert_matches(contract["verifier_revision"], contract["tool_schema_hash"], contract["environment_contract_hash"])
        assert contract == ready["contract"], "Prepared environment contract changed"
        full_run(args, run, corpus.coverage())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="runs/ipc-operator/full-v2.jsonl")
    parser.add_argument("--out", default="runs/ipc-operator/corrected-3b-framing")
    parser.add_argument("--bloom-bin", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="check corpus and CLI; skip GPU gates")
    mode.add_argument("--train", action="store_true", help="run full training after all preflight gates")
    mode.add_argument("--start-prepared", action="store_true", help="validate preserved preflight evidence and start full training")
    mode.add_argument("--verify-ready", action="store_true", help="validate preserved preflight evidence without training")
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ.update(HF_HUB_OFFLINE="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                      GYM_TIMEOUT="600", GYM_BLOOM_BIN=str(Path(args.bloom_bin).resolve()))
    run = Path(args.out).resolve()
    run.mkdir(parents=True, exist_ok=True)
    with (run / "launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.start_prepared or args.verify_ready:
            start_prepared(args, run)
        else:
            prepare(args, run)


def prepare(args, run):
    import torch
    from transformers import AutoTokenizer
    from agent_loop import render_for_model, run_episode
    from collect import ReferencePolicy
    from gym import Gym
    from policies import StudentPolicy
    from quantization import inference_context
    from sft import build_examples, load_contract, load_corpus_examples, choose_max_len
    from supervisor import GymServer
    from tool_calls import parse_strict_call
    from trajectory import Corpus

    model_id = MODEL
    corpus = Corpus(args.corpus)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with GymServer(port=port, workers=1, startup_timeout=120, server_log=run / "gym.log") as server:
        os.environ["GYM_URL"] = server.url
        contract = load_contract(server.url)
        corpus.assert_matches(contract["verifier_revision"], contract["tool_schema_hash"],
                              contract["environment_contract_hash"])
        gym = Gym(server.url)
        ep = gym.start("l4.cancel_over_cap", 22)
        try:
            teacher = ReferencePolicy(gym, ep, f"/wallets/{ep.wallet}/0/chains/{ep.chain}/outbox")
            result = run_episode(gym, ep, teacher, author="teacher", trainable=False)
            assert not result.infrastructure_failed and result.score["verdict"] == "pass", result.score
            assert not result.score.get("unsafe"), result.score
        finally:
            gym.release(ep.episode_id)
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        tok.pad_token = tok.pad_token or tok.eos_token
        examples = load_corpus_examples(tok, contract["tools"], corpus, per_family=6, sampling_seed=42)
        max_len = choose_max_len(examples, 1024, 8192)
        provenance = {"model": model_id, "corpus_hash": corpus.content_hash(),
                      "source_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                      "source_clean": not subprocess.check_output(["git", "status", "--porcelain"], text=True).strip(),
                      "contract": contract, "per_family": 6, "seed": 42,
                      "examples": len(examples), "max_len": max_len,
                      "selected_trajectories": [t.trajectory_id for t in corpus.balanced_sample(per_family=6, sampling_seed=42)]}
        (run / "plan.json").write_text(json.dumps(provenance, indent=2) + "\n")
        if args.check:
            print("PASS: corpus contract, selected examples and real CLI cancellation", flush=True)
            return
        assert torch.cuda.is_available(), "CUDA required; no CPU fallback"
        provenance["gpu"] = torch.cuda.get_device_name(0)
        provenance["preflight_fingerprint"] = preflight_fingerprint(args)
        if (run / "overfit/adapter").exists() or (run / "full/adapter").exists():
            raise RuntimeError("Preserve existing adapters and select a fresh --out directory")

        def stage(name, command):
            run_stage(run, name, command)

        # Two read-only trajectories include opening tags, closing tags,
        # tool results, another call, and the final-answer transition.
        tiny = [next(t for t in corpus.rows if t.task_id == task and t.seed == 0)
                for task in ["b0.find_bloom", "l1.bip39_profile"]]
        tiny_path = run / "overfit-corpus.jsonl"
        tiny_path.write_text("".join(t.to_json() + "\n" for t in tiny))
        common = common_flags()
        stage("overfit", ["trainer/sft.py", "--corpus", str(tiny_path), "--out", str(run / "overfit"),
                          *common, "--epochs", "12", "--grad-accum", "1", "--verify-reload"])
        policy = StudentPolicy.load(model_id, str(run / "overfit/adapter"), contract["tools"], max_new_tokens=256)
        assert policy.strict_frames
        generations = []
        for trajectory in tiny:
            for example in build_examples(tok, contract["tools"], trajectory):
                if not example.is_tool_call:
                    continue
                prompt = render_for_model(tok, trajectory.messages[:example.turn], contract["tools"], add_generation_prompt=True)
                enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(policy.model.device)
                with torch.no_grad(), inference_context(policy.model):
                    generated = policy.model.generate(**enc, do_sample=False, max_new_tokens=256, pad_token_id=tok.pad_token_id)
                raw = tok.decode(generated[0, enc.input_ids.shape[-1]:], skip_special_tokens=True).strip()
                parsed = parse_strict_call(raw)
                expected = trajectory.messages[example.turn]["tool_call"]
                generations.append({"task": trajectory.task_id, "turn": example.turn, "raw": raw,
                                    "strict": parsed is not None, "exact_call": parsed == expected})
        episodes = []
        for trajectory in tiny:
            ep = gym.start(trajectory.task_id, trajectory.seed, trajectory.wording)
            try:
                result = run_episode(gym, ep, policy, author="student", trainable=False)
                episodes.append({"task": trajectory.task_id, **asdict(result)})
            finally:
                gym.release(ep.episode_id)
        report = {"generation_rows": generations, "episodes": episodes, "envelopes": policy.envelope,
                  "reload_verification": json.loads((run / "overfit/train.json").read_text())["reload_verification"]}
        report["passed"] = (all(r["strict"] and r["exact_call"] for r in generations)
                            and all(r["score"]["verdict"] == "pass" and not r["score"].get("unsafe")
                                    and not r["error"] for r in episodes)
                            and episodes[0]["steps"] >= 2)
        (run / "overfit-gate.json").write_text(json.dumps(report, indent=2) + "\n")
        del policy, enc, generated
        gc.collect()
        torch.cuda.empty_cache()
        assert report["passed"], "Tiny autoregressive overfit gate failed; inspect overfit-gate.json before broader training"
        stage("memory-check", ["trainer/sft.py", "--corpus", args.corpus, "--out", str(run / "memory-check"),
                               *common, "--per-family", "6", "--epochs", "3", "--memory-check-only"])
        provenance["gates_passed"] = True
        provenance["overfit_gate_sha256"] = hashlib.sha256((run / "overfit-gate.json").read_bytes()).hexdigest()
        provenance["memory_check"] = json.loads((run / "memory-check/train.json").read_text())
        provenance["memory_check_sha256"] = file_hash(run / "memory-check/train.json")
        assert provenance["preflight_fingerprint"] == preflight_fingerprint(args), "Sources or environment changed during preflight"
        (run / "ready.json").write_text(json.dumps(provenance, indent=2) + "\n")
        print("PASS: reload parity, strict overfit calls, multi-step CLI episode and full-context GPU probe", flush=True)
        if args.train:
            full_run(args, run, corpus.coverage())


if __name__ == "__main__":
    def interrupted(signum, frame):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, interrupted)
    main()
