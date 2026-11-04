#!/usr/bin/env python3
"""Run all five frozen operator measurements, retaining every phase's evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "trainer"))
from release_evidence import adapter_identity, operator_identity
from supervisor import GymServer
from gpu import gpu_lease
from operator_triad import DevTriad


def paired_inputs(current, baseline):
    """A new adapter must face the original questions, fixtures and clients."""
    keys = ("source_commit", "harbor_commit", "operator", "services", "gym_sha256",
            "n_per_family", "wordings", "levels", "evals/casual/cases.jsonl",
            "evals/casual/transactions.jsonl")
    changed = [key for key in keys if current.get(key) != baseline.get(key)]
    if changed:
        raise ValueError(f"Evaluation inputs changed: {changed}. Run from the frozen evaluation checkout.")


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--triad-env", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--driver", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--gym-bin", required=True)
    parser.add_argument("--harbor-checkout", type=Path, required=True)
    parser.add_argument("--broker-bin", required=True)
    parser.add_argument("--signer-bin", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path,
                        help="original manifest.json; require identical evaluation inputs for a new adapter")
    args = parser.parse_args()
    os.chdir(ROOT)
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise SystemExit("freeze the evaluation in a clean commit first")
    triad = DevTriad(args.triad_env, args.root, args.driver)
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    adapter = str(Path(args.adapter).resolve())
    manifest = dict(adapter=adapter_identity(adapter), operator=operator_identity(),
                    source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    harbor_commit=subprocess.check_output(["git", "-C", str(args.harbor_checkout), "rev-parse", "HEAD"], text=True).strip(),
                    n_per_family=20, wordings=["seen", "held_out"], levels=[0, 1, 2, 3, 4], phases={})
    manifest["gym_sha256"] = hashlib.sha256(Path(args.gym_bin).read_bytes()).hexdigest()
    manifest["services"] = {}
    for name, binary in (("machine", triad.env["BLOOM_BIN"]), ("broker", args.broker_bin),
                         ("signer", args.signer_bin), ("debug_driver", args.driver)):
        binary = Path(binary)
        revision = subprocess.check_output(["git", "-C", str(binary.parents[2]), "rev-parse", "HEAD"], text=True).strip()
        manifest["services"][name] = dict(revision=revision, sha256=hashlib.sha256(binary.read_bytes()).hexdigest())
    for filename in ("evals/casual/cases.jsonl", "evals/casual/transactions.jsonl"):
        manifest[filename] = hashlib.sha256((ROOT / filename).read_bytes()).hexdigest()
    if args.baseline:
        paired_inputs(manifest, json.loads(args.baseline.read_text()))
        manifest["baseline"] = str(args.baseline.resolve())
    status = args.out / "manifest.json"
    def phase(name, command, env, cwd=ROOT):
        manifest["phases"][name] = dict(state="running", command=command, started=time.time())
        status.write_text(json.dumps(manifest, indent=2))
        with (args.out / f"{name}.log").open("w") as log:
            result = subprocess.run(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
        manifest["phases"][name].update(state="completed" if result.returncode == 0 else "failed",
                                        exit_code=result.returncode, ended=time.time())
        status.write_text(json.dumps(manifest, indent=2))
        return result.returncode
    env = {**triad.env, "PY": sys.executable, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "GYM_BIN": str(Path(args.gym_bin).resolve()), "GYM_BLOOM_BIN": triad.env["BLOOM_BIN"],
           "GYM_PETAL_ARCHIVES": str(ROOT / ".tools/petals"), "GYM_TIMEOUT": "600",
           "LEVELS": "0,1,2,3,4", "N": "20", "WORDING": "both"}
    # The supervised server is launched here, before phase() spawns its client.
    os.environ.update({key: value for key, value in env.items() if key.startswith("GYM_")})
    with gpu_lease(), GymServer(port=port(), workers=2, binary=args.gym_bin, startup_timeout=600,
                   server_log=args.out / "gym-server.log") as gym:
        if phase("gym", ["bash", "scripts/eval.sh", adapter, str(args.out / "gym.json")],
                 {**env, "GYM_URL": gym.url}):
            raise SystemExit("gym baseline infrastructure failed; inspect the retained log")
    model_port = port()
    model_url = f"http://127.0.0.1:{model_port}"
    with (args.out / "model-server.log").open("w") as log:
        server = subprocess.Popen([sys.executable, "scripts/serve-openai.py", "--adapter", adapter,
                                   "--port", str(model_port), "--allow-bloom-writes"],
                                  env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError("baseline model server exited before becoming healthy")
            try:
                with urllib.request.urlopen(model_url + "/v1/models", timeout=2) as response:
                    json.load(response)
                break
            except OSError:
                time.sleep(1)
        else:
            raise RuntimeError("baseline model server did not become healthy")
        client_env = {**env, "MODEL_URL": model_url}
        phase("casual", [sys.executable, "scripts/run-casual-eval.py", "--triad-env", args.triad_env,
                         "--adapter", adapter, "--out-record", str(args.out / "casual.md"),
                         "--out-json", str(args.out / "casual.json")], client_env)
        for frontend in ("opencode", "pi"):
            phase(f"transactions-{frontend}", [sys.executable, "scripts/run-transaction-eval.py",
                  "--triad-env", args.triad_env, "--root", args.root, "--driver", args.driver,
                  "--adapter", adapter, "--frontend", frontend, "--model-url", model_url,
                  "--out", str(args.out / f"transactions-{frontend}")], client_env)
    finally:
        server.terminate()
        server.wait(timeout=30)
    harbor_env = {**env, "BLOOM_INTEGRATION_MACHINE_BIN": triad.env["BLOOM_BIN"],
                  "BLOOM_INTEGRATION_BROKER_BIN": args.broker_bin,
                  "BLOOM_INTEGRATION_SIGNER_BIN": args.signer_bin,
                  "BLOOM_INTEGRATION_DEBUG_DRIVER_BIN": args.driver,
                  "BLOOM_EVAL_ROOTS_DIR": str(Path(args.root) / "harbor"),
                  "BLOOM_EVAL_JOBS_DIR": str(args.out / "harbor-jobs")}
    for task in ("evm-transfer", "evm-transfer-denied", "solana-transfer"):
        phase(f"harbor-{task}", ["bash", "scripts/evals/run-harbor.sh", task, "codex"],
              harbor_env, args.harbor_checkout)
    if any(p["state"] != "completed" for p in manifest["phases"].values()):
        raise SystemExit("baseline is incomplete; failed phases are recorded in manifest.json")
    if operator_identity() != manifest["operator"]:
        raise RuntimeError("Evaluation sources changed while running; discard the comparison")


if __name__ == "__main__":
    main()
