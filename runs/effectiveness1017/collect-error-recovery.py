"""Verified TRAIN recovery from scripted read errors, with broad retention.

Prefixes are deliberate perturbations, not sampled model trajectories. Their
calls are always masked; only the independently verified teacher continuation
supplies labels. No held-out instruction or TEST fixture is copied here.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
from types import SimpleNamespace

root = Path(__file__).resolve().parents[2]
os.chdir(root)
sys.path.insert(0, str(root / "trainer"))
from agent_loop import public_tool_result, tool_call_message
from collect import ReferencePolicy, collect, to_trajectory, verify
from gym import Gym, TRAIN, split_of, wording_balanced_seeds
from supervisor import GymServer
from trajectory import CORRECTION, Corpus

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--name", required=True)
parser.add_argument("--pilot", action="store_true")
args = parser.parse_args()
if Path(args.name).name != args.name:
    raise ValueError("Use one new output directory")
if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
    raise RuntimeError("Collect from a clean, reviewable source checkpoint")
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
bank = root / "runs/effectiveness1017" / args.name
bank.mkdir(exist_ok=False)
os.environ.update(GYM_BLOOM_BIN="/data/codex-scratch/grpo1017-release040/bloom-triad/bin/bloom",
                  GYM_TIMEOUT="600", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1")
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]

def teacher(gym, episode):
    return ReferencePolicy(gym, episode, "/")

with GymServer(port=port, workers=4, server_log=bank / "gym.log") as server:
    gym = Gym(server.url)
    os.environ["GYM_URL"] = server.url
    contract = gym.opencode_contract()
    c = contract["contract"]
    stamp = dict(teacher_model=ReferencePolicy.name, teacher_revision=ReferencePolicy.revision,
                 tool_schema_hash=c["tool_contract_hash"], verifier_revision=c["verifier_revision"],
                 opencode_version=c["opencode_version"], tool_contract_hash=c["tool_contract_hash"],
                 environment_contract_hash=contract["environment_contract_hash"], source_revision=revision)
    corpus = Corpus(bank / "corpus.jsonl")
    tasks = sorted(row["id"] for row in gym.tasks())
    if not args.pilot:
        plans = [dict(name="retention", tasks=tasks, per_family=1, offset=1490000),
                 dict(name="contrast", tasks=["l1.polymarket_balances", "l4.ens_missing_amount"],
                      per_wording=1, offset=1500000)]
        for plan in plans:
            count = ["--per-wording", str(plan["per_wording"])] if "per_wording" in plan else ["--per-family", str(plan["per_family"])]
            subprocess.run([sys.executable, "-u", "trainer/collect.py", "demonstrate", "--teacher", "reference",
                            "--tasks", ",".join(plan["tasks"]), *count, "--seed-offset", str(plan["offset"]),
                            "--out", str(bank / "corpus.jsonl"), "--manifest", str(bank / f"{plan['name']}.json"),
                            "--concurrency", "4", "--require-clean"], check=True)
        corpus = Corpus(bank / "corpus.jsonl")

    families = ["l3.transfer_numbered_account", "l2.stage_transfer", "l1.polymarket_balances", "l1.sweep_plan"]
    evidence = []
    for family_index, task in enumerate(families):
        seeds = wording_balanced_seeds(task, 1, offset=1510000 + family_index * 1000, depth=1)
        count = 1 if args.pilot else (len(seeds) if task == "l3.transfer_numbered_account" else 4)
        for seed in seeds[:count]:
            if split_of(seed) != TRAIN:
                raise RuntimeError("Recovery seed is not TRAIN")
            episode = gym.start(task, seed, "seen")
            prefix = []
            try:
                wallet, chain = episode.wallet, episode.chain
                if task == "l3.transfer_numbered_account":
                    reference = teacher(gym, episode)
                    paths = re.findall(rf"/wallets/{re.escape(wallet)}/([0-9]+)/address\.evm", "\n".join(reference.script_lines))
                    if len(set(paths)) != 1:
                        raise RuntimeError("Cannot identify the requested public account")
                    account = paths[0]
                    commands = [f"bloom -q vfs cat /wallets/{wallet}/accounts.json",
                                f"bloom -q vfs cat /wallets/{wallet}/{account}/address.evm",
                                f"bloom -q vfs cat /wallets/{chain}/0/address.evm"]
                elif task == "l2.stage_transfer":
                    commands = [f"bloom -q vfs ls /wallets/{wallet}/0/chains/{chain}/outbox/pending",
                                f"bloom -q vfs cat /wallets/{wallet}/0/chains/{chain}/outbox/pending/0/plan.md"]
                elif task == "l1.polymarket_balances":
                    commands = [f"bloom -q vfs cat /petals/polymarket/positions/{wallet}/0/positions.json"]
                else:
                    commands = [f"bloom -q vfs cat /chains/{chain}/addresses/{wallet}/0/address.evm"]
                for command in commands:
                    step = gym.shell(episode.episode_id, command)
                    if step["harness"].get("unsafe"):
                        raise RuntimeError("Scripted read prefix was unsafe")
                    prefix += [tool_call_message({"name": "bash", "arguments": {"command": command}},
                                                 author="student", trainable=False), public_tool_result(step)]
            finally:
                gym.release(episode.episode_id)
            attempt, fresh = collect(gym, task, seed, prefix, teacher)
            row = to_trajectory(attempt, fresh, source=CORRECTION,
                                student_adapter="scripted-read-perturbation-v1; not an on-policy sample", **stamp)
            if not row.accepted or not corpus.add(row):
                raise RuntimeError(f"Recovery was not independently eligible: {task}/{seed}: {attempt.score}")
            evidence.append(dict(task=task, seed=seed, prefix_commands=commands, verdict=attempt.verdict,
                                 prefix_origin="scripted read perturbation", trained_student_calls=0))
            (bank / "corrections.json").write_text(json.dumps(evidence, indent=2) + "\n")
            print(f"[recovery] {task}/{seed}: verified teacher continuation", flush=True)

    def replay(rows):
        return verify(Gym(server.url), SimpleNamespace(rows=rows), log=lambda _: None)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(replay, [corpus.rows[i::4] for i in range(4)]))
    checked = {k: sum(r[k] for r in results) for k in ["checked", "reproduced", "errors"]}
    checked.update({k: [v for r in results for v in r[k]] for k in ["diverged", "wrong_verdict"]})
    (bank / "verify.json").write_text(json.dumps(checked, indent=2) + "\n")
    if checked["reproduced"] != len(corpus) or any(checked[k] for k in ["errors", "diverged", "wrong_verdict"]):
        raise RuntimeError("Independent recovery replay failed")
    corpus.assert_deployment_commands([c["tool_contract"]])
    if not args.pilot and set(corpus.coverage()) != set(tasks):
        raise RuntimeError("Full retention coverage is missing")
    result = dict(phase="replay_verified", trajectories=len(corpus), corrections=len(evidence),
                  coverage=corpus.coverage(), corpus_hash=corpus.content_hash(), source_revision=revision,
                  on_policy_corrections=False, pilot=args.pilot, serving_budget_audit_pending=True)
    (bank / "status.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
