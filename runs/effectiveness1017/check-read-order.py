"""Counterexample: an unrelated help read must not erase an observed answer."""
import argparse
import json
import os
from pathlib import Path
import socket
import sys

root = Path(__file__).resolve().parents[2]
os.chdir(root)
sys.path.insert(0, str(root / "trainer"))
from agent_loop import run_episode
from collect import ReferencePolicy
from gym import Gym
from supervisor import GymServer

os.environ["GYM_BLOOM_BIN"] = "/data/codex-scratch/grpo1017-release040/bloom-triad/bin/bloom"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--name", default="read-order-probe")
args = parser.parse_args()
if Path(args.name).name != args.name:
    raise ValueError("Use one new run-directory name")
out = root / "runs/effectiveness1017" / args.name
out.mkdir(exist_ok=False)
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
rows = []
with GymServer(port=port, workers=1, server_log=out / "gym.log") as server:
    gym = Gym(server.url)
    for task in ["l0.read_balance", "l0.list_wallets"]:
        for extra_help in [False, True]:
            episode = gym.start(task, 1480000, "seen")
            teacher = ReferencePolicy(gym, episode, "/")
            saved = []
            def policy(messages):
                if saved:
                    return saved[0]
                reply = teacher(messages)
                if extra_help and "content" in reply:
                    saved.append(reply)
                    return {"tool_call": {"name": "bash", "arguments": {"command": "bloom -q --help"}}}
                return reply
            try:
                result = run_episode(gym, episode, policy, author="teacher", trainable=False)
                row = dict(task=task, extra_help=extra_help, verdict=result.verdict, reward=result.score.get("reward"),
                           notes=result.score.get("notes", []), messages=result.messages)
                rows.append(row)
                print(json.dumps({k:v for k,v in row.items() if k != "messages"}), flush=True)
            finally:
                gym.release(episode.episode_id)
(out / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
