"""Replay actual TRAIN failures before/after approval and recover independently."""
import json
import socket
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "trainer"))
if "--candidate" in sys.argv:
    sys.path.insert(0, str(Path(__file__).parent / "recovery-fix"))
from supervisor import GymServer
from gym import Gym
import trajectory
from collect import collect, ReferencePolicy, acceptable_recovery
from agent_loop import APPROVAL_GRANTED_TURN

base = Path(__file__).parent
row = json.loads((base / "grpo-trial/update-001-d97d45eb.json").read_text())["rows"][4]
messages = row["messages"]
approval = next(i for i, m in enumerate(messages) if m.get("content") == APPROVAL_GRANTED_TURN)
cuts = [("before_challenge", messages[2:approval - 3]),
        ("before_boundary", messages[2:approval - 1]),
        ("after_approval", messages[2:approval + 1]),
        ("after_empty_sent", messages[2:approval + 3])]
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
results = []
with GymServer(port=port, workers=1, startup_timeout=180) as server:
    gym = Gym(server.url)
    for name, prefix in cuts:
        try:
            attempt, episode = collect(gym, row["task_id"], row["seed"], prefix,
                lambda g, e: ReferencePolicy(g, e, f"/wallets/{e.wallet}/0/chains/{e.chain}/outbox"))
            item = dict(name=name, accepted=acceptable_recovery(attempt, row["task_id"]),
                        verdict=attempt.verdict, score=attempt.score, messages=attempt.messages)
            print(name, item["accepted"], attempt.verdict, attempt.score.get("notes"), flush=True)
        except Exception as error:
            item = dict(name=name, accepted=False, error=str(error))
            print(name, type(error).__name__, str(error), flush=True)
        results.append(item)
suffix = "candidate" if "--candidate" in sys.argv else "applied"
(base / f"approval-recovery-{suffix}.json").write_text(json.dumps(results, indent=2) + "\n")
raise SystemExit(0 if all(r["accepted"] for r in results) else 1)
