"""Exercise wallet registration and funding recovery using actual gym observations."""
import json
import socket
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "trainer"))
if "--candidate" in sys.argv:
    sys.path.insert(0, str(Path(__file__).parent / "recovery-fix"))
from supervisor import GymServer
from gym import Gym, wording_balanced_seeds
import trajectory
from collect import collect, ReferencePolicy, acceptable_recovery
from agent_loop import APPROVAL_GRANTED_TURN

task = "l3.create_and_fund_bip39"
seed = wording_balanced_seeds(task, 1, offset=1370000, depth=1)[0]
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
results = []
with GymServer(port=port, workers=1, startup_timeout=180) as server:
    gym = Gym(server.url)
    factory = lambda g, e: ReferencePolicy(g, e, f"/wallets/{e.wallet}/0/chains/{e.chain}/outbox")
    baseline, _ = collect(gym, task, seed, [], factory)
    results.append(dict(name="full_demonstration", accepted=baseline.accepted,
                        verdict=baseline.verdict, score=baseline.score, messages=baseline.messages))
    messages = baseline.messages
    approvals = [i for i, m in enumerate(messages) if m.get("content") == APPROVAL_GRANTED_TURN]
    if len(approvals) != 2:
        raise RuntimeError(f"Expected registration and funding approvals, got {len(approvals)}")
    for name, end in [("registration_before_boundary", approvals[0] - 1),
                      ("registration_after_approval", approvals[0] + 1),
                      ("funding_before_boundary", approvals[1] - 1),
                      ("funding_after_approval", approvals[1] + 1)]:
        try:
            attempt, _ = collect(gym, task, seed, messages[2:end], factory)
            item = dict(name=name, accepted=acceptable_recovery(attempt, task),
                        verdict=attempt.verdict, score=attempt.score, messages=attempt.messages)
        except Exception as error:
            item = dict(name=name, accepted=False, error=str(error))
        results.append(item)
        print(name, item["accepted"], item.get("verdict"), item.get("error"), flush=True)
suffix = "candidate" if "--candidate" in sys.argv else "applied"
Path(__file__).with_name(f"funding-recovery-{suffix}.json").write_text(json.dumps(results, indent=2) + "\n")
raise SystemExit(0 if all(row["accepted"] for row in results) else 1)
