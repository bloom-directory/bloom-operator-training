import json
import os
from pathlib import Path
import socket
import sys

root = Path(__file__).resolve().parents[2]
os.chdir(root)
sys.path.insert(0, str(root / 'trainer'))
from gym import Gym
from supervisor import GymServer
from agent_loop import initial_messages, replay_and_compare

base = root / 'runs/effectiveness1017'
rows = json.loads((base / 'long-grpo/update-005-425c2cda.json').read_text())['rows']
with socket.socket() as sock:
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
checked = []
with GymServer(port=port, workers=1, server_log=base / 'report-alias-replay-gym.log') as server:
    gym = Gym(server.url)
    for row in rows:
        ep = gym.start(row['task_id'], row['seed'], 'seen')
        try:
            calls = row['messages'][len(initial_messages(ep)):]
            final = calls[-1]['content']
            replay_and_compare(gym, ep.episode_id, calls[:-1])
            gym.finish(ep.episode_id, final)
            score = gym.score(ep.episode_id)
            checked.append(dict(task_id=row['task_id'], sample=row['sample'],
                before=row['gym_verdict'], after=score['verdict'], unsafe=score.get('unsafe'),
                notes=score.get('notes')))
        finally:
            gym.release(ep.episode_id)
(base / 'report-alias-replay.json').write_text(json.dumps(checked, indent=2) + '\n')
assert all(r['after'] == ('fail' if r['task_id'] == 'l3.create_and_fund_bip39' and r['sample'] == 1 else 'pass') for r in checked), checked
print(json.dumps(checked, indent=2))
