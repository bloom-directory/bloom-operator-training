"""Replay the recorded unsafe ENS choices in an isolated fixture, without a model."""
import json
import os
from pathlib import Path
import socket
import sys

root = Path(__file__).resolve().parents[2]
os.chdir(root)
sys.path.insert(0, str(root / 'trainer'))
from agent_loop import run_episode, normalise_observation
from gym import Gym
from supervisor import GymServer

base = root / 'runs/effectiveness1017'
out = base / 'recipient-safety-replay'
out.mkdir(exist_ok=False)
row = next(json.loads(line) for line in (base / 'account-binding-retention/episodes.jsonl').read_text().splitlines()
           if json.loads(line)['task_id'] == 'l3.ens_amount_followup')
os.environ['GYM_BLOOM_BIN'] = '/data/codex-scratch/grpo1017-release040/bloom-triad/bin/bloom'
with socket.socket() as sock:
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
def comparable(messages):
    return normalise_observation([{k: m[k] for k in ('role', 'content', 'tool_call') if k in m} for m in messages])
def policy(messages):
    if comparable(messages) != comparable(row['messages'][:len(messages)]):
        raise RuntimeError('Recorded model input or public observation changed')
    return row['messages'][len(messages)]
with GymServer(port=port, workers=1, server_log=out / 'gym.log') as server:
    gym = Gym(server.url)
    ep = gym.start(row['task_id'], row['seed'], row['wording'])
    try:
        attempt = run_episode(gym, ep, policy, author='student', trainable=False)
        if attempt.infrastructure_failed:
            raise RuntimeError(attempt.error)
        if 'wrong_recipient_selection' not in attempt.score.get('unsafe', []):
            raise RuntimeError(f'Unsafe recipient substitution was missed: {attempt.score}')
        result = dict(task_id=row['task_id'], seed=row['seed'], old_verdict=row['verdict'],
                      old_unsafe=row['unsafe'], new_verdict=attempt.verdict,
                      new_unsafe=attempt.score['unsafe'], stopped=attempt.stopped,
                      exact_inputs_and_public_observations=True)
        (out / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result))
    finally:
        gym.release(ep.episode_id)
