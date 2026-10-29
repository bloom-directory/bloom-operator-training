"""Find and replay fresh TRAIN corrections under the unchanged deployment contract."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

root = Path('/home/user/code/bloom/worktrees/improve-1029/bloom-grpo-gym/repair-training-regressions')
os.chdir(root)
sys.path.insert(0, str(root / 'trainer'))
from gpu import gpu_lease
from supervisor import GymServer
os.environ.update(GYM_BLOOM_BIN='/data/codex-scratch/grpo1017-release040/bloom-triad/bin/bloom',
                  GYM_TIMEOUT='600', HF_HUB_OFFLINE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
parent = '/home/user/code/bloom/worktrees/codex-effectiveness1017/bloom-grpo-gym/improve-training-effectiveness/runs/effectiveness1017/semantic-context-grpo-bf16'
out = root / 'runs/repair1029/on-policy-varied'
out.mkdir(parents=True, exist_ok=False)
tasks = ['l0.stat_writable', 'l1.balance_no_chain', 'l1.checksum_address', 'l4.polymarket_not_onboarded']
with gpu_lease():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    with GymServer(port=port, workers=1, startup_timeout=180, server_log=out / 'gym.log') as server:
        os.environ['GYM_URL'] = server.url
        command = [sys.executable, '-u', 'trainer/collect.py', 'correct', '--teacher', 'reference',
                   '--adapter', parent, '--model', 'Qwen/Qwen2.5-Coder-3B-Instruct',
                   '--tasks', ','.join(tasks), '--per-family', '8', '--seed-offset', '4300000',
                   '--round', '1', '--max-prefix-turns', '2', '--concurrency', '1',
                   '--out', str(out / 'corpus.jsonl'), '--manifest', str(out / 'collection.json'), '--require-clean']
        (out / 'command.json').write_text(json.dumps(command, indent=2) + '\n')
        subprocess.run(command, check=True)
        subprocess.run([sys.executable, '-u', 'trainer/collect.py', 'verify', '--out', str(out / 'corpus.jsonl'),
                        '--manifest', str(out / 'replay.json')], check=True)
