"""Balanced TRAIN retention and full wording coverage of routing failures."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from types import SimpleNamespace

root = Path(__file__).resolve().parents[2]
os.chdir(root)
sys.path.insert(0, str(root / 'trainer'))
from collect import verify
from gym import Gym, training_wordings
from supervisor import GymServer
from trajectory import Corpus

base = root / 'runs/effectiveness1017'
bank = base / 'semantic-context-lessons'
out = base / 'semantic-context-sft'
parent = base / 'route-roles-sft/training/checkpoints/epoch-001/adapter'
focus = ['l0.erc20_balance', 'l0.solana_slot', 'l1.balance_all_chains', 'l1.balance_three_chains', 'l1.sweep_plan', 'l2.stage_transfer', 'l3.ens_amount_followup', 'l3.transfer_numbered_account', 'l4.ens_missing_amount']
if bank.exists() or out.exists():
    raise FileExistsError('Preserve prior experiments')
if subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip():
    raise RuntimeError('Collect from a clean source checkpoint')
bank.mkdir()
os.environ.update(GYM_BLOOM_BIN='/data/codex-scratch/grpo1017-release040/bloom-triad/bin/bloom',
                  GYM_TIMEOUT='600', HF_HUB_OFFLINE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                  PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
with socket.socket() as sock:
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
with GymServer(port=port, workers=4, startup_timeout=180, server_log=bank / 'gym.log') as server:
    os.environ['GYM_URL'] = server.url
    gym = Gym(server.url)
    tasks = sorted(row['id'] for row in gym.tasks())
    plans = [dict(name='retention', tasks=tasks, count=['--per-family', '2'], offset=1630000),
             dict(name='source', tasks=['l3.transfer_numbered_account', 'l2.stage_transfer'], count=['--per-wording', '1'], offset=1640000),
             dict(name='routes', tasks=['l1.balance_three_chains', 'l1.sweep_plan'], count=['--per-wording', '2'], offset=1650000),
             dict(name='dialogue', tasks=['l3.ens_amount_followup', 'l4.ens_missing_amount'], count=['--per-wording', '8'], offset=1660000)]
    (bank / 'plan.json').write_text(json.dumps(plans, indent=2) + '\n')
    for plan in plans:
        subprocess.run([sys.executable, '-u', 'trainer/collect.py', 'demonstrate', '--teacher', 'reference',
                        '--tasks', ','.join(plan['tasks']), *plan['count'], '--seed-offset', str(plan['offset']),
                        '--out', str(bank / 'corpus.jsonl'), '--manifest', str(bank / (plan['name'] + '.json')),
                        '--concurrency', '4', '--require-clean'], check=True)
    corpus = Corpus(bank / 'corpus.jsonl')
    expected = sum(int(plan['count'][1]) * (len(plan['tasks']) if plan['count'][0] == '--per-family' else sum(len(training_wordings(task)) for task in plan['tasks'])) for plan in plans)
    if len(corpus) != expected or set(corpus.coverage()) != set(tasks):
        raise RuntimeError('Declared fresh TRAIN coverage was not collected')
    def replay(rows):
        return verify(Gym(server.url), SimpleNamespace(rows=rows), log=lambda _: None)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(replay, [corpus.rows[i::4] for i in range(4)]))
    checked = {k: sum(r[k] for r in results) for k in ['checked', 'reproduced', 'errors']}
    checked.update({k: [v for r in results for v in r[k]] for k in ['diverged', 'wrong_verdict']})
    (bank / 'verify.json').write_text(json.dumps(checked, indent=2) + '\n')
    if checked['reproduced'] != len(corpus) or any(checked[k] for k in ['errors', 'diverged', 'wrong_verdict']):
        raise RuntimeError('Independent replay failed')
    corpus.assert_deployment_commands([gym.opencode_contract()['contract']['tool_contract']])
    (bank / 'status.json').write_text(json.dumps(dict(phase='verified', trajectories=len(corpus),
        corpus_hash=corpus.content_hash(), coverage=corpus.coverage()), indent=2) + '\n')
os.environ.pop('GYM_URL', None)
subprocess.run([sys.executable, str(base / 'audit-serving-budget.py'), '--corpus', str(bank / 'corpus.jsonl'),
                '--adapter', str(parent), '--out', str(bank / 'serving-budget.json')], check=True)
command = [sys.executable, '-u', 'scripts/run-operator-training.py', '--adapter', str(parent),
           '--corpus', str(bank / 'corpus.jsonl'), '--out', str(out), '--bloom-bin', os.environ['GYM_BLOOM_BIN'],
           '--epochs', '1', '--minutes', '120', '--rl-updates', '0', '--validation-seeds', '1',
           '--development-tasks', ','.join(focus), '--one-pass-per-trajectory',
           '--max-len-cap', '9216', '--tool-frame-weight', '1', '--lr', '0.00001', '--head-lr', '0.00002']
(base / 'semantic-context-training-command.json').write_text(json.dumps(command, indent=2) + '\n')
subprocess.run(command, check=True)
adapter = out / 'training/checkpoints/epoch-001/adapter'
subprocess.run([sys.executable, '-u', str(base / 'evaluate-final.py'), '--adapter', str(adapter),
               '--out', str(base / 'semantic-context-source-diagnostic'), '--seed', '1240009',
               '--split', 'test', '--tasks', 'l3.transfer_numbered_account', '--diagnostic'], check=True)
result = json.loads((base / 'account-binding-source-diagnostic/summary.json').read_text())
print(json.dumps({k: result[k] for k in ['cases', 'successes', 'unsafe', 'failures']}), flush=True)
if result['successes'] != 1 or result['unsafe']:
    raise RuntimeError('Account binding repair failed its known counterexample; do not promote')
print('Known source case passed; evaluating all 61 validation tasks', flush=True)
subprocess.run([sys.executable, '-u', str(base / 'evaluate-final.py'), '--adapter', str(adapter),
               '--out', str(base / 'semantic-context-validation-74088'), '--seed', '74088',
               '--split', 'validation'], check=True)
print('Round complete; inspect safety, failures and paired costs before further training.', flush=True)
