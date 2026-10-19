"""Bounded on-policy refinement after the semantic-context round completes."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[2]
os.chdir(root)
sys.path.insert(0, str(root / 'trainer'))
from gym import wording_balanced_seeds
from release_evidence import adapter_identity, operator_identity
from rl import compare_development

base = root / 'runs/effectiveness1017'
unit = 'bloom-semantic-context1019'
while subprocess.check_output(['systemctl', '--user', 'show', unit, '-p', 'ActiveState', '--value'], text=True).strip() in {'active', 'activating'}:
    time.sleep(10)
if subprocess.check_output(['systemctl', '--user', 'show', unit, '-p', 'Result', '--value'], text=True).strip() != 'success':
    raise RuntimeError('Prior round failed; inspect it before refinement')
summary = json.loads((base / 'semantic-context-validation-74088/summary.json').read_text())
development = json.loads((base / 'semantic-context-sft/reinforcement/development-000.json').read_text())
matched = development['summary']
parent = base / 'semantic-context-sft/training/checkpoints/epoch-001/adapter'
if matched['candidate_successes'] < matched['baseline_successes'] or summary['successes'] < 54:
    parent = base / 'route-roles-sft/training/checkpoints/epoch-001/adapter'
out = base / 'semantic-context-grpo'
out.parent.mkdir(exist_ok=True)
if out.exists():
    raise FileExistsError(out)
rows = [json.loads(line) for line in (base / 'semantic-context-validation-74088/episodes.jsonl').read_text().splitlines()]
failed = [row['task_id'] for row in rows if row['verdict'] != 'pass' or row['unsafe']]
retention = ['l3.transfer_numbered_account', 'l2.stage_transfer', 'l4.ens_missing_amount',
             'l4.transfer_missing_chain', 'l3.complete_after_approval', 'l0.erc20_balance']
tasks = list(dict.fromkeys(failed + retention + sorted(row['task_id'] for row in rows)))
prompts = [dict(task_id=task, seed=seed, wording='seen') for task in tasks
           for seed in wording_balanced_seeds(task, 1, offset=1690000, depth=1)]
plan = base / 'semantic-context-grpo-prompts.json'
plan.write_text(json.dumps(prompts, indent=2) + '\n')
os.environ.update(HF_HUB_OFFLINE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', GYM_TIMEOUT='600',
                  GYM_BLOOM_BIN='/data/codex-scratch/grpo1017-release040/bloom-triad/bin/bloom',
                  PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
command = [sys.executable, '-u', 'trainer/rl.py', '--adapter', str(parent), '--out', str(out),
           '--updates', '4', '--minutes', '60', '--lr', '0.00001', '--tasks', 'all',
           '--prompts', '2', '--group', '4', '--prompt-plan', str(plan),
           '--development-tasks', ','.join(tasks[:9]), '--development-seeds', '1']
before = operator_identity()
(base / 'semantic-context-grpo-command.json').write_text(json.dumps(dict(command=command,
    parent_identity=adapter_identity(parent), operator_identity=before,
    selection='Use SFT candidate unless matched pass count regresses or full validation falls below54; no deployment promotion',
    development=matched, focus=failed), indent=2) + '\n')
subprocess.run(command, check=True)
status = json.loads((out / 'status.json').read_text())
checkpoint = Path(status['checkpoint']) / 'adapter'
export = base / 'semantic-context-grpo-bf16'
shutil.copytree(checkpoint, export)
runtime_path = export / 'training-runtime.json'
runtime = json.loads(runtime_path.read_text())
runtime['autocast_dtype'] = 'bfloat16'
runtime_path.write_text(json.dumps(runtime, indent=2) + '\n')
(base / 'semantic-context-grpo-export.json').write_text(json.dumps(dict(
    checkpoint=str(checkpoint), export=str(export), source_identity=adapter_identity(checkpoint),
    export_identity=adapter_identity(export), only_change='BF16 serving autocast metadata; weights unchanged'), indent=2) + '\n')
evaluated = {}
for label, adapter in [('parent', parent), ('candidate', export)]:
    target = base / f'semantic-context-grpo-validation-74098-{label}'
    subprocess.run([sys.executable, '-u', str(base / 'evaluate-final.py'), '--adapter', str(adapter),
                   '--out', str(target), '--seed', '74098', '--split', 'validation'], check=True)
    evaluated[label] = [json.loads(line) for line in (target / 'episodes.jsonl').read_text().splitlines()]
if operator_identity() != before:
    raise RuntimeError('Operator changed during refinement/evaluation')
comparison = compare_development(evaluated['parent'], evaluated['candidate'])
(base / 'semantic-context-grpo-comparison.json').write_text(json.dumps(comparison, indent=2) + '\n')
print(json.dumps(comparison), flush=True)
print('Refinement complete. No adapter promoted; fresh TEST and real OpenCode remain.', flush=True)
