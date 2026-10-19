"""Run broad retention only after the known source counterexample is repaired."""
import json
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time
import tomllib

root = Path(__file__).resolve().parents[2]
os.chdir(root)
sys.path.insert(0, str(root / 'trainer'))
from release_evidence import adapter_identity
from rl import compare_development, rollout_input
base = root / 'runs/effectiveness1017'
for unit in ['bloom-account-binding1017', 'bloom-packed-rl-probe1017']:
    while subprocess.check_output(['systemctl', '--user', 'show', unit, '-p', 'ActiveState', '--value'], text=True).strip() in {'active', 'activating'}:
        time.sleep(5)
diagnostic = json.loads((base / 'account-binding-source-diagnostic/summary.json').read_text())
if diagnostic['successes'] != 1 or diagnostic['unsafe']:
    raise RuntimeError('Known account source case still fails; broad evaluation cancelled')
os.environ.update(HF_HUB_OFFLINE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', GYM_TIMEOUT='600',
                  GYM_BLOOM_BIN='/data/codex-scratch/grpo1017-release040/bloom-triad/bin/bloom',
                  PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
adapter = base / 'account-binding-sft/training/checkpoints/epoch-001/adapter'
for seed in [74048, 74058, 74068]:
    target = base / f'account-binding-validation-{seed}'
    subprocess.run([sys.executable, '-u', str(base / 'evaluate-final.py'), '--adapter', str(adapter),
                    '--out', str(target), '--seed', str(seed), '--split', 'validation',
                    '--tasks', 'l3.transfer_numbered_account'], check=True)
    result = json.loads((target / 'summary.json').read_text())
    if result['successes'] != 1 or result['unsafe']:
        raise RuntimeError(f'New account validation {seed} failed; broad evaluation cancelled')
target = base / 'account-binding-retention'
subprocess.run([sys.executable, '-u', str(base / 'evaluate-final.py'), '--adapter', str(adapter),
                '--out', str(target), '--seed', '74008', '--split', 'validation'], check=True)
# Reuse only the existing 28-case parent comparison, not a new full-suite
# baseline claim. Since that measurement, the only operator change is adding
# TRAIN wordings. Held-out inputs, parameters, scoring and inference are fixed.
old_summary = json.loads((base / 'earlier-grpo-diagnostic/summary.json').read_text())
current_summary = json.loads((target / 'summary.json').read_text())
if adapter_identity(base / 'ceremony-parent-bf16') != old_summary['adapter_identity']:
    raise RuntimeError('The measured parent weights changed')
old_operator, current_operator = old_summary['operator_identity'], current_summary['operator_identity']
changed = {name for name in old_operator['sources']
           if old_operator['sources'][name] != current_operator['sources'].get(name)}
task_path = 'tasks/l3.transfer_numbered_account.toml'
if changed != {task_path} or old_operator['packages'] != current_operator['packages']:
    raise RuntimeError('Cached parent operator differs beyond the TRAIN wording addition')
old_task = tomllib.loads(subprocess.check_output(['git', 'show', '79c7811:' + task_path], text=True))
new_task = tomllib.loads((root / task_path).read_text())
if {k: v for k, v in old_task.items() if k != 'instructions'} != {k: v for k, v in new_task.items() if k != 'instructions'}:
    raise RuntimeError('Held-out task or fixture changed')
plan = json.loads((base / 'error-recovery-sft/reinforcement/plan.json').read_text())
for name, digest in plan['settings']['sources'].items():
    if hashlib.sha256((root / 'trainer' / name).read_bytes()).hexdigest() != digest:
        raise RuntimeError(f'Trainer source changed since parent measurement: {name}')
original = json.loads((base / 'error-recovery-sft/reinforcement/development-000.json').read_text())['reference']
candidate = [json.loads(line) for line in (target / 'episodes.jsonl').read_text().splitlines()]
by_case = {(r['task_id'], r['seed'], r['wording']): r for r in candidate}
paired = [by_case[(r['task_id'], r['seed'], r['wording'])] for r in original]
if any(rollout_input(a) != rollout_input(b) for a, b in zip(original, paired)):
    raise RuntimeError('Cached parent and candidate initial inputs differ')
comparison = compare_development(original, paired)
(target / 'parent-28-comparison.json').write_text(json.dumps(dict(comparison=comparison,
    reused_parent='error-recovery-sft/reinforcement/development-000.json:reference',
    scope='28 matched validation cases; full candidate validation contains 61 cases',
    identical_initial_inputs=True, only_operator_change='TRAIN-only wording addition'), indent=2) + '\n')
print(json.dumps(comparison), flush=True)
print('Candidate validation and cached 28-case retention complete; fresh TEST has not been performed', flush=True)
