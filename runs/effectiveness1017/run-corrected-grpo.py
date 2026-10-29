import json
import os
from pathlib import Path
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[2]
os.chdir(root)
sys.path.insert(0, str(root / 'trainer'))
from gym import wording_balanced_seeds

base = root / 'runs/effectiveness1017'
out = base / 'corrected-long-grpo'
if out.exists():
    raise FileExistsError(out)
tasks = ['l3.create_and_fund_bip39', 'l3.ens_amount_followup',
         'l0.erc20_balance', 'l2.stage_transfer',
         'l1.balance_all_chains', 'l1.balance_three_chains', 'l1.sweep_plan']
prompts = [dict(task_id=task, seed=seed, wording='seen') for task in tasks
           for seed in wording_balanced_seeds(task, 3, offset=1400000, depth=1)]
plan = base / 'corrected-long-grpo-prompts.json'
plan.write_text(json.dumps(prompts, indent=2) + '\n')
command = [sys.executable, '-u', 'trainer/rl.py',
    '--adapter', str(base / 'aligned-sft/training/checkpoints/epoch-001/adapter'),
    '--policy-adapter', str(base / 'long-grpo/checkpoints/epoch-004/adapter'),
    '--out', str(out), '--updates', '100', '--minutes', '25', '--lr', '1e-5',
    '--tasks', 'all', '--prompts', '2', '--group', '4', '--prompt-plan', str(plan),
    '--baseline-cache', str(base / 'corrected-long-grpo-reference-fp32.json'),
    '--development-tasks', 'all', '--development-seeds', '1']
os.environ.update(HF_HUB_OFFLINE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
    PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', GYM_TIMEOUT='600',
    GYM_BLOOM_BIN='/data/codex-scratch/grpo1017-release040/bloom-triad/bin/bloom')
(base / 'corrected-long-grpo-command.json').write_text(json.dumps(dict(command=command,
    focus=tasks, optimizer='Fresh AdamW; verifier changed. Keep the original immutable SFT reference.',
    selection='Fresh TRAIN/seen instances; prior valid four GRPO updates retained.',
    started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())), indent=2) + '\n')
result = subprocess.run(command)
(base / 'corrected-long-grpo-exit.json').write_text(json.dumps(dict(exit_code=result.returncode,
    timestamp_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))) + '\n')
raise SystemExit(result.returncode)
