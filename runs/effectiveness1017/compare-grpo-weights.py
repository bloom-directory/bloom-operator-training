"""Measure the GRPO weight change separately using the matched cached reference."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[2]
os.chdir(root)
sys.path.insert(0, str(root / 'trainer'))
base = root / 'runs/effectiveness1017'
sft = base / 'ceremony-sft'
out = base / 'grpo-weight-comparison-bf16'
if out.exists():
    raise FileExistsError(out)
while True:
    state = json.loads((sft / 'status.json').read_text()) if (sft / 'status.json').exists() else {}
    active = subprocess.check_output(['systemctl', '--user', 'show', 'bloom-ceremony-train1017',
                                     '-p', 'ActiveState', '--value'], text=True).strip()
    if active not in {'active', 'activating'}:
        if state.get('phase') != 'sft_evaluated':
            raise RuntimeError('SFT ended without its complete comparison')
        break
    time.sleep(5)
os.environ.update(HF_HUB_OFFLINE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
    PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', GYM_TIMEOUT='600',
    GYM_BLOOM_BIN='/data/codex-scratch/grpo1017-release040/bloom-triad/bin/bloom')
command = [sys.executable, '-u', 'trainer/rl.py',
    '--adapter', str(base / 'ceremony-parent-bf16'),
    '--policy-adapter', str(base / 'aligned-sft/training/checkpoints/epoch-001/adapter'),
    '--out', str(out), '--updates', '0', '--minutes', '1', '--tasks', 'all',
    '--prompts', '2', '--group', '4', '--max-turns', '48',
    '--development-tasks', 'all', '--development-seeds', '1',
    '--baseline-cache', str(sft / 'baseline.json')]
(base / 'grpo-weight-comparison-command.json').write_text(json.dumps(command, indent=2) + '\n')
subprocess.run(command, check=True)
from rl import compare_development
comparison = json.loads((out / 'development-000.json').read_text())
repair = json.loads(Path(state['comparison']).read_text())
assert comparison['reference'] == repair['reference'], 'Reference changed between comparisons'
result = dict(runtime='BF16 autocast, identical NF4 base; GRPO weights explicitly converted for this comparison',
    baseline_reused=comparison['baseline_reused'],
    grpo=compare_development(comparison['default'], comparison['reference']),
    sft_repair=repair['summary'],
    combined=compare_development(comparison['default'], repair['default']),
    original_comparison=str(out / 'development-000.json'), repair_comparison=state['comparison'],
    production_ready=False)
(base / 'three-way-development.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result), flush=True)
