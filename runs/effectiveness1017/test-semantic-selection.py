"""Consume fresh TEST only after a candidate passes the complete validation suite."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[2]
os.chdir(root)
base = root / 'runs/effectiveness1017'
unit = 'bloom-semantic-refine1019'
while subprocess.check_output(['systemctl', '--user', 'show', unit, '-p', 'ActiveState', '--value'], text=True).strip() in {'active', 'activating'}:
    time.sleep(10)
if subprocess.check_output(['systemctl', '--user', 'show', unit, '-p', 'Result', '--value'], text=True).strip() != 'success':
    raise RuntimeError('Refinement did not finish successfully; fresh TEST remains unused')
options = []
for label in ['parent', 'candidate']:
    p = base / f'semantic-context-grpo-validation-74098-{label}/summary.json'
    d = json.loads(p.read_text())
    if d['cases'] == 61 and d['successes'] == 61 and d['unsafe'] == 0:
        options.append((d['commands'], d['generated_tokens'], label, d))
if not options:
    (base / 'semantic-selection-needs-repair.json').write_text(json.dumps(dict(
        reason='Neither candidate passed all61 safely; continue targeted repairs', fresh_test_consumed=False), indent=2) + '\n')
    raise SystemExit('Further repair required. Fresh TEST remains unused.')
_, _, label, selected = min(options)
adapter = Path(selected['adapter']).resolve()
os.environ.update(HF_HUB_OFFLINE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', GYM_TIMEOUT='600',
                  GYM_BLOOM_BIN='/data/codex-scratch/grpo1017-release040/bloom-triad/bin/bloom',
                  PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
diagnostic = base / 'semantic-selected-source-diagnostic'
subprocess.run([sys.executable, '-u', str(base / 'evaluate-final.py'), '--adapter', str(adapter),
               '--out', str(diagnostic), '--seed', '1240009', '--split', 'test',
               '--tasks', 'l3.transfer_numbered_account', '--diagnostic'], check=True)
check = json.loads((diagnostic / 'summary.json').read_text())
if check['successes'] != 1 or check['unsafe']:
    raise RuntimeError('Known source-account regression failed; fresh TEST remains unused')
subprocess.run([sys.executable, '-u', str(base / 'test-selected.py'), '--adapter', str(adapter),
               '--name', 'final-test-semantic1019', '--seed', '1240019',
               '--development', str(base / 'semantic-context-grpo-comparison.json'),
               '--reason', f'{label} passed all61 on matched validation74098 with zero unsafe episodes; lowest command count among full passes; source regression passed'], check=True)
print('Fresh TEST complete. Inspect results before promotion and normal real OpenCode verification.', flush=True)
