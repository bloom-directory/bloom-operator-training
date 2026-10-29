"""One RL update, then compare the saved weights in the deployment runtime."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

root = Path('/home/user/code/bloom/worktrees/improve-1029/bloom-grpo-gym/repair-training-regressions')
os.chdir(root)
os.environ['PATH'] = '/home/user/.config/.foundry/bin:' + os.environ.get('PATH', '')
sys.path.insert(0, str(root / 'trainer'))
os.environ.update(HF_HUB_OFFLINE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                  GYM_TIMEOUT='600', GYM_BLOOM_BIN='/data/codex-scratch/grpo1017-release040/bloom-triad/bin/bloom',
                  PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
from gpu import gpu_lease
from gym import wording_balanced_seeds, wording_index, training_wordings

out = root / 'runs/repair1029/rl-004'
out.mkdir(exist_ok=False)

def status(phase, **data):
    value = dict(phase=phase, **data)
    (out / 'status.json').write_text(json.dumps(value, indent=2) + '\n')
    print(json.dumps(value), flush=True)

def run(name, args):
    command = [sys.executable, '-u', 'trainer/rl.py', *args]
    (out / (name + '-command.json')).write_text(json.dumps(command, indent=2) + '\n')
    with (out / (name + '.log')).open('x') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)

try:
    status('waiting_for_sft_comparison')
    while subprocess.check_output(['systemctl', '--user', 'show', 'bloom-operator-repair1029', '-p', 'ActiveState', '--value'], text=True).strip() in {'active', 'activating'}:
        time.sleep(30)
    previous = json.loads((root / 'runs/repair1029/round-002/sft/status.json').read_text())
    summary = previous.get('summary')
    if summary is None:
        raise RuntimeError('Previous comparison did not finish; inspect it before RL')
    parent = Path('/home/user/code/bloom/worktrees/codex-effectiveness1017/bloom-grpo-gym/improve-training-effectiveness/runs/effectiveness1017/semantic-context-grpo-bf16')
    if (not summary['development_regression'] and not summary['candidate_unsafe']
            and (summary['candidate_successes'] > summary['baseline_successes']
                 or (summary['paired_command_delta'] < 0 and summary['candidate_successes'] == summary['baseline_successes']))):
        parent = Path(previous['adapter'])
    tasks = ['l0.stat_writable', 'l1.checksum_address', 'l1.balance_no_chain', 'l4.polymarket_not_onboarded']
    # Existing TRAIN wordings; no held-out text or evaluation fixtures.
    indices = [[8, 10], [6, 12], [11, 36], [4, 7]]
    prompts = []
    for index in range(2):
        for task, selected in zip(tasks, indices):
            count = len(training_wordings(task))
            seed = next(s for s in wording_balanced_seeds(task, 1, offset=4400000)
                        if wording_index(task, s, count) == selected[index])
            prompts.append(dict(task_id=task, seed=seed, wording='seen'))
    plan = out / 'prompts.json'
    subprocess.run([sys.executable, 'scripts/prepare-rl-inputs.py', '--tasks', ','.join(tasks),
                    '--seed-offset', '4500000', '--per-wording', '3', '--out', str(plan)], check=True)
    diagnostic = tasks
    common = ['--adapter', str(parent), '--tasks', ','.join(tasks), '--development-tasks', ','.join(diagnostic), '--development-seeds', '2']
    status('waiting_for_gpu', parent=str(parent), previous_summary=summary)
    while True:
        try:
            with gpu_lease():
                pass
            break
        except (BlockingIOError, RuntimeError):
            time.sleep(30)
    status('one_rl_update', parent=str(parent), previous_summary=summary)
    run('training', [*common, '--out', str(out / 'training'), '--updates', '1', '--minutes', '5',
                    '--policy-adapter', str(root / 'runs/repair1029/rl-003/deployment-adapter'),
                    '--prompts', '2', '--group', '4', '--prompt-plan', str(plan), '--lr', '0.000003'])
    trained = json.loads((out / 'training/status.json').read_text())
    # RL uses FP32 scoring. Evaluate an explicit BF16-serving copy against the
    # actual parent, so a precision change cannot masquerade as learning.
    saved = Path(trained['checkpoint']) / 'adapter'
    candidate = out / 'deployment-adapter'
    shutil.copytree(saved, candidate)
    shutil.copyfile(parent / 'training-runtime.json', candidate / 'training-runtime.json')
    status('deployment_comparison', parent=str(parent), candidate=str(candidate))
    run('comparison', [*common, '--out', str(out / 'comparison'), '--updates', '0',
                       '--policy-adapter', str(candidate), '--baseline-cache', str(out.parent / 'rl-focused-baseline.json')])
    comparison = json.loads((out / 'comparison/status.json').read_text())
    status('awaiting_result_review', parent=str(parent), candidate=str(candidate), summary=comparison['summary'])
except BaseException as exc:
    status('failed', error=str(exc))
    raise
