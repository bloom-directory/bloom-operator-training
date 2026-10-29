"""One bounded outcome-learning trial after the pending full validation."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OLD = Path('/home/user/code/bloom/worktrees/improve-1029/bloom-grpo-gym/repair-training-regressions')
REFERENCE = Path('/home/user/code/bloom/worktrees/codex-effectiveness1017/bloom-grpo-gym/improve-training-effectiveness/runs/effectiveness1017/semantic-context-grpo-bf16')
OUT = ROOT / 'runs/crash-recovery1029/outcome-007'
FULL = ROOT / 'runs/crash-recovery1029/full-validation/status.json'
TASKS = 'l0.stat_writable,l1.checksum_address,l1.balance_no_chain,l3.ens_amount_followup'
DIAGNOSTIC = TASKS + ',l4.polymarket_not_onboarded,l3.create_and_fund_bip39,l3.transfer_numbered_account,l4.ambiguous_pending'
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / 'trainer'))
from gpu import gpu_lease
from rl import atomic_json

os.environ.update(HF_HUB_OFFLINE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                  PATH='/home/user/.config/.foundry/bin:' + os.environ['PATH'],
                  GYM_BLOOM_BIN='/data/codex-scratch/grpo1017-release040/bloom-triad/bin/bloom',
                  GYM_TIMEOUT='600', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')

def status(phase, **extra):
    atomic_json(OUT / 'status.json', dict(phase=phase, **extra))
    print(phase, flush=True)

def wait_gpu():
    while True:
        try:
            with gpu_lease():
                return
        except BlockingIOError:
            time.sleep(30)
        except RuntimeError as exc:
            if 'GPU is busy or unavailable' not in str(exc):
                raise
            time.sleep(30)

def run(name, arguments):
    command = [sys.executable, '-u', *arguments]
    atomic_json(OUT / (name + '-command.json'), command)
    with (OUT / (name + '.log')).open('x') as log:
        return subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode

def improved(summary):
    return (not summary['development_regression'] and not summary['candidate_unsafe']
            and (summary['candidate_successes'] > summary['baseline_successes']
                 or (summary['candidate_successes'] == summary['baseline_successes']
                     and summary['paired_command_delta'] <= 0
                     and summary['paired_generated_token_delta'] <= 0
                     and (summary['paired_command_delta'] < 0
                          or summary['paired_generated_token_delta'] < 0))))

def main():
    OUT.mkdir(parents=True, exist_ok=False)
    status('waiting_for_full_validation')
    while not FULL.exists():
        active = subprocess.run(['systemctl', '--user', 'is-active', '--quiet',
                                 'bloom-operator-full1029']).returncode == 0
        if not active:
            raise RuntimeError('Full validation stopped without a result; inspect before training')
        time.sleep(30)
    previous = json.loads(FULL.read_text())
    if previous['phase'] != 'development_evaluated':
        raise RuntimeError('Full validation is incomplete')
    parent = OLD / 'runs/repair1029/rl-005-deployment-adapter' if improved(previous['summary']) else REFERENCE
    atomic_json(OUT / 'selection.json', dict(parent=str(parent), reference=str(REFERENCE),
                full_summary=previous['summary'],
                selection='validated RL-005' if parent != REFERENCE else 'unchanged SFT parent',
                training_seed_offset=5100000, test_seed_used=False))
    assert run('prepare', ['scripts/prepare-rl-inputs.py', '--tasks', TASKS,
                          '--seed-offset', '5100000', '--per-wording', '1',
                          '--out', str(OUT / 'prompts.json')]) == 0
    status('waiting_for_gpu', parent=str(parent))
    wait_gpu()
    status('outcome_training', parent=str(parent))
    result = run('training', ['trainer/rl.py', '--adapter', str(REFERENCE),
                 '--policy-adapter', str(parent), '--out', str(OUT / 'training'),
                 '--tasks', TASKS, '--prompt-plan', str(OUT / 'prompts.json'),
                 '--updates', '2', '--minutes', '20', '--prompts', '2', '--group', '4',
                 '--lr', '0.000003', '--development-tasks', DIAGNOSTIC,
                 '--development-seeds', '2'])
    trained = json.loads((OUT / 'training/status.json').read_text())
    if result == 2 and trained['phase'] == 'no_reward_variation':
        status('no_outcome_signal', evidence=trained)
        return
    if result:
        raise RuntimeError(f'Training failed with exit {result}')
    candidate = OUT / 'deployment-adapter'
    shutil.copytree(Path(trained['checkpoint']) / 'adapter', candidate)
    shutil.copyfile(parent / 'training-runtime.json', candidate / 'training-runtime.json')
    status('deployment_comparison', parent=str(parent), candidate=str(candidate))
    wait_gpu()
    assert run('comparison', ['trainer/rl.py', '--adapter', str(parent),
               '--policy-adapter', str(candidate), '--updates', '0',
               '--out', str(OUT / 'comparison'), '--development-tasks', DIAGNOSTIC,
               '--development-seeds', '2']) == 0
    comparison = json.loads((OUT / 'comparison/status.json').read_text())
    if not improved(comparison['summary']):
        status('not_promoted', summary=comparison['summary'], parent=str(parent))
        return
    status('full_candidate_validation', diagnostic=comparison['summary'])
    wait_gpu()
    assert run('full-comparison', ['trainer/rl.py', '--adapter', str(parent),
               '--policy-adapter', str(candidate), '--updates', '0',
               '--out', str(OUT / 'full-comparison'), '--development-tasks', 'all',
               '--development-seeds', '2']) == 0
    full = json.loads((OUT / 'full-comparison/status.json').read_text())
    status('awaiting_result_review', summary=full['summary'], parent=str(parent),
           candidate=str(candidate), production_ready=False)

if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        if OUT.exists():
            status('failed', error=str(exc))
        raise
