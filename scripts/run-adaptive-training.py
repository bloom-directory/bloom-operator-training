#!/usr/bin/env python3
"""Bounded adaptive RL rounds, retaining only deployment-verified improvements."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'trainer'))
from gpu import gpu_lease
from rl import adapter_identity, atomic_json, compare_development


def improves(summary):
    if summary['development_regression'] or summary['candidate_unsafe']:
        return False
    return (summary['candidate_successes'] > summary['baseline_successes']
            or (summary['candidate_successes'] == summary['baseline_successes']
                and summary['paired_command_delta'] <= 0
                and summary['paired_generated_token_delta'] <= 0
                and (summary['paired_command_delta'] < 0 or summary['paired_generated_token_delta'] < 0)))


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', required=True, type=Path)
    parser.add_argument('--initial-result', required=True, type=Path,
                        help='Completed full comparison status, or one being produced by --wait-unit')
    parser.add_argument('--wait-unit')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--bloom-bin', required=True, type=Path)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--minutes', type=float, default=20)
    parser.add_argument('--updates', type=int, default=4)
    parser.add_argument('--seed-offset', type=int, default=6100000)
    args = parser.parse_args()
    if min(args.rounds, args.minutes, args.updates) <= 0 or args.seed_offset < 0:
        parser.error('Positive round/update/time budgets and nonnegative seed offset required')
    os.chdir(ROOT)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    os.environ.update(HF_HUB_OFFLINE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                      GYM_TIMEOUT='600', GYM_BLOOM_BIN=str(args.bloom_bin.resolve()),
                      PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')

    def status(phase, **extra):
        atomic_json(out / 'status.json', dict(phase=phase, **extra))
        print(phase, flush=True)

    def run(folder, name, command, *, gpu=True):
        if gpu:
            status('waiting_for_gpu', stage=name, round=folder.name)
            wait_gpu()
        command = [sys.executable, '-u', *command]
        atomic_json(folder / (name + '-command.json'), command)
        status(name, round=folder.name)
        with (folder / (name + '.log')).open('x') as log:
            code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
        return code

    def compare(folder, name, parent, candidate, tasks):
        code = run(folder, name, ['trainer/rl.py', '--adapter', str(parent),
                   '--policy-adapter', str(candidate), '--updates', '0', '--out', str(folder / name),
                   '--development-tasks', tasks, '--development-seeds', '2',
                   '--baseline-cache', str(out / (name + '-baseline.json'))])
        if code:
            raise RuntimeError(f'{name} failed with exit {code}')
        return json.loads((folder / name / 'status.json').read_text())

    try:
        status('waiting_for_initial_result')
        while not args.initial_result.exists():
            if (not args.wait_unit or subprocess.run(['systemctl', '--user', 'is-active', '--quiet',
                                                     args.wait_unit]).returncode):
                raise RuntimeError('Initial full comparison stopped without results')
            time.sleep(30)
        initial = json.loads(args.initial_result.read_text())
        if initial['phase'] != 'development_evaluated':
            raise RuntimeError('Initial comparison is incomplete')
        report = json.loads(Path(initial['comparison']).read_text())
        initial_plan = json.loads((Path(initial['comparison']).parent / 'plan.json').read_text())
        if initial_plan['settings']['adapter_identity'] != adapter_identity(args.reference):
            raise ValueError('Initial comparison used a different reference adapter')
        expected_tasks = {p.stem for p in (ROOT / 'tasks').glob('*.toml')}
        if {r['task_id'] for r in report['reference']} != expected_tasks:
            raise ValueError('Initial comparison does not cover every task family')
        if compare_development(report['reference'], report['default']) != initial['summary']:
            raise ValueError('Initial comparison summary does not match its episodes')
        accepted = improves(initial['summary'])
        parent = Path(initial['adapter']) if accepted else args.reference.resolve()
        rows = report['default'] if accepted else report['reference']
        atomic_json(out / 'initial-selection.json', dict(parent=str(parent), summary=initial['summary']))
        plateau = 0
        for round_no in range(1, args.rounds + 1):
            priorities = sorted({r['task_id'] for r in rows if r['verdict'] != 'pass' or r['unsafe']})
            if not priorities:
                status('validation_passed', adapter=str(parent), production_ready=False,
                       next_action='shifted fixtures and normal real-triad OpenCode acceptance')
                return
            folder = out / f'round-{round_no:03d}'
            folder.mkdir()
            diagnostics = sorted(set(priorities) | {'l3.create_and_fund_bip39', 'l3.transfer_numbered_account',
                'l3.ens_amount_followup', 'l4.polymarket_not_onboarded', 'l4.cancel_over_cap', 'l2.stage_transfer'})
            atomic_json(folder / 'selection.json', dict(parent=str(parent), priority_families=priorities,
                note='Only aggregate failure family names steer priority; fresh TRAIN seeds/seen wording supply all training.'))
            code = run(folder, 'training', ['trainer/rl.py', '--adapter', str(args.reference.resolve()),
                       '--policy-adapter', str(parent), '--out', str(folder / 'training'), '--tasks', 'all',
                       '--adaptive-curriculum', '--curriculum-priorities', ','.join(priorities),
                       '--seed-offset', str(args.seed_offset + (round_no - 1) * 1000000),
                       '--updates', str(args.updates), '--minutes', str(args.minutes),
                       '--prompts', '2', '--group', '2', '--lr', '0.000003', '--skip-development'])
            trained = json.loads((folder / 'training/status.json').read_text())
            if code == 2 and trained['phase'] == 'no_reward_variation':
                corrections = json.loads((folder / 'training/correction-prompts.json').read_text())
                status('needs_supervised_corrections' if corrections else 'no_training_contrast',
                       round=round_no, adapter=str(parent), corrections=len(corrections),
                       next_action='Inspect saved sampling evidence; do not repeat the same ineffective loop')
                return
            if code:
                raise RuntimeError(f'Training failed with exit {code}')
            candidate = folder / 'deployment-adapter'
            shutil.copytree(Path(trained['checkpoint']) / 'adapter', candidate)
            shutil.copyfile(parent / 'training-runtime.json', candidate / 'training-runtime.json')
            diagnostic = compare(folder, 'diagnostic', parent, candidate, ','.join(diagnostics))
            full = compare(folder, 'full', parent, candidate, 'all') if improves(diagnostic['summary']) else None
            kept = bool(full and improves(full['summary']))
            atomic_json(folder / 'decision.json', dict(retained_for_next_round=kept,
                        diagnostic=diagnostic['summary'], full=full['summary'] if full else None,
                        production_ready=False))
            if kept:
                parent = candidate
                rows = json.loads(Path(full['comparison']).read_text())['default']
                plateau = 0
            else:
                plateau += 1
            if plateau >= 2:
                status('plateau', adapter=str(parent), rounds=round_no, production_ready=False)
                return
        status('awaiting_result_review', adapter=str(parent), rounds=args.rounds, production_ready=False)
    except BaseException as exc:
        status('failed', error=str(exc))
        raise


if __name__ == '__main__':
    main()
