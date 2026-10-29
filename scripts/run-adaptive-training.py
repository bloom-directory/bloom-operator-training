#!/usr/bin/env python3
"""Bounded adaptive RL rounds, retaining only deployment-verified improvements."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import shutil
import socket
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


def diagnostic_families(priorities, requests):
    failed = {r['task_id'] for r in requests if r.get('observed') and r['passed'] < r['samples']}
    return sorted(set(priorities) | failed | {'l3.create_and_fund_bip39', 'l3.transfer_numbered_account',
        'l3.ens_amount_followup', 'l4.polymarket_not_onboarded', 'l4.cancel_over_cap', 'l2.stage_transfer'})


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
    parser.add_argument('--fixture-candidates', type=int, default=8)
    parser.add_argument('--rehearsal-corpus', type=Path,
                        help='Verified broad corpus; two examples per family accompany targeted corrections')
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

    def run(folder, name, command, *, gpu=True, lease=False):
        if gpu:
            status('waiting_for_gpu', stage=name, round=folder.name)
            wait_gpu()
        command = [sys.executable, '-u', *command]
        atomic_json(folder / (name + '-command.json'), command)
        status(name, round=folder.name)
        with (gpu_lease() if lease else nullcontext()), (folder / (name + '.log')).open('x') as log:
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

    def supervised(folder, parent, corrections, diagnostics):
        from trajectory import Corpus
        from quantization import inference_base
        def port():
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', 0))
                return str(sock.getsockname()[1])
        plan = folder / 'correction-requests.json'
        atomic_json(plan, corrections[:16])
        corpus = folder / 'corrections.jsonl'
        code = run(folder, 'correct', ['trainer/collect.py', 'correct', '--teacher', 'reference',
                   '--adapter', str(parent), '--model', inference_base(None, parent),
                   '--prompt-plan', str(plan), '--out', str(corpus),
                   '--max-prefix-turns', '2', '--concurrency', '1', '--server-port', port(),
                   '--manifest', str(folder / 'correction-report.json')], lease=True)
        if code:
            raise RuntimeError(f'Correction collection failed with exit {code}')
        report = json.loads((folder / 'correction-report.json').read_text())
        if report.get('errors') or report.get('unreplayable'):
            raise RuntimeError('Correction collection contains infrastructure/replay failures')
        if not report['accepted']:
            return None
        combined = Corpus(folder / 'combined.jsonl')
        for row in Corpus(corpus).load():
            combined.add(row)
        counts = {}
        for row in sorted(Corpus(args.rehearsal_corpus).load(), key=lambda r: r.trajectory_id):
            if counts.get(row.task_id, 0) < 2:
                combined.add(row)
                counts[row.task_id] = counts.get(row.task_id, 0) + 1
        if set(counts) != expected_tasks:
            raise ValueError('Rehearsal corpus must cover every task family')
        atomic_json(folder / 'rehearsal.json', dict(coverage=counts, correction_count=report['accepted'],
                    corpus_hash=combined.content_hash()))
        code = run(folder, 'replay', ['trainer/collect.py', 'verify', '--out', str(combined.path),
                   '--server-port', port(), '--manifest', str(folder / 'replay-report.json')], gpu=False)
        if code:
            raise RuntimeError('Combined correction/rehearsal corpus failed independent replay')
        # The correction candidate has the same parent and diagnostic cases.
        # The evaluator still checks the complete cache identity and checksum.
        baseline = out / 'diagnostic-baseline.json'
        if baseline.exists():
            (folder / 'supervised').mkdir(exist_ok=True)
            shutil.copyfile(baseline, folder / 'supervised/baseline.json')
        code = run(folder, 'supervised', ['scripts/run-operator-training.py', '--adapter', str(parent),
                   '--corpus', str(combined.path), '--bloom-bin', str(args.bloom_bin.resolve()),
                   '--out', str(folder / 'supervised'), '--epochs', '1', '--rl-updates', '0',
                   '--lr', '0.000001', '--head-lr', '0.000002', '--tool-frame-weight', '1',
                   '--max-len-cap', '9216', '--one-pass-per-trajectory',
                   '--development-tasks', ','.join(diagnostics), '--validation-seeds', '2'])
        if code:
            raise RuntimeError(f'Supervised correction failed with exit {code}')
        return json.loads((folder / 'supervised/status.json').read_text())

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
            atomic_json(folder / 'selection.json', dict(parent=str(parent), priority_families=priorities,
                note='Only aggregate failure family names steer priority; fresh TRAIN seeds/seen wording supply all training.'))
            code = run(folder, 'training', ['trainer/rl.py', '--adapter', str(args.reference.resolve()),
                       '--policy-adapter', str(parent), '--out', str(folder / 'training'), '--tasks', 'all',
                       '--adaptive-curriculum', '--curriculum-priorities', ','.join(priorities),
                       '--fixture-candidates', str(args.fixture_candidates),
                       '--seed-offset', str(args.seed_offset + (round_no - 1) * 1000000),
                       '--updates', str(args.updates), '--minutes', str(args.minutes),
                       '--prompts', '2', '--group', '2', '--lr', '0.000003', '--skip-development'])
            if code not in (0, 2):
                raise RuntimeError(f'Training failed with exit {code}; inspect training.log')
            trained = json.loads((folder / 'training/status.json').read_text())
            curriculum = json.loads((folder / 'training/curriculum.json').read_text())
            diagnostics = diagnostic_families(priorities, curriculum['requests'])
            atomic_json(folder / 'diagnostic-families.json', diagnostics)
            corrections = json.loads((folder / 'training/correction-prompts.json').read_text())
            rl_diagnostic = None
            if code == 2 and trained['phase'] == 'no_reward_variation':
                if not corrections or not args.rehearsal_corpus:
                    status('needs_supervised_corrections' if corrections else 'no_training_contrast',
                           round=round_no, adapter=str(parent), corrections=len(corrections),
                           next_action='Inspect saved sampling evidence; do not repeat the same ineffective loop')
                    return
                diagnostic = supervised(folder, parent, corrections, diagnostics)
                if diagnostic is None:
                    status('no_deployment_corrections', adapter=str(parent), round=round_no,
                           next_action='FP32 sampling failures did not yield verified deployment corrections')
                    return
                candidate = Path(diagnostic['adapter'])
            elif code:
                raise RuntimeError(f'Training failed with exit {code}')
            else:
                candidate = folder / 'deployment-adapter'
                shutil.copytree(Path(trained['checkpoint']) / 'adapter', candidate)
                shutil.copyfile(parent / 'training-runtime.json', candidate / 'training-runtime.json')
                diagnostic = compare(folder, 'diagnostic', parent, candidate, ','.join(diagnostics))
                rl_diagnostic = diagnostic['summary']
                if not improves(rl_diagnostic) and corrections and args.rehearsal_corpus:
                    corrected = supervised(folder, parent, corrections, diagnostics)
                    if corrected is not None:
                        diagnostic = corrected
                        candidate = Path(corrected['adapter'])
            full = compare(folder, 'full', parent, candidate, 'all') if improves(diagnostic['summary']) else None
            kept = bool(full and improves(full['summary']))
            atomic_json(folder / 'decision.json', dict(retained_for_next_round=kept,
                        rl_diagnostic=rl_diagnostic, diagnostic=diagnostic['summary'],
                        full=full['summary'] if full else None,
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
