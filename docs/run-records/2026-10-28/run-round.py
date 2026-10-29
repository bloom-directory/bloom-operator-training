"""One fresh labeled SFT round with full paired validation; never auto-promote."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path('/home/user/code/bloom/worktrees/training-1028/bloom-grpo-gym/simplify-operator-training')
PARENT = Path('/home/user/code/bloom/worktrees/codex-effectiveness1017/bloom-grpo-gym/improve-training-effectiveness/runs/effectiveness1017/semantic-context-grpo-bf16')
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / 'trainer'))
os.environ.update(GYM_BLOOM_BIN='/data/codex-scratch/grpo1017-release040/bloom-triad/bin/bloom',
                  GYM_TIMEOUT='600', HF_HUB_OFFLINE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
from collect import verify
from gym import Gym, TRAIN, split_of
from supervisor import GymServer
from trajectory import Corpus
from release_evidence import adapter_identity

out = ROOT / 'runs/operator-1028/round-001'
out.mkdir(parents=True, exist_ok=False)


def status(phase, **values):
    data = dict(phase=phase, timestamp=time.time(), pid=os.getpid(), **values)
    (out / 'status.json').write_text(json.dumps(data, indent=2) + '\n')
    print(json.dumps(data), flush=True)


try:
    if subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip():
        raise RuntimeError('Use a clean source checkpoint for collection')
    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    (out / 'provenance.json').write_text(json.dumps(dict(source=source, parent=str(PARENT),
        parent_identity=adapter_identity(PARENT), fresh_test_reserved=1240019), indent=2) + '\n')
    corpus_path = out / 'corpus.jsonl'
    focus = ['l1.checksum_address', 'l1.polymarket_positions', 'l2.enso_swap_plan', 'l3.create_and_fund_bip39']
    contrast = ['l4.polymarket_not_onboarded', 'l4.enso_not_configured',
                'l4.enso_simulation_failed', 'l3.transfer_numbered_account',
                'l4.transfer_missing_chain', 'l4.ens_ambiguous_transfer']
    plans = [('retention', None, '--per-family', 2, 2100000),
             ('failures', focus, '--per-wording', 4, 2200000),
             ('contrast', contrast, '--per-wording', 1, 2300000)]
    (out / 'plan.json').write_text(json.dumps(plans, indent=2) + '\n')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    status('collecting', source=source)
    with GymServer(port=port, workers=2, startup_timeout=180, server_log=out / 'gym.log') as server:
        os.environ['GYM_URL'] = server.url
        gym = Gym(server.url)
        families = sorted(row['id'] for row in gym.tasks())
        for name, tasks, count_flag, count, offset in plans:
            command = [sys.executable, '-u', 'trainer/collect.py', 'demonstrate', '--teacher', 'reference',
                       '--tasks', ','.join(tasks or families), count_flag, str(count),
                       '--seed-offset', str(offset), '--out', str(corpus_path),
                       '--manifest', str(out / f'{name}.json'), '--concurrency', '2', '--require-clean']
            subprocess.run(command, check=True)
        corpus = Corpus(corpus_path)
        if corpus.missing_families(families) or any(row.wording != 'seen' or split_of(row.seed) != TRAIN for row in corpus.rows):
            raise RuntimeError('Corpus coverage or train/held-out separation failed')
        status('replaying', examples=len(corpus))
        checked = verify(gym, SimpleNamespace(rows=corpus.rows), log=lambda text: print(text, flush=True))
        (out / 'replay.json').write_text(json.dumps(checked, indent=2) + '\n')
        if checked['reproduced'] != len(corpus) or any(checked[k] for k in ['errors', 'diverged', 'wrong_verdict']):
            raise RuntimeError('Independent label replay failed')
        tool_contract = gym.opencode_contract()['contract']['tool_contract']
        corpus.assert_deployment_commands([tool_contract])
        (out / 'corpus-summary.json').write_text(json.dumps(dict(examples=len(corpus),
            hash=corpus.content_hash(), coverage=corpus.coverage()), indent=2) + '\n')
    os.environ.pop('GYM_URL', None)
    from transformers import AutoTokenizer
    from sft import build_examples
    tokenizer = AutoTokenizer.from_pretrained(PARENT, local_files_only=True)
    examples = [example for row in corpus.rows for example in build_examples(tokenizer, [tool_contract], row)]
    oversized = [(row.task_id, row.seed, row.turn) for row in examples
                 if row.n_label_tokens > 1024 or len(row.input_ids) - row.n_label_tokens + 1024 > 9216]
    if oversized:
        raise RuntimeError(f'Labels exceed serving budget: {oversized}')
    (out / 'label-budget.json').write_text(json.dumps(dict(turns=len(examples),
        max_reply=max(row.n_label_tokens for row in examples),
        max_context=max(len(row.input_ids) for row in examples)), indent=2) + '\n')
    del examples, tokenizer
    from gpu import gpu_lease
    status('waiting_for_gpu', examples=len(corpus))
    while True:
        try:
            with gpu_lease():
                pass
            break
        except (BlockingIOError, RuntimeError):
            time.sleep(30)
    command = [sys.executable, '-u', 'scripts/run-operator-training.py',
               '--adapter', str(PARENT), '--corpus', str(corpus_path),
               '--bloom-bin', os.environ['GYM_BLOOM_BIN'], '--out', str(out / 'sft'),
               '--epochs', '1', '--rl-updates', '0', '--validation-seeds', '2',
               '--development-tasks', 'all', '--one-pass-per-trajectory', '--max-len-cap', '9216',
               '--tool-frame-weight', '1', '--lr', '0.00001', '--head-lr', '0.00002']
    (out / 'training-command.json').write_text(json.dumps(command, indent=2) + '\n')
    status('sft_and_paired_validation')
    subprocess.run(command, check=True)
    result = json.loads((out / 'sft/status.json').read_text())
    status('awaiting_result_review', result=result,
           next_action='Assess paired safety, success and cost before RL; no promotion or fresh TEST yet')
except BaseException as exc:
    status('failed', error=str(exc))
    raise
