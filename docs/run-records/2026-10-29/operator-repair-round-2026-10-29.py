"""One conservative repair round from the unregressed parent; compare all tasks."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root = Path('/home/user/code/bloom/worktrees/improve-1029/bloom-grpo-gym/repair-training-regressions')
os.chdir(root)
sys.path.insert(0, str(root / 'trainer'))
os.environ.update(HF_HUB_OFFLINE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', GYM_TIMEOUT='600')
from trajectory import Corpus
from gym import TRAIN, split_of
from gpu import gpu_lease
from release_evidence import adapter_identity

base = root / 'runs/repair1029'
out = base / 'round-002'
out.mkdir(exist_ok=False)
parent = Path('/home/user/code/bloom/worktrees/codex-effectiveness1017/bloom-grpo-gym/improve-training-effectiveness/runs/effectiveness1017/semantic-context-grpo-bf16')


def status(phase, **values):
    value = dict(phase=phase, timestamp=time.time(), **values)
    (out / 'status.json').write_text(json.dumps(value, indent=2) + '\n')
    print(json.dumps(value), flush=True)


try:
    status('waiting_for_corrections')
    while subprocess.check_output(['systemctl', '--user', 'show', 'bloom-operator-varied1029',
                                   '-p', 'ActiveState', '--value'], text=True).strip() in {'active', 'activating'}:
        time.sleep(30)
    if subprocess.check_output(['systemctl', '--user', 'show', 'bloom-operator-varied1029',
                               '-p', 'Result', '--value'], text=True).strip() != 'success':
        raise RuntimeError('Correction probe failed')
    bank = base / 'wording-bank'
    bank_status = json.loads((bank / 'status.json').read_text())
    if bank_status['phase'] != 'verified':
        raise RuntimeError('Reference bank has not passed independent replay')
    check = json.loads((base / 'on-policy-varied/replay.json').read_text())
    if check['checked'] != check['reproduced'] or check['errors'] or check['diverged'] or check['wrong_verdict']:
        raise RuntimeError('Corrections did not reproduce')
    corpus = Corpus(out / 'corpus.jsonl')
    for path in [bank / 'corpus.jsonl', base / 'on-policy-varied/corpus.jsonl']:
        for row in Corpus(path).rows:
            if split_of(row.seed) != TRAIN or row.wording != 'seen':
                raise RuntimeError('Held-out input in training')
            corpus.add(row)
    if len(corpus.coverage()) != 61:
        raise RuntimeError('Missing retention coverage')
    from transformers import AutoTokenizer
    from sft import build_examples
    tokenizer = AutoTokenizer.from_pretrained(parent, local_files_only=True)
    tools = [bank_status['contract']['contract']['tool_contract']]
    examples = [example for row in corpus.rows for example in build_examples(tokenizer, tools, row)]
    if any(e.n_label_tokens > 1024 or len(e.input_ids) - e.n_label_tokens + 1024 > 9216 for e in examples):
        raise RuntimeError('A label exceeds the serving budget')
    del examples, tokenizer
    (out / 'provenance.json').write_text(json.dumps(dict(parent=str(parent),
        parent_identity=adapter_identity(parent), corpus_hash=corpus.content_hash(),
        coverage=corpus.coverage(), sources=corpus.by_source(),
        source=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()), indent=2) + '\n')
    status('waiting_for_gpu', examples=len(corpus))
    while True:
        try:
            with gpu_lease():
                pass
            break
        except (BlockingIOError, RuntimeError):
            time.sleep(30)
    command = [sys.executable, '-u', 'scripts/run-operator-training.py', '--adapter', str(parent),
               '--corpus', str(out / 'corpus.jsonl'), '--bloom-bin', '/data/codex-scratch/grpo1017-release040/bloom-triad/bin/bloom',
               '--out', str(out / 'sft'), '--epochs', '1', '--rl-updates', '0', '--validation-seeds', '2',
               '--development-tasks', 'all', '--one-pass-per-trajectory', '--max-len-cap', '9216',
               '--tool-frame-weight', '1', '--lr', '0.000002', '--head-lr', '0.000004']
    (out / 'command.json').write_text(json.dumps(command, indent=2) + '\n')
    status('training_and_validation')
    subprocess.run(command, check=True)
    result = json.loads((out / 'sft/status.json').read_text())
    status(result['phase'], result=result)
except BaseException as exc:
    status('failed', error=str(exc))
    raise
