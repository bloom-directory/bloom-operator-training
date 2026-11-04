#!/usr/bin/env python3
"""Collect one independently replayed TRAIN demonstration per seen wording."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'trainer'))
from collect import verify
from gym import Gym, TRAIN, split_of, training_tasks, training_wordings, wording_index
from supervisor import GymServer
from trajectory import Corpus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--bloom-bin', required=True)
    parser.add_argument('--seed-offset', type=int, required=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    if subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip():
        raise RuntimeError('Collect from a clean committed checkout')
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    os.environ.update(GYM_BLOOM_BIN=str(Path(args.bloom_bin).resolve()), GYM_TIMEOUT='600')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    with GymServer(port=port, workers=2, startup_timeout=180, server_log=out / 'gym.log') as server:
        os.environ['GYM_URL'] = server.url
        gym = Gym(server.url)
        tasks = sorted(row['id'] for row in training_tasks(gym.tasks()))
        path = out / 'corpus.jsonl'
        subprocess.run([sys.executable, '-u', 'trainer/collect.py', 'demonstrate', '--teacher', 'reference',
                        '--tasks', ','.join(tasks), '--per-wording', '1', '--seed-offset', str(args.seed_offset),
                        '--out', str(path), '--manifest', str(out / 'collection.json'),
                        '--concurrency', '2', '--require-clean'], check=True)
        corpus = Corpus(path)
        expected = sum(len(training_wordings(task)) for task in tasks)
        if len(corpus) != expected or corpus.missing_families(tasks):
            raise RuntimeError('The requested wording coverage was not collected')
        if any(row.wording != 'seen' or split_of(row.seed) != TRAIN for row in corpus.rows):
            raise RuntimeError('Held-out data must not enter training')
        for task in tasks:
            size = len(training_wordings(task))
            seen = {wording_index(task, row.seed, size) for row in corpus.rows if row.task_id == task}
            if seen != set(range(size)):
                raise RuntimeError(f'Missing training wordings for {task}')
        def replay(rows):
            return verify(Gym(server.url), SimpleNamespace(rows=rows), log=lambda text: print(text, flush=True))
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(replay, [corpus.rows[::2], corpus.rows[1::2]]))
        checked = {key: sum(row[key] for row in results) for key in ['checked', 'reproduced', 'errors']}
        checked.update({key: [entry for row in results for entry in row[key]] for key in ['diverged', 'wrong_verdict']})
        (out / 'replay.json').write_text(json.dumps(checked, indent=2) + '\n')
        if checked['reproduced'] != len(corpus) or any(checked[key] for key in ['errors', 'diverged', 'wrong_verdict']):
            raise RuntimeError('Independent replay failed')
        corpus.assert_deployment_commands([gym.opencode_contract()['contract']['tool_contract']])
        turns = {task: sum(sum(message.get('trainable', False) for message in row.messages)
                          for row in corpus.rows if row.task_id == task) for task in tasks}
        (out / 'status.json').write_text(json.dumps(dict(phase='verified', examples=len(corpus),
            corpus_hash=corpus.content_hash(), coverage=corpus.coverage(), labeled_turns=turns,
            contract=gym.opencode_contract()), indent=2) + '\n')


if __name__ == '__main__':
    main()
