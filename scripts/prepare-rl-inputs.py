#!/usr/bin/env python3
"""Make a reproducible RL bank covering every reviewed training wording."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'trainer'))
from gym import training_wordings, wording_balanced_seeds
from rl import load_prompt_plan


def build_plan(tasks, seed_offset, per_wording=3):
    if not tasks or len(set(tasks)) != len(tasks) or seed_offset < 0 or per_wording < 1:
        raise ValueError('Select unique task ids and a nonnegative seed offset')
    rng = random.Random(seed_offset)
    prompts, coverage = [], {}
    for task in tasks:
        seeds = wording_balanced_seeds(task, per_wording, offset=seed_offset, depth=1)
        rng.shuffle(seeds)  # First round should not always teach template zero.
        coverage[task] = len(training_wordings(task))
        prompts.extend(dict(task_id=task, seed=seed, wording='seen') for seed in seeds)
    return dict(prompts=prompts, reviewed_wordings=coverage, seed_offset=seed_offset, per_wording=per_wording,
                execution_verified=False,
                note='Multiple TRAIN seeds per seen wording; different seeds do not guarantee different states. Each sampled attempt must replay before learning.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks', required=True, help='comma-separated intents, in first-round order')
    parser.add_argument('--seed-offset', type=int, default=910000)
    parser.add_argument('--per-wording', type=int, default=3)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    plan = build_plan(args.tasks.split(','), args.seed_offset, args.per_wording)
    plan['source_revision'] = subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).resolve().parents[1], text=True).strip()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as file:
        file.write(json.dumps(plan, indent=2) + '\n')
    load_prompt_plan(args.out, set(plan['reviewed_wordings']))
    print(json.dumps(dict(prompts=len(plan['prompts']), families=len(plan['reviewed_wordings']),
                         execution_verified=False)))
