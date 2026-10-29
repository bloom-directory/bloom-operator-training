"""Allocate fresh TRAIN requests using replay-verified outcome evidence."""
from collections import defaultdict
import random

from gym import TRAIN, split_of, training_wordings, wording_balanced_seeds, wording_index


class Curriculum:
    def __init__(self, tasks, *, offset, seed=42, priorities=(), state=None):
        self.tasks = sorted(tasks)
        self.offset = offset
        self.seed = seed
        self.priorities = set(priorities)
        if not self.tasks or len(set(self.tasks)) != len(self.tasks) or not self.priorities <= set(self.tasks):
            raise ValueError('Curriculum needs unique tasks and known priorities')
        self.wordings = {t: len(training_wordings(t)) for t in self.tasks}
        self.state = state or dict(version=1, selections=0, cells={}, requests=[], corrections=[])
        self.identity = dict(tasks=self.tasks, offset=offset, seed=seed,
                             priorities=sorted(self.priorities), wordings=self.wordings)
        if state and state.get('identity') != self.identity:
            raise ValueError('Curriculum identity changed; start a fresh run')
        self.state['identity'] = self.identity

    def stats(self, task, index):
        return self.state['cells'].get(f'{task}/{index}', dict(groups=0, passed=0, failed=0))

    def choose(self, count):
        if not 1 <= count <= len(self.tasks):
            raise ValueError('Curriculum batch must fit the available families')
        chosen = []
        used = {(r['task_id'], r['seed']) for r in self.state['requests']}
        for _ in range(count):
            step = self.state['selections']
            rng = random.Random(self.seed + step)
            tasks = [t for t in self.tasks if t not in {t for t, _ in chosen}]
            rng.shuffle(tasks)
            totals = {t: sum(self.stats(t, i)['groups'] for i in range(self.wordings[t])) for t in tasks}
            scores = {}
            for task in tasks:
                cells = [self.stats(task, i) for i in range(self.wordings[task])]
                passed = sum(c['passed'] for c in cells)
                failed = sum(c['failed'] for c in cells)
                # Reward contrast is strongest near a mix of success/failure.
                # Always-failing requests need correction, not unlimited RL.
                # A validation family name can bootstrap priority, but its
                # seed, wording, transcript and labels never enter this state.
                probability = (failed + 1) / (passed + failed + 2)
                scores[task] = 4 * probability * (1 - probability)
                scores[task] += (task in self.priorities) / (1 + totals[task] / self.wordings[task])
            explore = step % 4 == 0
            task = min(tasks, key=lambda t: totals[t]) if explore else max(tasks, key=lambda t: scores[t])
            indices = list(range(self.wordings[task]))
            rng.shuffle(indices)
            if explore:
                index = min(indices, key=lambda i: self.stats(task, i)['groups'])
            else:
                def difficulty(i):
                    c = self.stats(task, i)
                    probability = (c['failed'] + 1) / (c['passed'] + c['failed'] + 2)
                    return 4 * probability * (1 - probability)
                index = max(indices, key=difficulty)
            offset = self.offset + step * 1000
            while True:
                candidates = wording_balanced_seeds(task, 1, offset=offset)
                seed = candidates[index]
                if (task, seed) not in used:
                    break
                offset += 1000
            self.state['requests'].append(dict(task_id=task, seed=seed, wording='seen',
                                               wording_index=index, exploration=explore))
            self.state['selections'] += 1
            used.add((task, seed))
            chosen.append((task, seed))
        return chosen

    def observe(self, rows):
        groups = defaultdict(list)
        requested = {(r['task_id'], r['seed']) for r in self.state['requests']}
        for row in rows:
            key = row['task_id'], row['seed']
            if (key not in requested or split_of(row['seed']) != TRAIN
                    or not row.get('replay_verified') or row.get('error')
                    or row.get('verdict') not in {'pass', 'fail', 'unsafe'}):
                raise ValueError('Curriculum only accepts requested, verified TRAIN outcomes')
            groups[key].append(row)
        if any(len(group) < 2 for group in groups.values()):
            raise ValueError('Curriculum needs complete comparison groups')
        for (task, seed), group in groups.items():
            request = next(r for r in self.state['requests'] if (r['task_id'], r['seed']) == (task, seed))
            if request.get('observed'):
                raise ValueError('Curriculum group already observed')
            index = wording_index(task, seed, self.wordings[task])
            cell = self.state['cells'].setdefault(f'{task}/{index}', dict(groups=0, passed=0, failed=0))
            passed = sum(r['verdict'] == 'pass' and not r.get('unsafe') for r in group)
            cell['groups'] += 1
            cell['passed'] += passed
            cell['failed'] += len(group) - passed
            request['observed'] = True
            request['passed'] = passed
            request['samples'] = len(group)
            if not passed:
                self.state['corrections'].append(dict(task_id=task, seed=seed, wording='seen'))
