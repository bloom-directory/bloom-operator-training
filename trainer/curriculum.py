"""Allocate TRAIN requests and bounded retries using verified outcome evidence."""
from collections import Counter, defaultdict
import hashlib
import json
import random
import re

from gym import TRAIN, split_of, training_wordings, wording_balanced_seeds, wording_index


def preview_fixture(gym, task, seed):
    """Inspect an isolated TRAIN fixture without issuing any model commands."""
    from agent_loop import normalise_observation
    if split_of(seed) != TRAIN:
        raise ValueError('Fixture previews must use TRAIN seeds')
    episode = gym.start(task, seed, 'seen')
    try:
        text = normalise_observation([episode.instruction, episode.context])
        shape = re.sub(r'\d+', '0', re.sub(r'[A-Za-z]+', 'a', episode.wallet))
        return dict(wallet=episode.wallet, chain=episode.chain, wallet_shape=shape,
                    request=hashlib.sha256(json.dumps(text, sort_keys=True).encode()).hexdigest())
    finally:
        gym.release(episode.episode_id)


class Curriculum:
    def __init__(self, tasks, *, offset, seed=42, priorities=(), state=None, fixture_candidates=1):
        self.tasks = sorted(tasks)
        self.offset = offset
        self.seed = seed
        self.priorities = set(priorities)
        if type(fixture_candidates) is not int or not 1 <= fixture_candidates <= 32:
            raise ValueError('Fixture candidate count must be between 1 and 32')
        self.fixture_candidates = fixture_candidates
        if not self.tasks or len(set(self.tasks)) != len(self.tasks) or not self.priorities <= set(self.tasks):
            raise ValueError('Curriculum needs unique tasks and known priorities')
        self.wordings = {t: len(training_wordings(t)) for t in self.tasks}
        self.state = state or dict(version=1, selections=0, cells={}, requests=[], corrections=[])
        self.identity = dict(tasks=self.tasks, offset=offset, seed=seed,
                             priorities=sorted(self.priorities), wordings=self.wordings,
                             fixture_candidates=fixture_candidates, replay_limit=2)
        if state and state.get('identity') != self.identity:
            raise ValueError('Curriculum identity changed; start a fresh run')
        self.state['identity'] = self.identity

    def stats(self, task, index):
        return self.state['cells'].get(f'{task}/{index}', dict(groups=0, passed=0, failed=0))

    def choose(self, count, *, preview=None):
        if not 1 <= count <= len(self.tasks):
            raise ValueError('Curriculum batch must fit the available families')
        if self.fixture_candidates > 1 and preview is None:
            raise ValueError('Diverse fixture selection needs an actual fixture preview')
        chosen = []
        used = {(r['task_id'], r['seed']) for r in self.state['requests']}
        for _ in range(count):
            step = self.state['selections']
            rng = random.Random(self.seed + step)
            tasks = [t for t in self.tasks if t not in {t for t, _ in chosen}]
            rng.shuffle(tasks)
            # Spend one quarter of slots learning from verified mixed outcomes.
            # Generate fresh on-policy rollouts; never reuse old token gradients.
            # The latest group must still be mixed, with at most two retries.
            if step % 4 == 2:
                latest = {(r['task_id'], r['seed']): r for r in self.state['requests']}
                attempts = Counter((r['task_id'], r['seed']) for r in self.state['requests'])
                eligible = [r for key, r in latest.items() if r['task_id'] in tasks
                            and r.get('observed') and 0 < r['passed'] < r['samples']
                            and attempts[key] <= self.identity['replay_limit']]
                rng.shuffle(eligible)
                if eligible:
                    previous = min(eligible, key=lambda r: attempts[r['task_id'], r['seed']])
                    request = {k: previous[k] for k in
                               ('task_id', 'seed', 'wording', 'wording_index', 'fixture') if k in previous}
                    request.update(exploration=False, replayed=True)
                    self.state['requests'].append(request)
                    self.state['selections'] += 1
                    chosen.append((request['task_id'], request['seed']))
                    continue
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
                bank = wording_balanced_seeds(task, self.fixture_candidates, offset=offset, depth=1)
                candidates = [bank[i * self.wordings[task] + index] for i in range(self.fixture_candidates)]
                candidates = [s for s in candidates if (task, s) not in used]
                if candidates:
                    break
                offset += 1000
            request = dict(task_id=task, wording='seen', wording_index=index, exploration=explore)
            if preview:
                observations = [(s, preview(task, s)) for s in candidates]
                counts = Counter((key, value) for r in self.state['requests'] if r['task_id'] == task
                                 for key, value in r.get('fixture', {}).items())
                seed, features = max(observations, key=lambda pair:
                    sum(1 / (1 + counts[(key, value)]) for key, value in pair[1].items()))
                request['fixture'] = features
                request['candidates'] = [dict(seed=s, fixture=f) for s, f in observations]
            else:
                seed = candidates[0]
            request['seed'] = seed
            self.state['requests'].append(request)
            self.state['selections'] += 1
            used.add((task, seed))
            chosen.append((task, seed))
        return chosen

    def observe(self, rows):
        groups = defaultdict(list)
        requested = {(r['task_id'], r['seed']) for r in self.state['requests'] if not r.get('observed')}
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
            request = next(r for r in self.state['requests']
                           if (r['task_id'], r['seed']) == (task, seed) and not r.get('observed'))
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
