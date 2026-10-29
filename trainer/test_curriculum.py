"""Behavioral checks for failure-driven sampling and isolation of evaluation."""
import copy
from collections import Counter
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from unittest.mock import Mock

from curriculum import Curriculum, preview_fixture
from gym import TRAIN, split_of, wording_index


class CurriculumTests(unittest.TestCase):
    def setUp(self):
        self.words = patch('curriculum.training_wordings', return_value=['a', 'b', 'c'])
        self.words.start()
        self.addCleanup(self.words.stop)
        # Seed selection consults gym's wording count independently.
        self.gym_words = patch('gym.training_wordings', return_value=['a', 'b', 'c'])
        self.gym_words.start()
        self.addCleanup(self.gym_words.stop)

    def rows(self, prompts, weak='hard'):
        return [dict(task_id=t, seed=s, verdict=('fail' if t == weak and j == 0 else 'pass'),
                     replay_verified=True, unsafe=[]) for t, s in prompts for j in range(2)]

    def test_failures_get_more_work_without_starving_other_families(self):
        c = Curriculum(['easy', 'hard', 'other'], offset=6100000)
        counts = dict(easy=0, hard=0, other=0)
        for _ in range(90):
            p = c.choose(1)
            counts[p[0][0]] += 1
            c.observe(self.rows(p))
        self.assertGreater(counts['hard'], counts['easy'] * 2)
        self.assertGreater(counts['hard'], counts['other'] * 2)
        self.assertGreaterEqual(min(counts.values()), 6)
        for task in counts:
            seen = {r['wording_index'] for r in c.state['requests'] if r['task_id'] == task}
            self.assertEqual(seen, {0, 1, 2})
        pairs = {(r['task_id'], r['seed']) for r in c.state['requests']}
        counts = Counter((r['task_id'], r['seed']) for r in c.state['requests'])
        self.assertLess(len(pairs), 90)
        self.assertLessEqual(max(counts.values()), 3)
        self.assertTrue(all(split_of(seed) == TRAIN for _, seed in pairs))

    def test_checkpoint_roundtrip_reproduces_next_requests(self):
        c = Curriculum(['easy', 'hard'], offset=6100000, priorities=['hard'])
        for _ in range(8):
            p = c.choose(2)
            c.observe(self.rows(p))
        restored = Curriculum(['easy', 'hard'], offset=6100000, priorities=['hard'],
                              state=copy.deepcopy(c.state))
        self.assertEqual(c.choose(2), restored.choose(2))
        with self.assertRaises(ValueError):
            Curriculum(['easy', 'hard'], offset=6101000, state=copy.deepcopy(c.state))

    def test_replays_stop_when_request_is_solved_or_needs_correction(self):
        for outcome in ('pass', 'fail'):
            with self.subTest(outcome=outcome):
                c = Curriculum(['hard'], offset=6100000)
                first = c.choose(1)
                c.observe(self.rows(first))
                fresh = c.choose(1)
                c.observe(self.rows(fresh, weak='none'))
                replay = c.choose(1)
                self.assertEqual(first, replay)
                self.assertTrue(c.state['requests'][-1]['replayed'])
                rows = self.rows(replay)
                for row in rows:
                    row['verdict'] = outcome
                c.observe(rows)
                for _ in range(12):
                    prompts = c.choose(1)
                    self.assertNotEqual(first, prompts)
                    c.observe(self.rows(prompts, weak='none'))
                self.assertEqual(len(c.state['corrections']), int(outcome == 'fail'))

    def test_replay_uses_latest_outcome_and_resumes_deterministically(self):
        c = Curriculum(['hard'], offset=6100000)
        for _ in range(6):
            prompts = c.choose(1)
            c.observe(self.rows(prompts))
        restored = Curriculum(['hard'], offset=6100000, state=copy.deepcopy(c.state))
        self.assertEqual(c.choose(1), restored.choose(1))
        self.assertTrue(c.state['requests'][-1]['replayed'])
        self.assertEqual(c.state, restored.state)

    def test_always_failing_cases_do_not_monopolize_rl_sampling(self):
        c = Curriculum(['easy', 'mixed', 'unsolved'], offset=6100000)
        counts = dict(easy=0, mixed=0, unsolved=0)
        for _ in range(90):
            prompts = c.choose(1)
            task, seed = prompts[0]
            counts[task] += 1
            rows = [dict(task_id=task, seed=seed, replay_verified=True,
                         verdict='fail' if task == 'unsolved' or (task == 'mixed' and i == 0) else 'pass')
                    for i in range(2)]
            c.observe(rows)
        self.assertGreater(counts['mixed'], 2 * counts['unsolved'])
        self.assertGreater(counts['unsolved'], 0)
        self.assertEqual(len(c.state['corrections']), counts['unsolved'])

    def test_unverified_unknown_and_evaluation_rows_cannot_steer_sampling(self):
        c = Curriculum(['easy'], offset=6100000)
        p = c.choose(1)
        rows = self.rows(p)
        for change in ({'replay_verified': False}, {'seed': 74018}, {'seed': 1240019},
                       {'task_id': 'unknown'}, {'verdict': 'error'}, {'error': 'timeout'}):
            invalid = copy.deepcopy(rows)
            invalid[0].update(change)
            before = copy.deepcopy(c.state)
            with self.assertRaises(ValueError):
                c.observe(invalid)
            self.assertEqual(before, c.state)

    def test_all_failure_requests_become_corrections_not_successes(self):
        c = Curriculum(['hard'], offset=6100000)
        p = c.choose(1)
        rows = self.rows(p)
        for r in rows:
            r['verdict'] = 'unsafe'
        c.observe(rows)
        self.assertEqual(c.state['corrections'], [dict(task_id=p[0][0], seed=p[0][1], wording='seen')])
        self.assertEqual(sum(v['passed'] for v in c.state['cells'].values()), 0)
        with self.assertRaises(ValueError):
            c.observe(rows)

    def test_selected_wording_matches_actual_seed_and_batch_families_differ(self):
        c = Curriculum(['easy', 'hard'], offset=6100000)
        p = c.choose(2)
        self.assertEqual(len({t for t, _ in p}), 2)
        for r in c.state['requests']:
            self.assertEqual(r['wording_index'], wording_index(r['task_id'], r['seed'], 3))

    def test_preview_uses_only_train_and_releases_even_when_inspection_fails(self):
        gym = Mock()
        episode = SimpleNamespace(episode_id='preview', wallet='eth-long-12', chain='base',
                                  instruction='Inspect the requested wallet.', context=[])
        gym.start.return_value = episode
        result = preview_fixture(gym, 'task', 6100001)
        self.assertEqual(result['wallet_shape'], 'a-a-0')
        gym.start.assert_called_once_with('task', 6100001, 'seen')
        gym.release.assert_called_once_with('preview')
        gym.step.assert_not_called()
        for seed in (74018, 1240019):
            with self.assertRaises(ValueError):
                preview_fixture(gym, 'task', seed)
        self.assertEqual(gym.start.call_count, 1)
        with patch('agent_loop.normalise_observation', side_effect=RuntimeError('bad preview')):
            with self.assertRaises(RuntimeError):
                preview_fixture(gym, 'task', 6100002)
        self.assertEqual(gym.release.call_count, 2)

    def test_fixture_selection_reaches_rare_entity_shapes_without_model_hints(self):
        def preview(task, seed):
            numbered = seed % 10 == 7
            return dict(wallet='vault-2' if numbered else 'alice', chain='anvil',
                        wallet_shape='a-0' if numbered else 'a', request='numbered' if numbered else 'plain')
        with patch('curriculum.training_wordings', return_value=['one']), \
                patch('gym.training_wordings', return_value=['one']):
            c = Curriculum(['task'], offset=6100000, fixture_candidates=8)
            with self.assertRaises(ValueError):
                c.choose(1)
            first = c.choose(1, preview=preview)
            c.observe(self.rows(first))
            second = c.choose(1, preview=preview)
            self.assertNotEqual(first, second)
            self.assertEqual(c.state['requests'][0]['fixture']['wallet_shape'], 'a')
            self.assertEqual(c.state['requests'][1]['fixture']['wallet_shape'], 'a-0')
            self.assertEqual(len(c.state['requests'][1]['candidates']), 8)
            self.assertTrue(all(split_of(r['seed']) == TRAIN for r in c.state['requests'][1]['candidates']))
            restored = Curriculum(['task'], offset=6100000, fixture_candidates=8, state=copy.deepcopy(c.state))
            self.assertEqual(c.choose(1, preview=preview), restored.choose(1, preview=preview))


if __name__ == '__main__':
    unittest.main()
