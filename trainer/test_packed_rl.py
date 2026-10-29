import copy
import unittest
from unittest.mock import patch

import torch

from rl import likelihood_batches, token_logps, update_policy
from test_rl import tiny_model


def trajectory(model, ending=(9, 10)):
    turns = [dict(prompt_ids=[1, 2], generated_ids=[3, 4]),
             dict(prompt_ids=[1, 2, 3, 4, 5], generated_ids=[6, 7]),
             dict(prompt_ids=[1, 2, 3, 4, 5, 6, 7, 8], generated_ids=list(ending))]
    with torch.no_grad():
        for turn in turns:
            turn['sampled_logps'] = token_logps(model, turn).tolist()
    return turns


class PackedLikelihoodTests(unittest.TestCase):
    def test_context_rewrite_is_not_used_to_score_original_reply(self):
        model = tiny_model()
        turns = trajectory(model)
        turns[1]['prompt_ids'][2] = 12
        batches = likelihood_batches(turns)
        self.assertEqual(len(batches), 2)
        self.assertTrue(any(batch is turns[1] for batch in batches))
        self.assertEqual(sum(len(batch['generated_ids']) for batch in batches), 6)

    def test_split_and_duplicate_positions_preserve_every_sampled_label(self):
        model = tiny_model()
        turns = trajectory(model)
        turns.append(copy.deepcopy(turns[0]))
        for limit in (1, 3, 512):
            with self.subTest(limit=limit):
                batches = likelihood_batches(turns, limit)
                self.assertTrue(all(len(batch['generated_ids']) <= limit for batch in batches))
                labels = [(id(t), offset) for batch in batches for t, offset in batch['_targets']]
                self.assertCountEqual(labels, [(id(t), offset) for t in turns for offset in range(2)])
                for batch in batches:
                    actual = token_logps(model, batch)
                    expected = torch.stack([token_logps(model, t)[offset] for t, offset in batch['_targets']])
                    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)

    def test_full_update_matches_unbatched_reference_and_preserves_raw_evidence(self):
        for changed in (False, True):
            with self.subTest(different_reference=changed):
                self.assert_update_matches(changed)

    def assert_update_matches(self, changed):
        fast = tiny_model()
        if changed:
            with torch.no_grad():
                for name, parameter in fast.named_parameters():
                    if '.default.' in name and 'lora_B' in name:
                        parameter.add_(0.01)
        slow = copy.deepcopy(fast)
        rows = [dict(task_id='a', seed=1, turns=trajectory(fast, ending), reward=reward)
                for ending, reward in [((9, 10), 1), ((11, 12), -1)]]
        original = copy.deepcopy(rows)
        opt = torch.optim.SGD([p for p in fast.parameters() if p.requires_grad], lr=0.1)
        packed = update_policy(fast, rows, opt, max_tokens=4, max_turns=4)
        slow_opt = torch.optim.SGD([p for p in slow.parameters() if p.requires_grad], lr=0.1)
        with patch('rl.likelihood_batches', side_effect=lambda turns: turns):
            unbatched = update_policy(slow, copy.deepcopy(original), slow_opt, max_tokens=4, max_turns=4)
        passes = 3 if changed else 2
        self.assertEqual(packed['likelihood_forward_passes'], 2 * passes)
        self.assertEqual(unbatched['likelihood_forward_passes'], 6 * passes)
        self.assertEqual(packed['reference_sha256'], unbatched['reference_sha256'])
        for a, b in zip(fast.parameters(), slow.parameters()):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)
        for before, after in zip(original, rows):
            for old, new in zip(before['turns'], after['turns']):
                for key in ('prompt_ids', 'generated_ids', 'sampled_logps'):
                    self.assertEqual(old[key], new[key])
                for key in ('old_training_logps', 'reference_logps'):
                    self.assertEqual(len(new[key]), len(new['generated_ids']))
                    self.assertTrue(all(isinstance(value, float) for value in new[key]))


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
