import importlib.util
from pathlib import Path
import unittest

from gym import TRAIN, split_of, training_wordings, wording_index

spec = importlib.util.spec_from_file_location(
    'rl_inputs', Path(__file__).resolve().parents[1] / 'scripts/prepare-rl-inputs.py')
inputs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inputs)


class RLInputTests(unittest.TestCase):
    def test_every_seen_wording_has_a_distinct_train_case_and_reproduces(self):
        tasks = ['l4.transfer_missing_amount', 'l1.hyperliquid_balance', 'l0.list_wallets']
        plan = inputs.build_plan(tasks, 910000)
        self.assertEqual(plan, inputs.build_plan(tasks, 910000))
        self.assertNotEqual(plan['prompts'], inputs.build_plan(tasks, 920000)['prompts'])
        self.assertFalse(plan['execution_verified'])
        pairs = [(p['task_id'],p['seed']) for p in plan['prompts']]
        self.assertEqual(len(pairs),len(set(pairs)))
        for task in tasks:
            count = len(training_wordings(task))
            rows = [p for p in plan['prompts'] if p['task_id']==task]
            self.assertEqual({wording_index(task,p['seed'],count) for p in rows},set(range(count)))
            for index in range(count):
                self.assertEqual(sum(wording_index(task,p['seed'],count)==index for p in rows),3)
            self.assertTrue(all(split_of(p['seed'])==TRAIN and p['wording']=='seen' for p in rows))

    def test_duplicate_tasks_and_negative_seed_are_rejected(self):
        for tasks, offset in [([],0),(['l0.list_wallets']*2,0),(['l0.list_wallets'],-1)]:
            with self.assertRaises(ValueError):
                inputs.build_plan(tasks,offset)
