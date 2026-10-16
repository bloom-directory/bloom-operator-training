import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


spec = importlib.util.spec_from_file_location(
    'rl_analysis', Path(__file__).resolve().parents[1] / 'scripts/analyze-rl-run.py')
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


class SamplingAnalysisTests(unittest.TestCase):
    def test_completed_evidence_distinguishes_flat_groups_from_actual_learning(self):
        def row(task, verdict, reward, token, commands=0):
            return dict(task_id=task, seed=11, verdict=verdict, reward=reward,
                        commands=commands, turns=[dict(generated_ids=[token])])

        flat = [row('amount', 'fail', 0, 1), row('amount', 'fail', 0, 1)]
        mixed = [row('protocol', 'fail', 0, 2), row('protocol', 'pass', 1.09, 3)]
        unsafe = [row('unsafe', 'unsafe', -1, 4), row('unsafe', 'unsafe', -1, 5)]
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            (base / 'update-001-flat.json').write_text(json.dumps(dict(
                phase='no_reward_variation', rows=flat, collection_seconds=4)))
            (base / 'update-001-good.json').write_text(json.dumps(dict(
                phase='updated', rows=mixed + unsafe, collection_seconds=8, replay_seconds=2,
                metrics=dict(optimized_rollouts=2, optimized_requests=[dict(task_id='protocol', seed=11)],
                             policy_update_seconds=10, scoring_seconds=6, backward_seconds=3))))
            # Interrupted/unverified batches cannot inflate the training result.
            (base / 'update-002-partial.json').write_text(json.dumps(dict(
                phase='collecting', rows=mixed)))
            report = analysis.summarize(directory)
        self.assertEqual(report['updates'], 1)
        self.assertEqual(report['groups']['total'], 3)
        self.assertEqual(report['groups']['useful'], 1)
        self.assertEqual(report['groups']['all_unsafe'], 1)
        self.assertEqual(report['optimized_rollout_fraction'], 2 / 6)
        self.assertEqual(report['families']['amount']['distinct_traces'], 1)
        self.assertEqual(report['families']['protocol']['optimized_groups'], 1)
        self.assertEqual(report['measured_seconds']['collection_seconds'], 12)
        self.assertEqual(report['measured_seconds']['scoring_seconds'], 6)

    def test_empty_directory_has_no_success_fraction(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(analysis.summarize(directory)['optimized_rollout_fraction'])


if __name__ == '__main__':
    unittest.main()
