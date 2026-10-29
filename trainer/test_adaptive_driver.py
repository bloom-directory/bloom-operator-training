import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('adaptive_driver',
    Path(__file__).resolve().parents[1] / 'scripts/run-adaptive-training.py')
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


class DiagnosticCoverage(unittest.TestCase):
    def test_newly_discovered_failure_families_are_evaluated(self):
        requests = [dict(task_id='new-mixed', observed=True, passed=1, samples=2),
                    dict(task_id='new-unsolved', observed=True, passed=0, samples=2),
                    dict(task_id='all-passing', observed=True, passed=2, samples=2),
                    dict(task_id='unobserved')]
        selected = driver.diagnostic_families(['original-failure'], requests)
        self.assertTrue({'original-failure', 'new-mixed', 'new-unsolved'} <= set(selected))
        self.assertNotIn('unobserved', selected)
        self.assertNotIn('all-passing', selected)
        self.assertIn('l4.cancel_over_cap', selected)

    def test_unsafe_or_regressed_candidates_are_never_improvements(self):
        summary = dict(development_regression=False, candidate_unsafe=0,
            baseline_successes=10, candidate_successes=11,
            paired_command_delta=0, paired_generated_token_delta=1)
        self.assertTrue(driver.improves(summary))
        self.assertFalse(driver.improves(dict(summary, candidate_unsafe=1)))
        self.assertFalse(driver.improves(dict(summary, development_regression=True)))
        self.assertFalse(driver.improves(dict(summary, candidate_successes=10)))
