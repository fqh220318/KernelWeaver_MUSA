"""Software checks for validated reroot and missing MCU diagnostics."""

import unittest

from src.demo import build_demo_tasks
from src.evaluation.demo import DemoEvaluator
from src.models import StarkConfig
from src.phases import run_two_phase
from src.providers.mock_provider import MockProvider


class PhaseTwoMusaTests(unittest.TestCase):
    def test_does_not_claim_reroot_when_only_original_root_is_valid(self):
        task = build_demo_tasks()[0]
        config = StarkConfig(max_attempts=2, root_child_limit=1, debug_retry_limit=1,
                             benchmark_loops=1, warmup_loops=0, seed=7)
        phases = run_two_phase(task, config, MockProvider(), DemoEvaluator(),
                               workflow="stark", split_attempts=1)
        self.assertEqual(phases.transition["status"], "skipped_no_new_seed")
        self.assertIsNone(phases.transition["phase2_root"])

    def test_reroots_only_after_validated_phase_one_candidate(self):
        task = build_demo_tasks()[0]
        task.backend = "musa"
        config = StarkConfig(max_attempts=3, root_child_limit=1, debug_retry_limit=1,
                             benchmark_loops=1, warmup_loops=0, seed=7)
        phases = run_two_phase(task, config, MockProvider(), DemoEvaluator(),
                               workflow="stark", split_attempts=2)
        self.assertEqual(phases.transition["status"], "rerooted")
        self.assertTrue(phases.phase1_result.nodes[phases.phase1_result.best_node_id].correct)
        self.assertEqual(phases.result.nodes["root"].code,
                         phases.phase1_result.nodes[phases.phase1_result.best_node_id].code)
        self.assertIsNone(phases.transition["diagnostics_delta"])
        self.assertEqual(phases.transition["diagnostics_status"], "unavailable")

    def test_skips_reroot_when_phase_one_has_no_validated_seed(self):
        task = build_demo_tasks()[0]
        task.backend = "musa"
        task.source_code = task.source_code.replace("result = []", "return [", 1)
        config = StarkConfig(max_attempts=2, root_child_limit=1, debug_retry_limit=1,
                             benchmark_loops=1, warmup_loops=0, seed=7)
        phases = run_two_phase(task, config, MockProvider(), DemoEvaluator(),
                               workflow="stark", split_attempts=1)
        self.assertEqual(phases.transition["status"], "skipped_no_validated_seed")
        self.assertIsNone(phases.transition["phase2_root"])
        self.assertIs(phases.result, phases.phase1_result)


if __name__ == "__main__":
    unittest.main()
