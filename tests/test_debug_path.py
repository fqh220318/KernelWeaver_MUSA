"""Exercise the real Plan -> Code failure -> Debug workflow path."""

import unittest

from src.core.workflow import run_stark
from src.demo import build_demo_tasks
from src.evaluation.demo import DemoEvaluator
from src.models import StarkConfig
from src.providers.mock_provider import MockProvider


class DebugPathTests(unittest.TestCase):
    def test_failed_child_is_repaired_with_failure_context(self):
        class TracedProvider(MockProvider):
            def __init__(self):
                super().__init__()
                self.debug_contexts = []

            def debug_code(self, task, node, context):
                self.debug_contexts.append(context)
                return super().debug_code(task, node, context)

        task = build_demo_tasks()[0]
        config = StarkConfig(max_attempts=2, root_child_limit=1, debug_retry_limit=1,
                             benchmark_loops=1, warmup_loops=0, seed=7)
        provider = TracedProvider()
        result = run_stark(task, config, provider, DemoEvaluator())
        self.assertEqual(result.stats["debug_attempts"], 1)
        self.assertEqual(len(provider.debug_contexts), 1)
        self.assertEqual(provider.debug_contexts[0].failure.status, "compile_fail")
        self.assertTrue(provider.debug_contexts[0].failure.failure_log_excerpt)
        debug_nodes = [node for node in result.nodes.values() if node.origin == "debug"]
        self.assertEqual(len(debug_nodes), 1)
        self.assertTrue(debug_nodes[0].correct)
        failed_parent = result.nodes[debug_nodes[0].parent_id]
        self.assertEqual(failed_parent.status, "compile_fail")
        self.assertTrue(failed_parent.logs)


if __name__ == "__main__":
    unittest.main()
