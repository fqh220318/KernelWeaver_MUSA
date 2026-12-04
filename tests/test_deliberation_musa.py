"""Exercise the colleague's deliberation module on the MUSA task shape."""

import json
import unittest
from unittest import mock

from src.deliberation.runner import MultiModelDeliberationRunner
from src.demo import build_demo_tasks
from src.models import AgentContext, NodeSnapshot, SearchNode, StarkConfig
from src.providers.openai_provider import OpenAICompatibleConfig, OpenAICompatibleProvider


class FakeTextProvider:
    def __init__(self, name):
        self.name = name
        self.calls = []

    def generate_text(self, system_prompt, user_payload, temperature, purpose):
        self.calls.append((purpose, user_payload))
        if purpose == "deliberation_propose":
            return json.dumps({"strategies": [{"intent": self.name, "summary": "Use the body anchor",
                                              "target_anchors": ["body"], "score": 4}]})
        return json.dumps({"scores": []})


class MusaDeliberationTests(unittest.TestCase):
    def test_three_proposals_reviews_and_plan_prompt(self):
        task = build_demo_tasks()[0]
        task.backend = "musa"
        names = ("gpt-6-astra", "claude-opus-5", "deepseek-v4-pro")
        providers = {name: FakeTextProvider(name) for name in names}
        runner = MultiModelDeliberationRunner(providers, max_strategies=6, strategies_per_model=1)
        portfolio = runner.run(task, StarkConfig(max_attempts=1))
        self.assertTrue(portfolio.enabled)
        self.assertEqual(len(portfolio.strategies), 3)
        self.assertEqual(len(runner.last_events), 12)
        for provider in providers.values():
            self.assertEqual([purpose for purpose, _ in provider.calls],
                             ["deliberation_propose", "deliberation_review"])

        task.strategy_portfolio = portfolio
        node = SearchNode(node_id="root", parent_id=None, depth=0, code=task.source_code, origin="root")
        snapshot = NodeSnapshot(node_id="root", parent_id=None, depth=0, score=None,
                                status="correct", plan_strategy_name=None, failure_type=None,
                                child_count=0, origin="root", selected_count=0, runtime=None,
                                latest_failure_stage=None)
        context = AgentContext(role="plan", current=snapshot, root=snapshot)
        provider = OpenAICompatibleProvider(OpenAICompatibleConfig(api_key="test"))
        with mock.patch.object(provider, "_chat_json_object", return_value={
            "strategy_name": "test", "strategy_summary": "test", "expected_gain": "test",
            "anchor_edits": [{"anchor_name": "body", "instruction": "test"}],
        }) as chat:
            provider.propose_plan(task, node, context)
        self.assertEqual(len(chat.call_args.kwargs["user_payload"]["strategy_portfolio"]["strategies"]), 3)


if __name__ == "__main__":
    unittest.main()
