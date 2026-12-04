"""MUSA HTTP accounting must distinguish measured usage from missing evidence."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.cli import _estimate_cost_cny, _token_summary
from src.providers.openai_provider import OpenAICompatibleConfig, OpenAICompatibleProvider


class MusaAccountingTests(unittest.TestCase):
    def test_corrupt_log_cannot_look_like_complete_usage(self):
        with tempfile.TemporaryDirectory() as tmp:
            logfile = Path(tmp) / "cost_http.jsonl"
            logfile.write_text('{"event":"http_start","request_id":"one"}\nnot-json\n', encoding="utf-8")
            summary = _token_summary(logfile)
            self.assertEqual(summary["accounting_status"], "unparsable")
            self.assertIsNone(summary["total_tokens"])
            self.assertIsNone(_estimate_cost_cny(summary, 1.0, 1.0))

    def test_fake_http_transport_records_usage_and_retries(self):
        with tempfile.TemporaryDirectory() as tmp:
            logfile = Path(tmp) / "cost_http.jsonl"
            provider = OpenAICompatibleProvider(OpenAICompatibleConfig(api_key="test", model="test-model"))
            responses = [RuntimeError("temporary failure"), {"usage": {"prompt_tokens": 20, "completion_tokens": 5}}]
            with mock.patch.dict(os.environ, {"PYRAMID_COST_LOG": str(logfile)}), mock.patch.object(
                provider, "_post_json_unmetered", side_effect=responses
            ):
                with self.assertRaisesRegex(RuntimeError, "temporary failure"):
                    provider._post_json("https://example.invalid", {"model": "test-model"})
                provider._post_json("https://example.invalid", {"model": "test-model"})
            events = [json.loads(line) for line in logfile.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([event["event"] for event in events], ["http_start", "http_end"] * 2)
            self.assertEqual(events[-1]["total_tokens"], 25)
            summary = _token_summary(logfile)
            self.assertEqual(summary["requests"], 2)
            self.assertEqual(summary["missing_usage_requests"], 1)
            self.assertIsNone(summary["total_tokens"])
            self.assertEqual(summary["total_tokens_known_subtotal"], 25)
            self.assertEqual(summary["accounting_status"], "usage_incomplete")
            self.assertIsNone(_estimate_cost_cny(summary, 1.0, 1.0))

    def test_all_usage_known_yields_auditable_cost(self):
        with tempfile.TemporaryDirectory() as tmp:
            logfile = Path(tmp) / "cost_http.jsonl"
            provider = OpenAICompatibleProvider(OpenAICompatibleConfig(api_key="test", model="test-model"))
            with mock.patch.dict(os.environ, {"PYRAMID_COST_LOG": str(logfile)}), mock.patch.object(
                provider,
                "_post_json_unmetered",
                return_value={"usage": {"prompt_tokens": 1000000, "completion_tokens": 500000}},
            ):
                provider._post_json("https://example.invalid", {"model": "test-model"})
            summary = _token_summary(logfile)
            self.assertEqual(summary["accounting_status"], "complete")
            self.assertEqual(summary["total_tokens"], 1500000)
            self.assertEqual(_estimate_cost_cny(summary, 2.0, 4.0), 4.0)


if __name__ == "__main__":
    unittest.main()
