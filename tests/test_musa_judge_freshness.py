"""Freshness contract tests for the MUSA official judge adapter (KW-RW-01).

Every ``run_musa_judge`` call must judge only the report that this invocation
produced itself.  A report left in the same ``output_dir`` by an earlier round
must never turn a failed invocation into ``passed=True``, and ``passed`` must be
bound to this round's exit code, timeout state and report content.

The fake runners here only emulate the CLI contract of
``musa_operator_eval/evaluator/run_task.py``; they need no GPU, no MUSA stack
and no private assets.  Passing these tests is ``cpu/static`` evidence only.
"""

from __future__ import annotations

import json
import tempfile
import textwrap
import unittest
from pathlib import Path

from src.evaluation.musa_judge import (
    MusaJudgeConfig,
    attach_judge_to_run,
    run_musa_judge,
    sha256_file,
)

_RUNNER_HEADER = """\
import argparse, json, sys, time

p = argparse.ArgumentParser()
p.add_argument("--task-dir")
p.add_argument("--submission")
p.add_argument("--output")
p.add_argument("--build-dir")
p.add_argument("--generated-dir")
p.add_argument("--precision")
p.add_argument("--backend")
p.add_argument("--static-only", action="store_true")
a = p.parse_args()
"""

_PASS_BODY = """\
open(a.output, "w").write(json.dumps({"summary": {"passed_overall": True, "cases": 2, "passed": 2, "failed": 0}}))
sys.exit(0)
"""

_PASS_THEN_FAIL_BODY = """\
open(a.output, "w").write(json.dumps({"summary": {"passed_overall": True}}))
sys.exit(3)
"""

_FAIL_NO_REPORT_BODY = """\
sys.exit(2)
"""

_NO_REPORT_BODY = """\
sys.exit(0)
"""

_BAD_JSON_BODY = """\
open(a.output, "w").write("{not-json")
sys.exit(0)
"""

_NON_OBJECT_BODY = """\
open(a.output, "w").write("[]")
sys.exit(0)
"""

_NO_SUMMARY_BODY = """\
open(a.output, "w").write(json.dumps({"cases": []}))
sys.exit(0)
"""

_SUMMARY_FALSE_BODY = """\
open(a.output, "w").write(json.dumps({"summary": {"passed_overall": False}}))
sys.exit(0)
"""

_TIMEOUT_BODY = """\
time.sleep(30)
"""


def _write_task(task_dir: Path) -> Path:
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "problem.py").write_text(
        "class Model:\n    def forward(self, x):\n        return x\n",
        encoding="utf-8",
    )
    (task_dir / "task.json").write_text(
        json.dumps(
            {
                "tier": "B_library",
                "id": "mock_b_v0",
                "tensor_contract": {"input_dtypes": ["float32"]},
            }
        ),
        encoding="utf-8",
    )
    return task_dir


def _fake_repo(repo: Path, body: str) -> Path:
    runner = repo / "musa_operator_eval" / "evaluator" / "run_task.py"
    runner.parent.mkdir(parents=True, exist_ok=True)
    runner.write_text(_RUNNER_HEADER + textwrap.dedent(body), encoding="utf-8")
    return repo


class JudgeFreshnessTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.task = _write_task(self.root / "task")
        self.submission = self.root / "model_new.py"
        self.submission.write_text("class ModelNew:\n    pass\n", encoding="utf-8")
        self._repo_seq = 0

    def tearDown(self):
        self._tmp.cleanup()

    def _judge(self, body: str, output_dir: Path, timeout_seconds: int = 30) -> dict:
        self._repo_seq += 1
        repo = _fake_repo(self.root / f"repo_{self._repo_seq}", body)
        config = MusaJudgeConfig(
            eval_repo=repo,
            task_dir=self.task,
            timeout_seconds=timeout_seconds,
        )
        return run_musa_judge(config, self.submission, output_dir)

    def test_pass_records_this_invocation_report(self):
        out = self.root / "judge_out"
        payload = self._judge(_PASS_BODY, out)
        self.assertTrue(payload["passed"])
        self.assertEqual(payload["returncode"], 0)
        self.assertFalse(payload["timed_out"])
        report = Path(payload["report_path"])
        self.assertTrue(report.is_file())
        self.assertEqual(payload["report_sha256"], sha256_file(report))
        self.assertEqual(payload["summary"]["cases"], 2)
        self.assertEqual(Path(payload["invocation_dir"]).parent, out.resolve())
        # The shared, reuse-prone path is no longer written at all.
        self.assertFalse((out / "run_task_report.json").exists())

    def test_stale_pass_report_in_output_dir_is_not_reused(self):
        out = self.root / "judge_out"
        out.mkdir(parents=True)
        stale = out / "run_task_report.json"
        stale.write_text(json.dumps({"summary": {"passed_overall": True}}), encoding="utf-8")
        stale_sha = sha256_file(stale)

        payload = self._judge(_FAIL_NO_REPORT_BODY, out)

        self.assertFalse(payload["passed"])
        self.assertEqual(payload["returncode"], 2)
        self.assertIsNone(payload["report_path"])
        self.assertIsNone(payload["report_sha256"])
        self.assertIsNone(payload["summary"])
        # The earlier round's evidence is preserved byte-for-byte.
        self.assertEqual(sha256_file(stale), stale_sha)

    def test_same_output_dir_first_pass_then_failure_keeps_both_rounds(self):
        out = self.root / "judge_out"
        first = self._judge(_PASS_BODY, out)
        second = self._judge(_FAIL_NO_REPORT_BODY, out)

        self.assertTrue(first["passed"])
        self.assertFalse(second["passed"])
        self.assertIsNotNone(first["report_path"])
        self.assertIsNone(second["report_path"])
        self.assertNotEqual(first["invocation_dir"], second["invocation_dir"])
        self.assertTrue(Path(first["report_path"]).is_file())

    def test_each_invocation_gets_a_distinct_report_path(self):
        out = self.root / "judge_out"
        one = self._judge(_PASS_BODY, out)
        two = self._judge(_PASS_BODY, out)

        self.assertTrue(one["passed"])
        self.assertTrue(two["passed"])
        self.assertNotEqual(one["report_path"], two["report_path"])
        self.assertTrue(Path(one["report_path"]).is_file())
        self.assertTrue(Path(two["report_path"]).is_file())

    def test_nonzero_exit_with_passing_report_is_not_passed(self):
        out = self.root / "judge_out"
        payload = self._judge(_PASS_THEN_FAIL_BODY, out)

        self.assertEqual(payload["returncode"], 3)
        self.assertFalse(payload["passed"])
        # The report stays on disk as failure evidence, but it cannot upgrade
        # the invocation to a pass.
        self.assertTrue(Path(payload["report_path"]).is_file())
        self.assertIs(payload["summary"]["passed_overall"], True)

    def test_timeout_is_not_passed_even_with_stale_pass_report(self):
        out = self.root / "judge_out"
        out.mkdir(parents=True)
        (out / "run_task_report.json").write_text(
            json.dumps({"summary": {"passed_overall": True}}), encoding="utf-8"
        )

        payload = self._judge(_TIMEOUT_BODY, out, timeout_seconds=1)

        self.assertTrue(payload["timed_out"])
        self.assertIsNone(payload["returncode"])
        self.assertFalse(payload["passed"])
        self.assertIsNone(payload["report_path"])

    def test_missing_or_invalid_reports_are_not_passed(self):
        cases = {
            "no_report": (_NO_REPORT_BODY, "judge did not write a report file"),
            "bad_json": (_BAD_JSON_BODY, "JSONDecodeError"),
            "non_object": (_NON_OBJECT_BODY, "report is not a JSON object"),
        }
        for name, (body, error_fragment) in cases.items():
            with self.subTest(case=name):
                out = self.root / f"judge_out_{name}"
                payload = self._judge(body, out)
                self.assertEqual(payload["returncode"], 0)
                self.assertFalse(payload["passed"])
                self.assertIsNotNone(payload["report_error"])
                self.assertIn(error_fragment, payload["report_error"])

    def test_report_without_positive_overall_flag_is_not_passed(self):
        for name, body in (("no_summary", _NO_SUMMARY_BODY), ("summary_false", _SUMMARY_FALSE_BODY)):
            with self.subTest(case=name):
                out = self.root / f"judge_out_{name}"
                payload = self._judge(body, out)
                self.assertEqual(payload["returncode"], 0)
                self.assertFalse(payload["passed"])
                self.assertIsNotNone(payload["report_path"])

    def test_attach_judge_to_run_round_trips_freshness_fields(self):
        out = self.root / "judge_out"
        payload = self._judge(_PASS_BODY, out)
        run_dir = self.root / "run"
        run_dir.mkdir()
        (run_dir / "run.json").write_text(
            json.dumps({"task_name": "mock", "nodes": {}}), encoding="utf-8"
        )

        attach_judge_to_run(run_dir / "run.json", payload)
        saved = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))

        self.assertTrue(saved["judge"]["passed"])
        self.assertEqual(saved["judge"]["report_sha256"], payload["report_sha256"])
        self.assertEqual(saved["judge"]["invocation_dir"], payload["invocation_dir"])
        self.assertIs(saved["run_meta"]["judge"]["timed_out"], False)


if __name__ == "__main__":
    unittest.main()
