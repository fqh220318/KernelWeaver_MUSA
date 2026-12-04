"""Static/cpu tests for the KW-KBM-04 KB-MUSA single-task workflow.

The tests drive the real KernelWeaver ``run_workflow`` with a deterministic
fake provider and inject a scripted fake judge into ``KbMusaEvaluator``.  No
real KB runner, official CLI subprocess, torch, torch_musa, MUSA worker, GPU
or model API is invoked; the real-checkout path is covered by the CLI tests.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from src.core.workflow import run_workflow
from src.evaluation.kb_musa_judge import (
    PRIMARY_REFERENCE,
    KbMusaJudgeError,
    KbMusaJudgeResult,
)
from src.evaluation.kb_musa_source import KbMusaSourceInventory, KbMusaSourceTask
from src.evaluation.kb_musa_workflow import (
    KB_MUSA_JUDGE_SETTINGS_PROFILES,
    KbMusaBinding,
    KbMusaEvaluator,
    KbMusaExternalDeviceBinding,
    KbMusaWorkflowError,
    build_kb_musa_direct_result,
    build_kb_musa_run_meta,
    load_external_device_binding,
    load_kb_musa_judge_attempts,
    resolve_kb_musa_judge_settings,
)
from src.io import load_run, save_run
from src.models import StarkConfig, TaskSpec
from src.utils import apply_anchor_edit

ROOT = Path(__file__).resolve().parents[1]
FAKE_KB_COMMIT = "a" * 40
FAKE_RUNNER_SHA = "b" * 64
FAKE_IMPL_SHA = "c" * 64

FAKE_SCAFFOLD = '''"""Synthetic KB-MUSA contract scaffold used only by workflow tests."""

import torch
import torch.nn as nn

# <<<IMPROVE:imports>>>
# <<<END_IMPROVE>>>

# <<<IMPROVE:musa_cpp>>>
MUSA_CPP_SRC = r"""
#include <torch/extension.h>
torch::Tensor kb_musa_l1_p19_forward(torch::Tensor arg0);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("kb_musa_l1_p19_forward", &kb_musa_l1_p19_forward, "fake");
}
"""
# <<<END_IMPROVE>>>

# <<<IMPROVE:musa_device>>>
MUSA_DEVICE_SRC = r"""
#include <torch/extension.h>
torch::Tensor kb_musa_l1_p19_forward(torch::Tensor arg0) {
    return arg0;
}
"""
# <<<END_IMPROVE>>>

# <<<IMPROVE:musa_functions>>>
MUSA_FUNCTIONS = ["kb_musa_l1_p19_forward"]
# <<<END_IMPROVE>>>

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        # <<<IMPROVE:init_body>>>
        # <<<END_IMPROVE>>>

    def forward(self, x):
        # <<<IMPROVE:forward_body>>>
        return MUSA_EXTENSION.kb_musa_l1_p19_forward(x)
        # <<<END_IMPROVE>>>
'''

_PASS = {"passed": True}
_FAIL_COMPILE = {
    "passed": False,
    "compile_ok": False,
    "failure_stage": "compile",
    "official_failure_stage": "static",
    "failure_type": "fake_compile_failure",
    "message": "compilation error: fake static failure for repair feedback",
}


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _candidate_text_sha(path: Path) -> str:
    return _sha256_bytes(path.read_text(encoding="utf-8").encode("utf-8"))


def _entry(inventory, level: int, problem_id: int):
    return next(
        task
        for task in inventory.tasks
        if task.level == level and task.problem_id == problem_id
    )


def _task_spec(source: Path) -> TaskSpec:
    return TaskSpec(
        name="kb-musa-fake-l1-p19",
        description="synthetic KW-KBM-04 workflow task",
        source_code=FAKE_SCAFFOLD,
        reference_code=FAKE_SCAFFOLD,
        function_name="forward",
        reference_function_name="forward",
        test_cases=[],
        benchmark_cases=[],
        tags=["kb_musa"],
        benchmark_family="kb_musa",
        entry_kind="callable",
        level=1,
        problem_id=19,
        backend="musa",
        source_origin=str(source),
    )


def _make_binding(base: Path) -> KbMusaBinding:
    kb_root = (base / "kb").resolve()
    (kb_root / "scripts").mkdir(parents=True)
    (kb_root / "src" / "kernelbench").mkdir(parents=True)
    (kb_root / "docs").mkdir(parents=True)
    (kb_root / "KernelBench" / "level1").mkdir(parents=True)
    source = kb_root / "KernelBench" / "level1" / "19_fake.py"
    source.write_text('"""Fake KB-MUSA source used only by workflow tests."""\n', encoding="utf-8")
    runner = kb_root / "scripts" / "evaluate_musa_candidate.py"
    runner.write_text('"""Fake official runner, never executed."""\n', encoding="utf-8")
    implementation = kb_root / "src" / "kernelbench" / "candidate_eval.py"
    implementation.write_text('"""Fake candidate_eval implementation, never imported."""\n', encoding="utf-8")
    task_manifest = kb_root / "docs" / "task_manifest.json"
    task_manifest.write_text('{"tasks": []}\n', encoding="utf-8")
    audit = (base / "audit.json").resolve()
    audit.write_text('{"complete": true, "results": []}\n', encoding="utf-8")

    entry = KbMusaSourceTask(
        level=1,
        problem_id=19,
        source_path=source.resolve(),
        source_sha256=_sha256_file(source),
        audit_status="supported",
        eligible=True,
    )
    inventory = KbMusaSourceInventory(
        kb_root=kb_root,
        kb_commit=FAKE_KB_COMMIT,
        task_manifest_path=task_manifest.resolve(),
        task_manifest_sha256=_sha256_file(task_manifest),
        audit_manifest_path=audit,
        audit_manifest_sha256=_sha256_file(audit),
        tasks=(entry,),
        eligible_tasks=(entry,),
        excluded_tasks=(),
    )
    return KbMusaBinding(
        inventory=inventory,
        task=_task_spec(source),
        level=1,
        problem_id=19,
        output_root=(base / "run").resolve(),
        cache_root=(base / "cache").resolve(),
        python_executable=Path(sys.executable).resolve(),
        timeout_seconds=30.0,
        compile_timeout_seconds=10.0,
        worker_timeout_seconds=5.0,
        runner_path=runner.resolve(),
        runner_sha256=FAKE_RUNNER_SHA,
        candidate_eval_path=implementation.resolve(),
        candidate_eval_sha256=FAKE_IMPL_SHA,
        input_trials=2,
        warmup=2,
        repeats=5,
        max_jobs=2,
        seed=0,
        atol=0.001,
        rtol=0.001,
        boundary_cases=False,
        settings_profile="official_default",
    )


def _make_judge_result(config, outcome: dict, index: int) -> KbMusaJudgeResult:
    passed = bool(outcome.get("passed"))
    entry = _entry(config.inventory, config.level, config.problem_id)
    output_root = Path(config.output_root)
    invocation = output_root / f"invocation-fake-{index:04d}"
    if invocation.exists():
        raise AssertionError(f"fake judge invocation path already exists: {invocation}")
    invocation.mkdir(parents=True)
    payload = {
        "status": "correct" if passed else "failed",
        "failure_stage": None if passed else outcome.get("official_failure_stage"),
        "failure_type": None if passed else outcome.get("failure_type"),
        "candidate_sha256": _candidate_text_sha(Path(config.candidate_path)),
    }
    requested_settings = {
        "input_trials": config.input_trials,
        "warmup": config.warmup,
        "repeats": config.repeats,
        "max_jobs": config.max_jobs,
        "seed": config.seed,
        "atol": config.atol,
        "rtol": config.rtol,
        "boundary_cases": config.boundary_cases,
        "compile_timeout": config.compile_timeout_seconds,
        "worker_timeout": config.worker_timeout_seconds,
    }
    if passed:
        payload["settings"] = requested_settings
    result_path = invocation / "result.json"
    result_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report_sha = _sha256_file(result_path)
    if passed:
        reference_median = 2.5
        candidate_median = 1.25
        speedup = 2.0
        custom_op_count = {"kb_musa_l1_p19_forward": 4}
        official_runtime = {"python": "test", "torch": "fake", "timing_method": "musa_event"}
        failure_stage = "none"
        failure_type = None
        compile_ok = True
        returncode = 0
        official_status = "correct"
        official_failure_stage = None
        official_failure_type = None
        official_failure_message = None
    else:
        reference_median = None
        candidate_median = None
        speedup = None
        custom_op_count = None
        official_runtime = None
        failure_stage = str(outcome.get("failure_stage", "compile"))
        failure_type = str(outcome.get("failure_type", "fake_failure"))
        compile_ok = bool(outcome.get("compile_ok", False))
        returncode = 1
        official_status = "failed"
        official_failure_stage = outcome.get("official_failure_stage")
        official_failure_type = outcome.get("failure_type")
        official_failure_message = outcome.get("message")
    return KbMusaJudgeResult(
        passed=passed,
        compile_ok=compile_ok,
        failure_stage=failure_stage,
        failure_type=failure_type,
        contract_errors=(),
        official_status=official_status,
        official_failure_stage=official_failure_stage,
        official_failure_type=official_failure_type,
        official_failure_message=official_failure_message,
        level=config.level,
        problem_id=config.problem_id,
        kb_root=Path(config.inventory.kb_root),
        kb_commit=config.inventory.kb_commit,
        task_manifest_path=Path(config.inventory.task_manifest_path),
        task_manifest_sha256=config.inventory.task_manifest_sha256,
        audit_manifest_path=Path(config.inventory.audit_manifest_path),
        audit_manifest_sha256=config.inventory.audit_manifest_sha256,
        runner_path=Path(config.inventory.kb_root) / "scripts" / "evaluate_musa_candidate.py",
        runner_sha256=config.expected_runner_sha256,
        candidate_eval_path=Path(config.inventory.kb_root) / "src" / "kernelbench" / "candidate_eval.py",
        candidate_eval_sha256=config.expected_candidate_eval_sha256,
        source_path=Path(entry.source_path),
        source_sha256=entry.source_sha256,
        candidate_path=Path(config.candidate_path),
        candidate_sha256=_candidate_text_sha(Path(config.candidate_path)),
        output_root=output_root,
        cache_root=Path(config.cache_root),
        invocation_dir=invocation,
        result_path=result_path,
        command=(str(config.python_executable), "-B", "fake-runner"),
        cwd=Path(config.inventory.kb_root),
        child_pythonpath=str(Path(config.inventory.kb_root) / "src"),
        timeout_seconds=config.timeout_seconds,
        compile_timeout_seconds=config.compile_timeout_seconds,
        worker_timeout_seconds=config.worker_timeout_seconds,
        requested_settings=requested_settings,
        official_settings=dict(requested_settings) if passed else None,
        settings_verified=passed,
        boundary_cases_reported=requested_settings["boundary_cases"] if passed else None,
        returncode=returncode,
        timed_out=False,
        duration_seconds=0.01,
        report_sha256=report_sha,
        stdout_tail="fake-stdout",
        stderr_tail="",
        official_result=payload,
        official_runtime=official_runtime,
        reference_median_event_ms=reference_median,
        candidate_median_event_ms=candidate_median,
        speedup=speedup,
        custom_op_call_count=custom_op_count,
    )


class _ScriptedJudge:
    def __init__(self, outcomes: list[dict]) -> None:
        self.outcomes = list(outcomes)
        self.calls = []
        self.candidate_texts = []
        self.invocation_dirs = []

    def __call__(self, config):
        index = len(self.calls)
        self.calls.append(config)
        self.candidate_texts.append(
            Path(config.candidate_path).read_text(encoding="utf-8")
        )
        outcome = self.outcomes[min(index, len(self.outcomes) - 1)]
        result = _make_judge_result(config, outcome, index)
        self.invocation_dirs.append(Path(result.invocation_dir))
        return result


class _ScriptedKbProvider:
    name = "fake-kb-provider"

    def __init__(self) -> None:
        self.plan_calls = 0
        self.code_calls = 0
        self.debug_calls = 0
        self.failure_contexts = []
        self.codes = []

    def _record_context(self, context) -> None:
        failure = getattr(context, "failure", None)
        self.failure_contexts.append(
            None
            if failure is None
            else {
                "stage": failure.latest_failure_stage,
                "failure_type": failure.failure_type,
                "logs": [failure.failure_log_excerpt]
                if failure.failure_log_excerpt
                else [],
            }
        )

    @staticmethod
    def _proposal():
        from src.models import AnchorEdit, PlanProposal

        return PlanProposal(
            strategy_name="kb_fake_plan",
            strategy_summary="Edit the KB-MUSA forward anchor.",
            anchor_edits=[
                AnchorEdit(
                    anchor_name="forward_body",
                    instruction="Return the official extension call.",
                    operation="replace",
                )
            ],
            expected_gain="Exercise the KB-MUSA anchor workflow.",
            risk_notes="Fake body; the fake judge decides the outcome.",
        )

    def propose_plan(self, task, node, context):
        self.plan_calls += 1
        self._record_context(context)
        if task.benchmark_family != "kb_musa":
            raise AssertionError("the provider must receive the KB-MUSA TaskSpec")
        if task.level != 1 or task.problem_id != 19:
            raise AssertionError("the provider must receive L1/P19")
        return self._proposal()

    def generate_code(self, task, node, proposal, context):
        self.code_calls += 1
        self._record_context(context)
        body = (
            f"# generated attempt {self.code_calls}\n"
            "return MUSA_EXTENSION.kb_musa_l1_p19_forward(x)"
        )
        code = apply_anchor_edit(node.code, "forward_body", body)
        self.codes.append(code)
        return code

    def debug_code(self, task, node, context):
        self.debug_calls += 1
        self._record_context(context)
        body = (
            f"# repaired attempt {self.debug_calls}\n"
            "return MUSA_EXTENSION.kb_musa_l1_p19_forward(x)"
        )
        code = apply_anchor_edit(node.code, "forward_body", body)
        self.codes.append(code)
        return code

    def close(self) -> None:
        return None


def _run_meta(binding, result, evaluator, config, *, direct: bool = False) -> dict:
    return build_kb_musa_run_meta(
        binding=binding,
        result=result,
        config=config,
        evaluator=evaluator,
        workflow=result.workflow,
        direct_candidate=direct,
        provider_info={
            "providers": [],
            "models": [],
            "model": None,
            "provider_name": None,
            "agent_provider_profile": None,
        },
        tokens={"requests": 0},
        cost_cny=0.0,
        started_at="2026-12-02T00:00:00+00:00",
        finished_at="2026-12-02T00:00:01+00:00",
        wall_clock_seconds=1.0,
        argv=["run-kb-musa"],
        candidate_input=None,
        host={
            "hostname": "test-host",
            "platform": "test-platform",
            "python": "3.10",
            "framework_commit": "d" * 40,
            "framework_dirty": False,
        },
    )


class WorkflowRepairTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory(prefix="kw_kbm04_workflow_")
        self.addCleanup(self._temp.cleanup)
        self.base = Path(self._temp.name)
        self.binding = _make_binding(self.base)
        self.config = StarkConfig(max_attempts=2, seed=7)

    def test_real_workflow_repairs_after_a_failed_attempt(self) -> None:
        judge = _ScriptedJudge([_FAIL_COMPILE, _FAIL_COMPILE, _PASS])
        provider = _ScriptedKbProvider()
        evaluator = KbMusaEvaluator(self.binding, judge_runner=judge)
        with mock.patch(
            "src.evaluation.kb_musa_judge.run_kb_musa_judge",
            side_effect=AssertionError("the real KW-KBM-03 adapter must not be invoked"),
        ):
            result = run_workflow(
                self.binding.task, self.config, provider, evaluator, workflow="stark"
            )

        self.assertEqual(result.workflow, "stark")
        self.assertEqual(len(judge.calls), 3)
        self.assertEqual(provider.plan_calls, 1)
        self.assertEqual(provider.code_calls, 1)
        self.assertEqual(provider.debug_calls, 1)

        best = result.nodes[result.best_node_id]
        self.assertTrue(best.correct)
        self.assertEqual(best.node_status, "correct")
        self.assertIsNone(best.latest_failure_stage)
        # Fake official report is 1.25 ms / 2.5 ms; SearchNode keeps seconds.
        self.assertEqual(best.runtime, 0.00125)
        self.assertEqual(best.score, 0.00125)
        self.assertEqual(best.reference_runtime, 0.0025)
        self.assertEqual(best.speedup, 2.0)
        self.assertEqual(best.primary_reference, PRIMARY_REFERENCE)
        self.assertEqual(best.reference_runtimes, {PRIMARY_REFERENCE: 0.0025})
        self.assertEqual(best.speedups, {PRIMARY_REFERENCE: 2.0})
        self.assertEqual(result.leaderboard, [result.best_node_id])

        records = load_kb_musa_judge_attempts(self.binding.output_root)
        self.assertEqual([record["attempt"] for record in records], [1, 2, 3])
        self.assertEqual(records, list(evaluator.attempts))
        self.assertEqual(len({record["candidate_path"] for record in records}), 3)
        self.assertEqual(
            len({record["judge"]["invocation_dir"] for record in records}), 3
        )
        for record, candidate_text in zip(records, judge.candidate_texts):
            candidate_path = Path(record["candidate_path"])
            self.assertTrue(candidate_path.is_file())
            self.assertEqual(candidate_path.read_text(encoding="utf-8"), candidate_text)
            self.assertEqual(
                record["candidate_sha256"],
                _sha256_bytes(candidate_text.encode("utf-8")),
            )
            self.assertEqual(
                record["judge"]["candidate_sha256"], record["candidate_sha256"]
            )
            result_path = Path(record["judge"]["result_path"])
            self.assertTrue(result_path.is_file())
            self.assertEqual(
                record["judge"]["report_sha256"], _sha256_file(result_path)
            )
            self.assertTrue(Path(record["judge"]["invocation_dir"]).is_dir())
            self.assertEqual(record["binding"]["kb_commit"], FAKE_KB_COMMIT)
            self.assertEqual(record["binding"]["runner_sha256"], FAKE_RUNNER_SHA)
            self.assertEqual(
                record["binding"]["candidate_eval_sha256"], FAKE_IMPL_SHA
            )

        self.assertFalse(records[0]["judge"]["passed"])
        self.assertTrue(records[-1]["judge"]["passed"])
        self.assertEqual(records[0]["judge"]["failure_stage"], "compile")
        self.assertEqual(records[0]["judge"]["failure_type"], "fake_compile_failure")
        self.assertTrue(records[0]["evaluation"]["score_is_infinite"])
        self.assertFalse(records[0]["evaluation"]["correct"])
        self.assertTrue(records[2]["evaluation"]["correct"])
        passed = records[2]["evaluation"]
        self.assertEqual(passed["runtime"], 0.00125)
        self.assertEqual(passed["score"], 0.00125)
        self.assertEqual(passed["reference_runtime"], 0.0025)
        self.assertEqual(
            passed["reference_runtimes"], {PRIMARY_REFERENCE: 0.0025}
        )
        self.assertEqual(passed["speedup"], 2.0)
        # The judge provenance record keeps the official millisecond values.
        self.assertEqual(records[2]["judge"]["candidate_median_event_ms"], 1.25)
        self.assertEqual(records[2]["judge"]["reference_median_event_ms"], 2.5)
        self.assertEqual(records[2]["judge"]["speedup"], 2.0)
        # The failure record keeps the fail-closed semantics.
        self.assertIsNone(records[0]["evaluation"]["runtime"])
        self.assertIsNone(records[0]["evaluation"]["reference_runtime"])
        self.assertTrue(
            any(
                item is not None
                and item["stage"] == "compile"
                and item["failure_type"] == "fake_compile_failure"
                and any("compilation error" in line for line in item["logs"])
                for item in provider.failure_contexts
            ),
            "the failed judge stage/type/logs must reach the repair feedback",
        )

    def test_all_failure_run_keeps_infinite_score_and_real_candidate(self) -> None:
        judge = _ScriptedJudge([_FAIL_COMPILE])
        evaluator = KbMusaEvaluator(self.binding, judge_runner=judge)
        result = run_workflow(
            self.binding.task,
            self.config,
            _ScriptedKbProvider(),
            evaluator,
            workflow="stark",
        )
        self.assertEqual(result.leaderboard, [])
        self.assertNotEqual(result.best_node_id, "root")
        best = result.nodes[result.best_node_id]
        self.assertFalse(best.correct)
        self.assertEqual(best.score, float("inf"))
        self.assertIsNone(best.speedup)
        self.assertEqual(best.reference_runtimes, {})
        self.assertEqual(result.stats["submission_reason"], "best_parseable_failure")
        records = load_kb_musa_judge_attempts(self.binding.output_root)
        self.assertEqual(len(records), 3)
        self.assertTrue(all(record["judge"]["passed"] is False for record in records))
        self.assertTrue(
            all(record["evaluation"]["score_is_infinite"] for record in records)
        )

    def test_run_json_persists_infinite_score_and_provenance(self) -> None:
        judge = _ScriptedJudge([_FAIL_COMPILE])
        evaluator = KbMusaEvaluator(self.binding, judge_runner=judge)
        result = run_workflow(
            self.binding.task,
            self.config,
            _ScriptedKbProvider(),
            evaluator,
            workflow="stark",
        )
        meta = _run_meta(self.binding, result, evaluator, self.config)
        run_path = save_run(result, self.binding.output_root, run_meta=meta)
        payload = json.loads(run_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["benchmark_family"], "kb_musa")
        self.assertEqual(payload["level"], 1)
        self.assertEqual(payload["problem_id"], 19)
        self.assertFalse(payload["submitted_is_root"])
        best_payload = payload["nodes"][payload["best_node_id"]]
        self.assertIsNone(best_payload["score"])
        self.assertIsNone(best_payload["speedup"])
        loaded = load_run(run_path)
        self.assertEqual(loaded.nodes[loaded.best_node_id].score, float("inf"))
        self.assertTrue((self.binding.output_root / "best_code.py").is_file())
        self.assertEqual(
            (self.binding.output_root / "best_code.py").read_text(encoding="utf-8"),
            loaded.nodes[loaded.best_node_id].code,
        )
        self.assertEqual(payload["run_meta"]["benchmark_family"], "kb_musa")
        self.assertEqual(payload["run_meta"]["level"], 1)
        self.assertEqual(payload["run_meta"]["problem_id"], 19)
        self.assertEqual(payload["run_meta"]["kb_commit"], FAKE_KB_COMMIT)
        self.assertEqual(
            payload["run_meta"]["audit_manifest_sha256"],
            self.binding.inventory.audit_manifest_sha256,
        )
        self.assertEqual(
            payload["run_meta"]["source_sha256"],
            self.binding.inventory.tasks[0].source_sha256,
        )
        self.assertEqual(payload["run_meta"]["runner_sha256"], FAKE_RUNNER_SHA)
        self.assertEqual(payload["run_meta"]["candidate_eval_sha256"], FAKE_IMPL_SHA)
        self.assertEqual(payload["run_meta"]["evidence"]["hardware"], "hardware_pending")
        self.assertEqual(
            payload["run_meta"]["evidence"]["device_identity"], "not_recorded"
        )
        self.assertEqual(payload["run_meta"]["judge_transport"], "test_injected")
        self.assertIsNone(payload["run_meta"]["external_device_binding"])
        requested = payload["run_meta"]["requested_settings"]
        self.assertEqual(requested["profile"], "official_default")
        self.assertEqual(requested["input_trials"], 2)
        self.assertEqual(requested["warmup"], 2)
        self.assertEqual(requested["repeats"], 5)
        self.assertEqual(requested["max_jobs"], 2)
        self.assertEqual(requested["seed"], 0)
        self.assertEqual(requested["atol"], 0.001)
        self.assertEqual(requested["rtol"], 0.001)
        self.assertFalse(requested["boundary_cases"])
        self.assertTrue(payload["run_meta"]["hardware_pending"])
        self.assertFalse(
            payload["run_meta"]["isolation"]["old_77_package_evaluator_used"]
        )
        self.assertEqual(payload["run_meta"]["attempts"]["count"], 3)
        self.assertTrue(Path(payload["run_meta"]["attempts"]["path"]).is_file())
        self.assertEqual(
            payload["run_meta"]["attempts"]["sha256"], evaluator.attempts_sha256()
        )
        self.assertEqual(len(payload["run_meta"]["attempts"]["records"]), 3)
        for record in payload["run_meta"]["attempts"]["records"]:
            self.assertEqual(record["judge_transport"], "test_injected")
            self.assertEqual(record["requested_settings"]["input_trials"], 2)
            self.assertTrue(record["command"])
            if record["passed"]:
                self.assertEqual(record["official_settings"]["repeats"], 5)
                self.assertTrue(record["settings_verified"])
                self.assertEqual(record["official_runtime"]["timing_method"], "musa_event")


class DirectEvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory(prefix="kw_kbm04_direct_")
        self.addCleanup(self._temp.cleanup)
        self.base = Path(self._temp.name)

    def test_direct_success_uses_official_event_scale(self) -> None:
        binding = _make_binding(self.base)
        judge = _ScriptedJudge([_PASS])
        evaluator = KbMusaEvaluator(binding, judge_runner=judge)
        config = StarkConfig(max_attempts=1)
        code = "# direct success candidate\n"
        evaluation = evaluator.evaluate(binding.task, code, config)
        result = build_kb_musa_direct_result(binding.task, config, code, evaluation)
        self.assertEqual(result.workflow, "kb-musa-direct")
        self.assertEqual(result.leaderboard, ["root"])
        node = result.nodes["root"]
        self.assertTrue(node.correct)
        # Direct evaluation goes through the same ms -> s adapter boundary.
        self.assertEqual(node.runtime, 0.00125)
        self.assertEqual(node.score, 0.00125)
        self.assertEqual(node.reference_runtime, 0.0025)
        self.assertEqual(node.speedup, 2.0)
        self.assertEqual(node.primary_reference, PRIMARY_REFERENCE)
        self.assertEqual(node.reference_runtimes, {PRIMARY_REFERENCE: 0.0025})
        records = load_kb_musa_judge_attempts(binding.output_root)
        self.assertEqual(len(records), 1)
        candidate_path = Path(records[0]["candidate_path"])
        self.assertEqual(candidate_path.read_text(encoding="utf-8"), code)
        self.assertEqual(
            records[0]["candidate_sha256"], _sha256_bytes(code.encode("utf-8"))
        )
        self.assertTrue(records[0]["judge"]["passed"])
        self.assertEqual(judge.candidate_texts, [code])

    def test_direct_failure_keeps_candidate_and_official_feedback(self) -> None:
        binding = _make_binding(self.base)
        judge = _ScriptedJudge([_FAIL_COMPILE])
        evaluator = KbMusaEvaluator(binding, judge_runner=judge)
        config = StarkConfig(max_attempts=1)
        code = "# direct failure candidate\n"
        evaluation = evaluator.evaluate(binding.task, code, config)
        self.assertTrue(evaluation.is_failure)
        self.assertFalse(evaluation.correct)
        self.assertFalse(evaluation.compile_ok)
        self.assertEqual(evaluation.score, float("inf"))
        self.assertIsNone(evaluation.speedup)
        self.assertEqual(evaluation.failure_stage, "compile")
        self.assertEqual(evaluation.failure_type, "fake_compile_failure")
        self.assertIn("kb_musa_official_failure_type", "\n".join(evaluation.logs))
        result = build_kb_musa_direct_result(binding.task, config, code, evaluation)
        self.assertEqual(result.leaderboard, [])
        self.assertEqual(result.nodes["root"].score, float("inf"))
        records = load_kb_musa_judge_attempts(binding.output_root)
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertFalse(record["judge"]["passed"])
        self.assertEqual(
            record["judge"]["official_failure_type"], "fake_compile_failure"
        )
        self.assertTrue(Path(record["candidate_path"]).is_file())
        self.assertTrue(Path(record["judge"]["result_path"]).is_file())
        self.assertTrue(record["evaluation"]["score_is_infinite"])

    def test_direct_candidate_path_is_utf8_and_exact(self) -> None:
        binding = _make_binding(self.base)
        judge = _ScriptedJudge([_PASS])
        evaluator = KbMusaEvaluator(binding, judge_runner=judge)
        code = "# -*- coding: utf-8 -*-\n# non-ascii: café\n"
        evaluator.evaluate(binding.task, code, StarkConfig(max_attempts=1))
        record = load_kb_musa_judge_attempts(binding.output_root)[0]
        self.assertEqual(
            Path(record["candidate_path"]).read_bytes(), code.encode("utf-8")
        )
        self.assertEqual(
            record["candidate_sha256"], _sha256_bytes(code.encode("utf-8"))
        )
        self.assertEqual(judge.candidate_texts, [code])


    def test_crlf_candidate_matches_official_text_hash(self) -> None:
        binding = _make_binding(self.base)
        judge = _ScriptedJudge([_PASS])
        evaluator = KbMusaEvaluator(binding, judge_runner=judge)
        code = "# first\r\n# second\r\n"
        evaluation = evaluator.evaluate(
            binding.task, code, StarkConfig(max_attempts=1)
        )
        self.assertTrue(evaluation.correct)
        record = load_kb_musa_judge_attempts(binding.output_root)[0]
        normalized = code.replace("\r\n", "\n")
        self.assertEqual(
            record["candidate_sha256"],
            _sha256_bytes(normalized.encode("utf-8")),
        )
        self.assertNotEqual(
            record["candidate_sha256"], record["candidate_sha256_raw"]
        )
        self.assertEqual(
            Path(record["candidate_path"]).read_bytes(), code.encode("utf-8")
        )
        self.assertEqual(
            record["judge"]["candidate_sha256"], record["candidate_sha256"]
        )


class FailClosedTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory(prefix="kw_kbm04_failclosed_")
        self.addCleanup(self._temp.cleanup)
        self.base = Path(self._temp.name)

    def test_non_empty_output_is_never_overwritten(self) -> None:
        binding = _make_binding(self.base)
        binding.output_root.mkdir(parents=True)
        (binding.output_root / "run.json").write_text("{}", encoding="utf-8")
        judge = _ScriptedJudge([_PASS])
        evaluator = KbMusaEvaluator(binding, judge_runner=judge)
        with self.assertRaises(KbMusaWorkflowError) as ctx:
            evaluator.evaluate(binding.task, "# candidate\n", StarkConfig(max_attempts=1))
        self.assertIn("not empty", str(ctx.exception))
        self.assertEqual(judge.calls, [])
        self.assertEqual(
            (binding.output_root / "run.json").read_text(encoding="utf-8"), "{}"
        )

    def test_cost_log_exception_keeps_unrelated_files_protected(self) -> None:
        binding = _make_binding(self.base)
        binding.output_root.mkdir(parents=True)
        (binding.output_root / "cost_http.jsonl").write_text("{}\n", encoding="utf-8")
        sentinel = binding.output_root / "unexpected.txt"
        sentinel.write_text("keep\n", encoding="utf-8")
        judge = _ScriptedJudge([_PASS])
        evaluator = KbMusaEvaluator(
            binding, judge_runner=judge, allow_cost_log_before_first_judge=True
        )
        with self.assertRaises(KbMusaWorkflowError):
            evaluator.evaluate(binding.task, "# candidate\n", StarkConfig(max_attempts=1))
        self.assertEqual(judge.calls, [])
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep\n")

    def test_output_root_that_is_a_file_fails_closed(self) -> None:
        binding = _make_binding(self.base)
        binding.output_root.write_text("not a directory\n", encoding="utf-8")
        judge = _ScriptedJudge([_PASS])
        evaluator = KbMusaEvaluator(binding, judge_runner=judge)
        with self.assertRaises(KbMusaWorkflowError) as ctx:
            evaluator.evaluate(binding.task, "# candidate\n", StarkConfig(max_attempts=1))
        self.assertIn("not a directory", str(ctx.exception))
        self.assertEqual(judge.calls, [])

    def test_candidate_write_permission_error_is_explicit(self) -> None:
        binding = _make_binding(self.base)
        judge = _ScriptedJudge([_PASS])
        evaluator = KbMusaEvaluator(binding, judge_runner=judge)
        original_open = Path.open

        def deny_candidate_open(path_self, *args, **kwargs):
            if path_self.name.startswith("attempt-"):
                raise PermissionError("simulated permission denial")
            return original_open(path_self, *args, **kwargs)

        with mock.patch.object(Path, "open", deny_candidate_open):
            with self.assertRaises(KbMusaWorkflowError) as ctx:
                evaluator.evaluate(
                    binding.task, "# candidate\n", StarkConfig(max_attempts=1)
                )
        self.assertIn("could not write", str(ctx.exception))
        self.assertEqual(judge.calls, [])

    def test_judge_error_is_explicit_and_recorded(self) -> None:
        binding = _make_binding(self.base)
        calls = []

        def broken_judge(config):
            calls.append(config)
            raise KbMusaJudgeError("official runner could not be launched")

        evaluator = KbMusaEvaluator(binding, judge_runner=broken_judge)
        with self.assertRaises(KbMusaWorkflowError) as ctx:
            evaluator.evaluate(binding.task, "# candidate\n", StarkConfig(max_attempts=1))
        self.assertIn("KbMusaJudgeError", str(ctx.exception))
        self.assertEqual(len(calls), 1)
        records = load_kb_musa_judge_attempts(binding.output_root)
        self.assertEqual(len(records), 1)
        self.assertIsNone(records[0]["judge"])
        self.assertEqual(records[0]["judge_error"]["type"], "KbMusaJudgeError")
        self.assertTrue(Path(records[0]["candidate_path"]).is_file())

    def test_judge_identity_mismatch_is_explicit(self) -> None:
        binding = _make_binding(self.base)

        def mismatched_runner(config):
            import dataclasses

            result = _make_judge_result(config, _PASS, 0)
            return dataclasses.replace(result, source_sha256="0" * 64)

        evaluator = KbMusaEvaluator(binding, judge_runner=mismatched_runner)
        with self.assertRaises(KbMusaWorkflowError) as ctx:
            evaluator.evaluate(binding.task, "# candidate\n", StarkConfig(max_attempts=1))
        self.assertIn("does not bind this invocation", str(ctx.exception))
        records = load_kb_musa_judge_attempts(binding.output_root)
        self.assertEqual(len(records), 1)
        self.assertIn("adapter_error", records[0])

    def test_corrupt_provenance_is_rejected(self) -> None:
        binding = _make_binding(self.base)
        judge = _ScriptedJudge([_PASS])
        evaluator = KbMusaEvaluator(binding, judge_runner=judge)
        evaluator.evaluate(binding.task, "# candidate\n", StarkConfig(max_attempts=1))
        with evaluator.attempts_path.open("a", encoding="utf-8") as handle:
            handle.write("{not-json}\n")
        with self.assertRaises(KbMusaWorkflowError) as ctx:
            load_kb_musa_judge_attempts(evaluator.attempts_path)
        self.assertIn("invalid JSON", str(ctx.exception))


class JudgeSettingsProfileTests(unittest.TestCase):
    def test_official_default_profile(self) -> None:
        values, label = resolve_kb_musa_judge_settings(profile="official_default")
        self.assertEqual(label, "official_default")
        self.assertEqual(
            values,
            {
                "input_trials": 2,
                "warmup": 2,
                "repeats": 5,
                "max_jobs": 2,
                "seed": 0,
                "atol": 0.001,
                "rtol": 0.001,
                "boundary_cases": False,
            },
        )

    def test_smoke_profile(self) -> None:
        values, label = resolve_kb_musa_judge_settings(profile="smoke")
        self.assertEqual(label, "smoke")
        self.assertEqual(values["input_trials"], 1)
        self.assertEqual(values["warmup"], 1)
        self.assertEqual(values["repeats"], 3)
        self.assertEqual(values["max_jobs"], 1)
        self.assertEqual(values["seed"], 7)
        self.assertEqual(values["atol"], 0.001)
        self.assertEqual(values["rtol"], 0.001)
        self.assertFalse(values["boundary_cases"])
        self.assertEqual(KB_MUSA_JUDGE_SETTINGS_PROFILES["smoke"], values)

    def test_unknown_profile_is_rejected(self) -> None:
        with self.assertRaises(KbMusaWorkflowError) as ctx:
            resolve_kb_musa_judge_settings(profile="turbo")
        self.assertIn("unknown judge settings profile", str(ctx.exception))

    def test_conflicting_explicit_override_is_rejected(self) -> None:
        with self.assertRaises(KbMusaWorkflowError) as ctx:
            resolve_kb_musa_judge_settings(profile="smoke", repeats=5)
        self.assertIn("contradicts", str(ctx.exception))

    def test_matching_explicit_override_is_accepted(self) -> None:
        values, label = resolve_kb_musa_judge_settings(profile="smoke", repeats=3)
        self.assertEqual(label, "smoke")
        self.assertEqual(values["repeats"], 3)

    def test_explicit_values_get_explicit_label(self) -> None:
        values, label = resolve_kb_musa_judge_settings(input_trials=4)
        self.assertEqual(label, "explicit")
        self.assertEqual(values["input_trials"], 4)
        self.assertEqual(values["warmup"], 2)

    def test_invalid_values_are_rejected(self) -> None:
        cases: tuple[tuple[str, object], ...] = (
            ("input_trials", 0),
            ("input_trials", True),
            ("warmup", -1),
            ("repeats", 0),
            ("max_jobs", 0),
            ("max_jobs", True),
            ("seed", -1),
            ("seed", True),
            ("atol", 0.0),
            ("atol", float("nan")),
            ("rtol", float("inf")),
            ("rtol", -1.0),
            ("boundary_cases", 1),
            ("boundary_cases", 0),
        )
        for field, value in cases:
            with self.subTest(field=field, value=value):
                with self.assertRaises(KbMusaWorkflowError):
                    resolve_kb_musa_judge_settings(**{field: value})


class ExternalDeviceBindingTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory(prefix="kw_kbm05a_device_")
        self.addCleanup(self._temp.cleanup)
        self.base = Path(self._temp.name)

    def _write(self, document: object, *, name: str = "device.json") -> tuple[Path, str]:
        path = (self.base / name).resolve()
        path.write_text(
            json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return path, _sha256_file(path)

    def _document(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "source": "codex-independent-observation",
            "observed_at": "2026-12-04T00:00:00+00:00",
            "device_instance_id": "gpu-fake-0001",
            "snapshot_id": "snap-fake-0001",
            "host": "fake-host",
        }

    def test_positive_binding_is_external_claim_only(self) -> None:
        path, digest = self._write(self._document())
        binding = load_external_device_binding(path, digest)
        self.assertEqual(binding.path, path)
        self.assertEqual(binding.file_sha256, digest)
        self.assertEqual(binding.device_instance_id, "gpu-fake-0001")
        self.assertEqual(binding.snapshot_id, "snap-fake-0001")
        record = binding.as_record()
        self.assertEqual(record["status"], "external_claim_unverified")
        self.assertEqual(record["sha256"], digest)

    def test_extra_keys_are_ignored(self) -> None:
        document = self._document()
        document["extra"] = {"anything": True}
        path, digest = self._write(document)
        binding = load_external_device_binding(path, digest)
        self.assertEqual(binding.host, "fake-host")

    def test_wrong_sha_is_rejected(self) -> None:
        path, _ = self._write(self._document())
        with self.assertRaises(KbMusaWorkflowError) as ctx:
            load_external_device_binding(path, "0" * 64)
        self.assertIn("SHA-256 mismatch", str(ctx.exception))

    def test_hash_and_parsed_fields_come_from_one_read(self) -> None:
        on_disk_document = self._document()
        path, on_disk_digest = self._write(on_disk_document)
        changed_document = self._document()
        changed_document["device_instance_id"] = "gpu-fake-0002"
        changed_document["snapshot_id"] = "snap-fake-0002"
        changed_raw = (
            json.dumps(changed_document, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")
        changed_digest = hashlib.sha256(changed_raw).hexdigest()
        original_read_bytes = Path.read_bytes

        def fake_read_bytes(path_self):
            if path_self == path:
                return changed_raw
            return original_read_bytes(path_self)

        with mock.patch.object(Path, "read_bytes", fake_read_bytes):
            binding = load_external_device_binding(path, changed_digest)
            self.assertEqual(binding.file_sha256, changed_digest)
            self.assertEqual(binding.device_instance_id, "gpu-fake-0002")
            self.assertEqual(binding.snapshot_id, "snap-fake-0002")
            # The on-disk digest must not be accepted while parsing the bytes
            # that a second read would have returned.
            with self.assertRaises(KbMusaWorkflowError) as ctx:
                load_external_device_binding(path, on_disk_digest)
            self.assertIn("SHA-256 mismatch", str(ctx.exception))

    def test_read_error_is_explicit_and_fail_closed(self) -> None:
        path, digest = self._write(self._document())
        original_read_bytes = Path.read_bytes

        def deny_read(path_self):
            if path_self == path:
                raise PermissionError("simulated read denial")
            return original_read_bytes(path_self)

        with mock.patch.object(Path, "read_bytes", deny_read):
            with self.assertRaises(KbMusaWorkflowError) as ctx:
                load_external_device_binding(path, digest)
        self.assertIn("could not read", str(ctx.exception))

    def test_relative_path_is_rejected(self) -> None:
        self._write(self._document())
        with self.assertRaises(KbMusaWorkflowError) as ctx:
            load_external_device_binding("device.json", "0" * 64)
        self.assertIn("must be absolute", str(ctx.exception))

    def test_missing_file_is_rejected(self) -> None:
        with self.assertRaises(KbMusaWorkflowError) as ctx:
            load_external_device_binding(self.base / "missing.json", "0" * 64)
        self.assertIn("does not exist", str(ctx.exception))

    def test_schema_and_required_fields_are_enforced(self) -> None:
        cases: dict[str, tuple[dict[str, object], str]] = {}
        document = self._document()
        document["schema_version"] = 2
        cases["schema_2"] = (document, "schema_version")
        document = self._document()
        del document["source"]
        cases["missing_source"] = (document, "source")
        for key in ("observed_at", "device_instance_id", "snapshot_id", "host"):
            document = self._document()
            document[key] = "   "
            cases[f"blank_{key}"] = (document, key)
        document = self._document()
        document["schema_version"] = True
        cases["bool_schema"] = (document, "schema_version")
        for label, (document, field) in cases.items():
            with self.subTest(case=label):
                path, digest = self._write(document, name=f"{label}.json")
                with self.assertRaises(KbMusaWorkflowError) as ctx:
                    load_external_device_binding(path, digest)
                self.assertIn(field, str(ctx.exception))

    def test_invalid_json_and_non_object_are_rejected(self) -> None:
        path = self.base / "invalid.json"
        path.write_text("{not-json", encoding="utf-8")
        with self.assertRaises(KbMusaWorkflowError):
            load_external_device_binding(path, _sha256_file(path))
        path = self.base / "list.json"
        path.write_text("[]\n", encoding="utf-8")
        with self.assertRaises(KbMusaWorkflowError):
            load_external_device_binding(path, _sha256_file(path))


class JudgeTransportAndRunMetaTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory(prefix="kw_kbm05a_meta_")
        self.addCleanup(self._temp.cleanup)
        self.base = Path(self._temp.name)

    def _external_binding(self, base: Path) -> KbMusaExternalDeviceBinding:
        path = (base / "binding.json").resolve()
        path.write_text("{}\n", encoding="utf-8")
        return KbMusaExternalDeviceBinding(
            path=path,
            file_sha256=_sha256_file(path),
            source="codex-independent-observation",
            observed_at="2026-12-04T00:00:00+00:00",
            device_instance_id="gpu-fake-0001",
            snapshot_id="snap-fake-0001",
            host="fake-host",
        )

    def test_official_cli_and_injected_transports(self) -> None:
        binding = _make_binding(self.base)
        self.assertEqual(KbMusaEvaluator(binding).judge_transport, "official_cli")
        injected = KbMusaEvaluator(binding, judge_runner=_ScriptedJudge([_PASS]))
        self.assertEqual(injected.judge_transport, "test_injected")

    def test_smoke_settings_reach_the_judge_config(self) -> None:
        binding = replace(
            _make_binding(self.base),
            input_trials=1,
            warmup=1,
            repeats=3,
            max_jobs=1,
            seed=7,
            settings_profile="smoke",
        )
        judge = _ScriptedJudge([_PASS])
        evaluator = KbMusaEvaluator(binding, judge_runner=judge)
        evaluator.evaluate(binding.task, "# smoke\n", StarkConfig(max_attempts=1))
        config = judge.calls[0]
        self.assertEqual(config.input_trials, 1)
        self.assertEqual(config.warmup, 1)
        self.assertEqual(config.repeats, 3)
        self.assertEqual(config.max_jobs, 1)
        self.assertEqual(config.seed, 7)
        self.assertEqual(config.atol, 0.001)
        self.assertEqual(config.rtol, 0.001)
        self.assertFalse(config.boundary_cases)

    def test_run_meta_records_external_claim_without_upgrading_hardware(self) -> None:
        binding = replace(
            _make_binding(self.base),
            external_device_binding=self._external_binding(self.base),
        )
        judge = _ScriptedJudge([_PASS])
        evaluator = KbMusaEvaluator(binding, judge_runner=judge)
        result = build_kb_musa_direct_result(
            binding.task,
            StarkConfig(max_attempts=1),
            "# external claim\n",
            evaluator.evaluate(binding.task, "# external claim\n", StarkConfig(max_attempts=1)),
        )
        meta = _run_meta(binding, result, evaluator, StarkConfig(max_attempts=1), direct=True)
        self.assertEqual(meta["evidence"]["hardware"], "hardware_pending")
        self.assertEqual(meta["evidence"]["device_identity"], "external_claim_unverified")
        self.assertEqual(meta["judge_transport"], "test_injected")
        self.assertTrue(meta["hardware_pending"])
        self.assertEqual(
            meta["external_device_binding"]["status"], "external_claim_unverified"
        )
        self.assertEqual(meta["external_device_binding"]["device_instance_id"], "gpu-fake-0001")
        self.assertEqual(
            meta["evidence"]["external_device_binding_sha256"],
            meta["external_device_binding"]["sha256"],
        )

    def test_passed_judge_without_verified_settings_fails_closed(self) -> None:
        binding = _make_binding(self.base)

        def lying_judge(config):
            return replace(_make_judge_result(config, _PASS, 0), settings_verified=False)

        evaluator = KbMusaEvaluator(binding, judge_runner=lying_judge)
        with self.assertRaises(KbMusaWorkflowError) as ctx:
            evaluator.evaluate(binding.task, "# candidate\n", StarkConfig(max_attempts=1))
        self.assertIn("settings", str(ctx.exception))
        records = load_kb_musa_judge_attempts(binding.output_root)
        self.assertIn("adapter_error", records[0])

    def test_passed_judge_with_wrong_official_settings_fails_closed(self) -> None:
        binding = _make_binding(self.base)

        def wrong_settings(config):
            result = _make_judge_result(config, _PASS, 0)
            official = dict(result.official_settings or {})
            official["repeats"] = 99
            return replace(result, official_settings=official)

        evaluator = KbMusaEvaluator(binding, judge_runner=wrong_settings)
        with self.assertRaises(KbMusaWorkflowError) as ctx:
            evaluator.evaluate(binding.task, "# candidate\n", StarkConfig(max_attempts=1))
        self.assertIn("official settings.repeats", str(ctx.exception))

    def test_passed_judge_with_wrong_requested_settings_fails_closed(self) -> None:
        binding = _make_binding(self.base)

        def wrong_request(config):
            result = _make_judge_result(config, _PASS, 0)
            requested = dict(result.requested_settings)
            requested["repeats"] = 99
            return replace(result, requested_settings=requested)

        evaluator = KbMusaEvaluator(binding, judge_runner=wrong_request)
        with self.assertRaises(KbMusaWorkflowError) as ctx:
            evaluator.evaluate(binding.task, "# candidate\n", StarkConfig(max_attempts=1))
        self.assertIn("requested_settings", str(ctx.exception))


class StaticIsolationTests(unittest.TestCase):
    def test_workflow_module_has_no_device_or_runner_imports(self) -> None:
        source = (ROOT / "src" / "evaluation" / "kb_musa_workflow.py").read_text(
            encoding="utf-8"
        )
        tree = ast.parse(source)
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".", 1)[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.add((node.module or "").split(".", 1)[0])
        for forbidden in ("torch", "torch_musa", "kernelbench", "subprocess", "requests"):
            self.assertNotIn(forbidden, imported)
        names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        for forbidden_name in (
            "MusaTaskLoader",
            "KernelBenchPaperEvaluator",
            "run_musa_judge",
            "attach_judge_to_run",
            "MusaJudgeConfig",
        ):
            self.assertNotIn(forbidden_name, names)

    def test_judge_result_binding_requires_unique_invocations(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kw_kbm04_unique_") as tmp:
            binding = _make_binding(Path(tmp))
            judge = _ScriptedJudge([_PASS, _PASS])
            evaluator = KbMusaEvaluator(binding, judge_runner=judge)
            evaluator.evaluate(binding.task, "# one\n", StarkConfig(max_attempts=1))
            evaluator.evaluate(binding.task, "# two\n", StarkConfig(max_attempts=1))
            records = load_kb_musa_judge_attempts(binding.output_root)
            self.assertEqual(len(records), 2)
            self.assertNotEqual(
                records[0]["judge"]["invocation_dir"],
                records[1]["judge"]["invocation_dir"],
            )
            self.assertNotEqual(
                records[0]["candidate_path"], records[1]["candidate_path"]
            )
            self.assertNotEqual(
                records[0]["candidate_sha256"], records[1]["candidate_sha256"]
            )


if __name__ == "__main__":
    unittest.main()
