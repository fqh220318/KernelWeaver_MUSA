"""Static/cpu CLI tests for the KW-KBM-04 ``run-kb-musa`` entrypoint.

The real-checkout test binds the colleague L1/P19 source and audit through the
real KW-KBM-01/KW-KBM-02 code, but replaces the official judge with a fake
callable before it can launch any subprocess.  The remaining tests use a
synthetic inventory/checkout so the CLI fail-closed matrix is deterministic.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.cli import _build_parser, main
from src.evaluation.kb_musa_candidate import KbMusaCandidateError
from src.evaluation.kb_musa_judge import KbMusaJudgeResult
from src.evaluation.kb_musa_source import (
    KbMusaSourceError,
    KbMusaSourceInventory,
    KbMusaSourceTask,
)
from src.io import load_run
from src.models import TaskSpec

REAL_KB_COMMIT = "1954875805b1e5c324848b82f1da9d37fe52b813"
REAL_AUDIT_SHA256 = "6048031d9d2619fd9fa02de338f623f245b2fbd4361fec17e55303ce63ed135b"
REAL_RUNNER_SHA256 = "b9921d0c01b0ee10d1b08dc6303eabf45d6f6092e7ef706fc58af50291caf927"
REAL_IMPL_SHA256 = "0892f453d521d5be15c8612782b2d0c4ae29ef36941fa5ecd0eac8e9fb4d104e"
FAKE_KB_COMMIT = "a" * 40
FAKE_RUNNER_SHA = "b" * 64
FAKE_IMPL_SHA = "c" * 64

FAKE_SCAFFOLD = '''"""Synthetic KB-MUSA contract scaffold used only by CLI tests."""

import torch
import torch.nn as nn

# <<<IMPROVE:imports>>>
# <<<END_IMPROVE>>>

# <<<IMPROVE:musa_cpp>>>
MUSA_CPP_SRC = r"""
#include <torch/extension.h>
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
        description="synthetic KW-KBM-04 CLI task",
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


def _make_synthetic_env(base: Path) -> dict:
    kb_root = (base / "kb").resolve()
    (kb_root / "scripts").mkdir(parents=True)
    (kb_root / "src" / "kernelbench").mkdir(parents=True)
    (kb_root / "docs").mkdir(parents=True)
    (kb_root / "KernelBench" / "level1").mkdir(parents=True)
    source = kb_root / "KernelBench" / "level1" / "19_fake.py"
    source.write_text('"""Fake KB-MUSA source used only by CLI tests."""\n', encoding="utf-8")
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
    return {
        "kb_root": kb_root,
        "runner": runner.resolve(),
        "impl": implementation.resolve(),
        "audit": audit,
        "inventory": inventory,
        "task": _task_spec(source),
        "runner_sha": _sha256_file(runner),
        "impl_sha": _sha256_file(implementation),
        "audit_sha": _sha256_file(audit),
        "commit": FAKE_KB_COMMIT,
    }


def _base_args(env: dict, output: Path, cache: Path) -> list[str]:
    return [
        "run-kb-musa",
        "--kb-root",
        str(env["kb_root"]),
        "--reference-audit-manifest",
        str(env["audit"]),
        "--expected-kb-commit",
        env["commit"],
        "--expected-audit-sha256",
        env["audit_sha"],
        "--level",
        "1",
        "--problem-id",
        "19",
        "--output-dir",
        str(output),
        "--cache-root",
        str(cache),
        "--judge-python",
        sys.executable,
        "--expected-runner-sha256",
        env["runner_sha"],
        "--expected-candidate-eval-sha256",
        env["impl_sha"],
    ]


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
        reference_median = 0.5
        candidate_median = 0.25
        speedup = 2.0
        custom_op_count = {"kb_musa_l1_p19_forward": 12}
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

    def __call__(self, config):
        index = len(self.calls)
        self.calls.append(config)
        self.candidate_texts.append(
            Path(config.candidate_path).read_text(encoding="utf-8")
        )
        outcome = self.outcomes[min(index, len(self.outcomes) - 1)]
        return _make_judge_result(config, outcome, index)


class _ScriptedKbProvider:
    name = "fake-kb-provider"

    def __init__(self) -> None:
        self.plan_calls = 0
        self.code_calls = 0
        self.debug_calls = 0
        self.failure_contexts = []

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

    def propose_plan(self, task, node, context):
        from src.models import AnchorEdit, PlanProposal

        self.plan_calls += 1
        self._record_context(context)
        if task.benchmark_family != "kb_musa":
            raise AssertionError("the provider must receive the KB-MUSA TaskSpec")
        if task.level != 1 or task.problem_id != 19:
            raise AssertionError("the provider must receive L1/P19")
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

    def generate_code(self, task, node, proposal, context):
        from src.utils import apply_anchor_edit

        self.code_calls += 1
        self._record_context(context)
        body = (
            f"# generated attempt {self.code_calls}\n"
            "return MUSA_EXTENSION.kb_musa_l1_p19_forward(x)"
        )
        return apply_anchor_edit(node.code, "forward_body", body)

    def debug_code(self, task, node, context):
        from src.utils import apply_anchor_edit

        self.debug_calls += 1
        self._record_context(context)
        body = (
            f"# repaired attempt {self.debug_calls}\n"
            "return MUSA_EXTENSION.kb_musa_l1_p19_forward(x)"
        )
        return apply_anchor_edit(node.code, "forward_body", body)

    def close(self) -> None:
        return None


def _patched_synthetic(env: dict, judge, provider=None):
    provider_patch = (
        mock.patch("src.cli._build_provider", return_value=provider)
        if provider is not None
        else mock.patch(
            "src.cli._build_provider",
            side_effect=AssertionError("the provider must not be constructed"),
        )
    )
    return (
        mock.patch(
            "src.evaluation.kb_musa_workflow.run_kb_musa_judge", judge
        ),
        mock.patch(
            "src.evaluation.kb_musa_workflow.load_kb_musa_source_inventory",
            return_value=env["inventory"],
        ),
        mock.patch(
            "src.evaluation.kb_musa_workflow.build_kb_musa_candidate_task",
            return_value=env["task"],
        ),
        mock.patch(
            "src.evaluation.kb_musa_judge.run_kb_musa_judge",
            side_effect=AssertionError("the real KW-KBM-03 adapter must not be invoked"),
        ),
        provider_patch,
    )


@contextlib.contextmanager
def _active(*patches):
    from contextlib import ExitStack

    with ExitStack() as stack:
        for patcher in patches:
            stack.enter_context(patcher)
        yield


class ParserContractTests(unittest.TestCase):
    def test_run_kb_musa_help_does_not_expose_old_run_musa_flags(self) -> None:
        parser = _build_parser()
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as ctx:
            parser.parse_args(["run-kb-musa", "--help"])
        self.assertEqual(ctx.exception.code, 0)
        help_text = out.getvalue()
        self.assertIn("--kb-root", help_text)
        self.assertIn("--reference-audit-manifest", help_text)
        self.assertIn("--judge-python", help_text)
        self.assertIn("--judge-settings-profile", help_text)
        self.assertIn("--input-trials", help_text)
        self.assertIn("--device-binding-file", help_text)
        for old_flag in (
            "--task-dir",
            "--task-package",
            "--judge-repo",
            "--judge-runner",
            "--judge-generated-dir",
            "--judge-build-dir",
            "--judge-precision",
            "--judge-static-only",
            "--require-judge-pass",
            "--judge-timeout",
            "--static-check",
            "--no-isolation",
        ):
            self.assertNotIn(old_flag, help_text)
        # ``--device-binding-file`` is a new, independent flag; the old
        # run-musa ``--device`` must still be absent as an exact option.
        self.assertNotRegex(help_text, r"--device(?![-A-Za-z0-9_])")

    def test_old_run_musa_parser_keeps_its_own_contract(self) -> None:
        parser = _build_parser()
        args = parser.parse_args(
            ["run-musa", "--task-dir", "/tmp/task", "--output-dir", "/tmp/out"]
        )
        self.assertEqual(args.command, "run-musa")
        self.assertEqual(args.task_dir, "/tmp/task")
        self.assertEqual(args.judge, "builtin")
        self.assertEqual(args.runtime_config, "musa_single")
        with self.assertRaises(SystemExit):
            parser.parse_args(
                ["run-kb-musa", "--task-dir", "/tmp/task", "--output-dir", "/tmp/out"]
            )

    def test_new_parser_requires_explicit_binding_flags(self) -> None:
        parser = _build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["run-kb-musa", "--output-dir", "/tmp/out"])
        args = parser.parse_args(
            [
                "run-kb-musa",
                "--kb-root",
                "/abs/kb",
                "--reference-audit-manifest",
                "/abs/audit.json",
                "--expected-kb-commit",
                "a" * 40,
                "--expected-audit-sha256",
                "b" * 64,
                "--level",
                "1",
                "--problem-id",
                "19",
                "--output-dir",
                "/abs/out",
                "--cache-root",
                "/abs/cache",
                "--judge-python",
                "/abs/python",
                "--expected-runner-sha256",
                "c" * 64,
                "--expected-candidate-eval-sha256",
                "d" * 64,
            ]
        )
        self.assertEqual(args.command, "run-kb-musa")
        self.assertEqual(args.level, 1)
        self.assertEqual(args.problem_id, 19)
        self.assertEqual(args.timeout_seconds, 1800.0)
        self.assertIsNone(args.judge_settings_profile)
        self.assertIsNone(args.input_trials)
        self.assertIsNone(args.warmup)
        self.assertIsNone(args.repeats)
        self.assertIsNone(args.max_jobs)
        self.assertIsNone(args.seed)
        self.assertIsNone(args.atol)
        self.assertIsNone(args.rtol)
        self.assertIsNone(args.boundary_cases)
        self.assertIsNone(args.device_binding_file)
        self.assertIsNone(args.expected_device_binding_sha256)
        self.assertFalse(hasattr(args, "task_dir"))
        self.assertFalse(hasattr(args, "judge"))


class RealKbCliPreflightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        kb_root_env = os.environ.get("KB_MUSA_ROOT")
        audit_env = os.environ.get("KB_MUSA_AUDIT_MANIFEST")
        if not kb_root_env or not audit_env:
            raise RuntimeError(
                "KB_MUSA_ROOT and KB_MUSA_AUDIT_MANIFEST must be set: the real "
                "L1/P19 preflight must be exercised; skipping is not allowed."
            )
        cls._temp = tempfile.TemporaryDirectory(prefix="kw_kbm04_cli_real_")
        cls.base = Path(cls._temp.name)
        cls.kb_root = Path(kb_root_env).resolve()
        cls.audit = Path(audit_env).resolve()
        cls.audit_document = json.loads(cls.audit.read_text(encoding="utf-8"))
        cls.source_sha = next(
            row["source_sha256"]
            for row in cls.audit_document["results"]
            if row["level"] == 1 and row["problem_id"] == 19
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temp.cleanup()

    def _args(self, output: Path, cache: Path) -> list[str]:
        return [
            "run-kb-musa",
            "--kb-root",
            str(self.kb_root),
            "--reference-audit-manifest",
            str(self.audit),
            "--expected-kb-commit",
            REAL_KB_COMMIT,
            "--expected-audit-sha256",
            REAL_AUDIT_SHA256,
            "--level",
            "1",
            "--problem-id",
            "19",
            "--output-dir",
            str(output),
            "--cache-root",
            str(cache),
            "--judge-python",
            sys.executable,
            "--expected-runner-sha256",
            REAL_RUNNER_SHA256,
            "--expected-candidate-eval-sha256",
            REAL_IMPL_SHA256,
        ]

    def test_l1_p19_direct_candidate_binds_real_checkout_without_real_judge(self) -> None:
        output = self.base / "real_out"
        cache = self.base / "real_cache"
        candidate = self.base / "candidate.py"
        candidate.write_text("# real L1/P19 preflight candidate\n", encoding="utf-8")
        judge = _ScriptedJudge([_PASS])
        args = self._args(output, cache) + ["--candidate", str(candidate)]
        stdout = io.StringIO()
        with (
            mock.patch("src.evaluation.kb_musa_workflow.run_kb_musa_judge", judge),
            mock.patch(
                "src.cli._build_provider",
                side_effect=AssertionError("direct mode must not build a provider"),
            ),
            mock.patch(
                "src.evaluation.kb_musa_judge.run_kb_musa_judge",
                side_effect=AssertionError("the real KW-KBM-03 adapter must not run"),
            ),
            contextlib.redirect_stdout(stdout),
        ):
            code = main(args)
        self.assertEqual(code, 0)
        self.assertEqual(len(judge.calls), 1)
        self.assertEqual(
            Path(judge.calls[0].candidate_path).read_text(encoding="utf-8"),
            candidate.read_text(encoding="utf-8"),
        )
        payload = json.loads((output / "run.json").read_text(encoding="utf-8"))
        meta = payload["run_meta"]
        self.assertEqual(meta["entrypoint"], "run-kb-musa")
        self.assertEqual(meta["benchmark_family"], "kb_musa")
        self.assertEqual(meta["level"], 1)
        self.assertEqual(meta["problem_id"], 19)
        self.assertEqual(meta["kb_commit"], REAL_KB_COMMIT)
        self.assertEqual(meta["audit_manifest_sha256"], REAL_AUDIT_SHA256)
        self.assertEqual(meta["source_sha256"], self.source_sha)
        self.assertEqual(meta["runner_sha256"], REAL_RUNNER_SHA256)
        self.assertEqual(meta["candidate_eval_sha256"], REAL_IMPL_SHA256)
        self.assertEqual(meta["attempts"]["count"], 1)
        self.assertEqual(meta["evidence"]["hardware"], "hardware_pending")
        self.assertTrue(meta["hardware_pending"])
        self.assertFalse(meta["model_invoked"])
        self.assertEqual(meta["provider"]["providers"], [])
        self.assertIn("run-kb-musa", " ".join(meta["argv"]))
        self.assertEqual(
            (output / "best_code.py").read_text(encoding="utf-8"),
            candidate.read_text(encoding="utf-8"),
        )
        self.assertTrue((output / "judge_attempts.jsonl").is_file())
        self.assertIn("hardware_pending=true", stdout.getvalue())

    def test_l1_p19_smoke_profile_is_rereadable_from_run_json_and_jsonl(self) -> None:
        output = self.base / "smoke_out"
        cache = self.base / "smoke_cache"
        candidate = self.base / "candidate.py"
        candidate.write_text("# real L1/P19 smoke-profile candidate\n", encoding="utf-8")
        judge = _ScriptedJudge([_PASS])
        args = self._args(output, cache) + [
            "--judge-settings-profile",
            "smoke",
            "--candidate",
            str(candidate),
        ]
        stdout = io.StringIO()
        with (
            mock.patch("src.evaluation.kb_musa_workflow.run_kb_musa_judge", judge),
            mock.patch(
                "src.cli._build_provider",
                side_effect=AssertionError("direct mode must not build a provider"),
            ),
            mock.patch(
                "src.evaluation.kb_musa_judge.run_kb_musa_judge",
                side_effect=AssertionError("the real KW-KBM-03 adapter must not run"),
            ),
            contextlib.redirect_stdout(stdout),
        ):
            code = main(args)
        self.assertEqual(code, 0)
        config = judge.calls[0]
        self.assertEqual(config.input_trials, 1)
        self.assertEqual(config.warmup, 1)
        self.assertEqual(config.repeats, 3)
        self.assertEqual(config.max_jobs, 1)
        self.assertEqual(config.seed, 7)
        self.assertEqual(config.atol, 0.001)
        self.assertEqual(config.rtol, 0.001)
        self.assertFalse(config.boundary_cases)
        self.assertEqual(config.compile_timeout_seconds, 900.0)
        self.assertEqual(config.worker_timeout_seconds, 300.0)

        payload = json.loads((output / "run.json").read_text(encoding="utf-8"))
        meta = payload["run_meta"]
        requested = meta["requested_settings"]
        self.assertEqual(requested["profile"], "smoke")
        self.assertEqual(requested["input_trials"], 1)
        self.assertEqual(requested["warmup"], 1)
        self.assertEqual(requested["repeats"], 3)
        self.assertEqual(requested["max_jobs"], 1)
        self.assertEqual(requested["seed"], 7)
        self.assertEqual(requested["atol"], 0.001)
        self.assertEqual(requested["rtol"], 0.001)
        self.assertFalse(requested["boundary_cases"])
        self.assertEqual(meta["judge_transport"], "test_injected")
        self.assertEqual(meta["evidence"]["hardware"], "hardware_pending")
        self.assertEqual(meta["evidence"]["device_identity"], "not_recorded")
        self.assertIsNone(meta["external_device_binding"])
        self.assertTrue(meta["hardware_pending"])

        records = [
            json.loads(line)
            for line in (output / "judge_attempts.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(record["requested_settings"]["profile"], "smoke")
        self.assertEqual(record["requested_settings"]["input_trials"], 1)
        self.assertEqual(record["judge"]["requested_settings"]["input_trials"], 1)
        self.assertEqual(record["judge"]["official_settings"]["repeats"], 3)
        self.assertTrue(record["judge"]["settings_verified"])
        self.assertEqual(record["judge"]["judge_transport"], "test_injected")
        self.assertEqual(record["judge"]["command"][-1], "fake-runner")
        self.assertEqual(record["judge_transport"], "test_injected")

        text = stdout.getvalue()
        self.assertIn("judge_settings_profile=smoke", text)
        self.assertIn("judge_transport=test_injected", text)
        self.assertIn("device_identity=not_recorded", text)
        self.assertIn("hardware_pending=true", text)

    def test_wrong_expected_commit_fails_before_provider_or_judge(self) -> None:
        output = self.base / "wrong_commit_out"
        cache = self.base / "wrong_commit_cache"
        judge = _ScriptedJudge([_PASS])
        args = self._args(output, cache)
        args[args.index("--expected-kb-commit") + 1] = "0" * 40
        with (
            mock.patch("src.evaluation.kb_musa_workflow.run_kb_musa_judge", judge),
            mock.patch(
                "src.cli._build_provider",
                side_effect=AssertionError("the provider must not be constructed"),
            ),
            self.assertRaises(SystemExit) as ctx,
        ):
            main(args)
        message = str(ctx.exception)
        self.assertIn("HEAD mismatch", message)
        self.assertEqual(judge.calls, [])
        self.assertFalse(output.exists())

    def test_real_unsupported_task_is_rejected_before_provider_or_judge(self) -> None:
        output = self.base / "unsupported_out"
        cache = self.base / "unsupported_cache"
        judge = _ScriptedJudge([_PASS])
        args = self._args(output, cache)
        args[args.index("--level") + 1] = "2"
        args[args.index("--problem-id") + 1] = "4"
        with (
            mock.patch("src.evaluation.kb_musa_workflow.run_kb_musa_judge", judge),
            mock.patch(
                "src.evaluation.kb_musa_judge.run_kb_musa_judge",
                side_effect=AssertionError("the real KW-KBM-03 adapter must not run"),
            ),
            mock.patch(
                "src.cli._build_provider",
                side_effect=AssertionError("the provider must not be constructed"),
            ),
            self.assertRaises(SystemExit) as ctx,
        ):
            main(args)
        self.assertIn("not eligible", str(ctx.exception))
        self.assertEqual(judge.calls, [])
        self.assertFalse(output.exists())



class SyntheticCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory(prefix="kw_kbm04_cli_")
        self.addCleanup(self._temp.cleanup)
        self.base = Path(self._temp.name)
        self.env = _make_synthetic_env(self.base)
        self.out = self.base / "out"
        self.cache = self.base / "cache"

    def _loader_mock(self):
        return mock.Mock(
            side_effect=AssertionError("the source inventory must not be loaded")
        )

    def _builder_mock(self):
        return mock.Mock(
            side_effect=AssertionError("the candidate TaskSpec must not be built")
        )

    def _provider_mock(self):
        return mock.Mock(
            side_effect=AssertionError("the provider must not be constructed")
        )

    def _expect_rejected(self, args, *, judge=None, loader=None, builder=None):
        judge = judge or _ScriptedJudge([_PASS])
        loader = loader or self._loader_mock()
        builder = builder or self._builder_mock()
        patches = [
            mock.patch("src.evaluation.kb_musa_workflow.run_kb_musa_judge", judge),
            mock.patch(
                "src.evaluation.kb_musa_workflow.load_kb_musa_source_inventory", loader
            ),
            mock.patch(
                "src.evaluation.kb_musa_workflow.build_kb_musa_candidate_task", builder
            ),
            mock.patch("src.cli._build_provider", self._provider_mock()),
        ]
        with self.assertRaises(SystemExit) as ctx:
            with _active(*patches):
                main(args)
        return ctx.exception, judge, loader, builder

    def test_non_empty_output_is_rejected_before_loader(self) -> None:
        self.out.mkdir()
        (self.out / "run.json").write_text("{}", encoding="utf-8")
        exc, judge, loader, _ = self._expect_rejected(
            _base_args(self.env, self.out, self.cache)
        )
        self.assertIn("not empty", str(exc))
        loader.assert_not_called()
        self.assertEqual(judge.calls, [])
        self.assertEqual((self.out / "run.json").read_text(encoding="utf-8"), "{}")

    def test_cache_root_inside_kb_checkout_is_rejected(self) -> None:
        exc, judge, loader, _ = self._expect_rejected(
            _base_args(self.env, self.out, self.env["kb_root"] / "cache")
        )
        self.assertIn("inside the KB-MUSA checkout", str(exc))
        loader.assert_not_called()
        self.assertEqual(judge.calls, [])

    def test_output_and_cache_must_be_distinct(self) -> None:
        exc, judge, loader, _ = self._expect_rejected(
            _base_args(self.env, self.out, self.out)
        )
        self.assertIn("distinct", str(exc))
        loader.assert_not_called()
        self.assertEqual(judge.calls, [])

    def test_relative_kb_root_is_rejected(self) -> None:
        args = _base_args(self.env, self.out, self.cache)
        args[args.index("--kb-root") + 1] = "relative/kb"
        exc, judge, loader, _ = self._expect_rejected(args)
        self.assertIn("must be absolute", str(exc))
        loader.assert_not_called()
        self.assertEqual(judge.calls, [])

    def test_timeout_must_be_positive(self) -> None:
        exc, judge, loader, _ = self._expect_rejected(
            _base_args(self.env, self.out, self.cache) + ["--timeout-seconds", "0"]
        )
        self.assertIn("positive", str(exc))
        loader.assert_not_called()
        self.assertEqual(judge.calls, [])

    def test_timeout_must_cover_compile_and_worker(self) -> None:
        exc, judge, loader, _ = self._expect_rejected(
            _base_args(self.env, self.out, self.cache) + ["--timeout-seconds", "10"]
        )
        self.assertIn("must be at least", str(exc))
        loader.assert_not_called()
        self.assertEqual(judge.calls, [])

    def test_max_attempts_must_be_positive(self) -> None:
        exc, judge, loader, _ = self._expect_rejected(
            _base_args(self.env, self.out, self.cache) + ["--max-attempts", "0"]
        )
        self.assertIn("positive integer", str(exc))
        loader.assert_not_called()
        self.assertEqual(judge.calls, [])

    def test_wrong_runner_sha_is_rejected_before_provider_or_judge(self) -> None:
        args = _base_args(self.env, self.out, self.cache)
        args[args.index("--expected-runner-sha256") + 1] = "0" * 64
        loader = mock.Mock(return_value=self.env["inventory"])
        builder = mock.Mock(return_value=self.env["task"])
        exc, judge, loader, builder = self._expect_rejected(
            args, loader=loader, builder=builder
        )
        self.assertIn("official runner SHA-256 mismatch", str(exc))
        loader.assert_called_once()
        builder.assert_called_once()
        self.assertEqual(judge.calls, [])
        self.assertFalse(self.out.exists())

    def test_unsupported_task_is_rejected_before_provider_or_judge(self) -> None:
        loader = mock.Mock(return_value=self.env["inventory"])
        builder = mock.Mock(
            side_effect=KbMusaCandidateError(
                "L2/P4 is not eligible in the bound inventory: "
                "reference audit status is unsupported."
            )
        )
        exc, judge, loader, builder = self._expect_rejected(
            _base_args(self.env, self.out, self.cache),
            loader=loader,
            builder=builder,
        )
        self.assertIn("not eligible", str(exc))
        self.assertEqual(judge.calls, [])
        self.assertFalse(self.out.exists())

    def test_wrong_audit_sha_is_rejected_before_provider_or_judge(self) -> None:
        loader = mock.Mock(
            side_effect=KbMusaSourceError(
                "reference audit manifest SHA-256 mismatch: expected x, actual y."
            )
        )
        exc, judge, loader, _ = self._expect_rejected(
            _base_args(self.env, self.out, self.cache), loader=loader
        )
        self.assertIn("SHA-256 mismatch", str(exc))
        self.assertEqual(judge.calls, [])
        self.assertFalse(self.out.exists())

    def test_missing_audit_manifest_is_rejected_before_loader(self) -> None:
        args = _base_args(self.env, self.out, self.cache)
        args[args.index("--reference-audit-manifest") + 1] = str(
            self.base / "missing_manifest.json"
        )
        exc, judge, loader, _ = self._expect_rejected(args)
        self.assertIn("not a regular file", str(exc))
        loader.assert_not_called()
        self.assertEqual(judge.calls, [])

    def test_missing_candidate_is_rejected_before_provider_or_judge(self) -> None:
        loader = mock.Mock(return_value=self.env["inventory"])
        builder = mock.Mock(return_value=self.env["task"])
        args = _base_args(self.env, self.out, self.cache) + [
            "--candidate",
            str(self.base / "missing_candidate.py"),
        ]
        exc, judge, loader, builder = self._expect_rejected(
            args, loader=loader, builder=builder
        )
        self.assertIn("not a regular file", str(exc))
        self.assertEqual(judge.calls, [])
        self.assertFalse(self.out.exists())

    def test_invalid_judge_settings_are_rejected_before_loader(self) -> None:
        cases: tuple[tuple[str, list[str]], ...] = (
            ("input_trials_zero", ["--input-trials", "0"]),
            ("input_trials_negative", ["--input-trials", "-1"]),
            ("warmup_zero", ["--warmup", "0"]),
            ("repeats_zero", ["--repeats", "0"]),
            ("max_jobs_zero", ["--max-jobs", "0"]),
            ("seed_negative", ["--seed", "-1"]),
            ("atol_nan", ["--atol", "nan"]),
            ("rtol_inf", ["--rtol", "inf"]),
            ("atol_zero", ["--atol", "0"]),
            (
                "profile_conflict",
                ["--judge-settings-profile", "smoke", "--repeats", "5"],
            ),
        )
        for label, extra in cases:
            with self.subTest(case=label):
                exc, judge, loader, _ = self._expect_rejected(
                    _base_args(self.env, self.out, self.cache) + extra
                )
                if label == "profile_conflict":
                    self.assertIn("contradicts", str(exc))
                elif label == "seed_negative":
                    self.assertIn("non-negative", str(exc))
                else:
                    self.assertIn("positive", str(exc))
                loader.assert_not_called()
                self.assertEqual(judge.calls, [])
                self.assertFalse(self.out.exists())

    def test_unknown_judge_settings_profile_is_rejected_by_parser(self) -> None:
        exc, judge, loader, _ = self._expect_rejected(
            _base_args(self.env, self.out, self.cache)
            + ["--judge-settings-profile", "turbo"]
        )
        self.assertEqual(exc.code, 2)
        loader.assert_not_called()
        self.assertEqual(judge.calls, [])
        self.assertFalse(self.out.exists())

    def _device_binding_document(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "source": "codex-independent-observation",
            "observed_at": "2026-12-04T00:00:00+00:00",
            "device_instance_id": "gpu-fake-0001",
            "snapshot_id": "snap-fake-0001",
            "host": "fake-host",
        }

    def _write_device_binding(
        self,
        document: object | None = None,
        *,
        name: str = "device.json",
    ) -> tuple[Path, str]:
        path = (self.base / name).resolve()
        path.write_text(
            json.dumps(
                self._device_binding_document() if document is None else document,
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        return path, _sha256_file(path)

    def test_device_binding_is_recorded_only_as_external_claim(self) -> None:
        binding_path, binding_sha = self._write_device_binding()
        candidate = self.base / "candidate.py"
        candidate.write_text("# external claim run\n", encoding="utf-8")
        judge = _ScriptedJudge([_PASS])
        args = _base_args(self.env, self.out, self.cache) + [
            "--candidate",
            str(candidate),
            "--device-binding-file",
            str(binding_path),
            "--expected-device-binding-sha256",
            binding_sha,
        ]
        with _active(*_patched_synthetic(self.env, judge)):
            code = main(args)
        self.assertEqual(code, 0)
        payload = json.loads((self.out / "run.json").read_text(encoding="utf-8"))
        meta = payload["run_meta"]
        self.assertEqual(meta["evidence"]["hardware"], "hardware_pending")
        self.assertEqual(meta["evidence"]["device_identity"], "external_claim_unverified")
        self.assertTrue(meta["hardware_pending"])
        self.assertEqual(
            meta["external_device_binding"]["status"], "external_claim_unverified"
        )
        self.assertEqual(
            meta["external_device_binding"]["device_instance_id"], "gpu-fake-0001"
        )
        self.assertEqual(
            meta["external_device_binding"]["sha256"], binding_sha
        )
        self.assertEqual(
            meta["evidence"]["external_device_binding_sha256"], binding_sha
        )
        self.assertNotIn("hardware_verified", json.dumps(meta))

    def test_wrong_device_binding_sha_is_rejected_before_loader(self) -> None:
        binding_path, _ = self._write_device_binding()
        exc, judge, loader, _ = self._expect_rejected(
            _base_args(self.env, self.out, self.cache)
            + [
                "--device-binding-file",
                str(binding_path),
                "--expected-device-binding-sha256",
                "0" * 64,
            ]
        )
        self.assertIn("SHA-256 mismatch", str(exc))
        loader.assert_not_called()
        self.assertEqual(judge.calls, [])
        self.assertFalse(self.out.exists())

    def test_device_binding_missing_field_is_rejected_before_loader(self) -> None:
        document = self._device_binding_document()
        del document["host"]
        binding_path, binding_sha = self._write_device_binding(document)
        exc, judge, loader, _ = self._expect_rejected(
            _base_args(self.env, self.out, self.cache)
            + [
                "--device-binding-file",
                str(binding_path),
                "--expected-device-binding-sha256",
                binding_sha,
            ]
        )
        self.assertIn("host", str(exc))
        loader.assert_not_called()
        self.assertEqual(judge.calls, [])
        self.assertFalse(self.out.exists())

    def test_device_binding_relative_path_is_rejected_before_loader(self) -> None:
        self._write_device_binding()
        exc, judge, loader, _ = self._expect_rejected(
            _base_args(self.env, self.out, self.cache)
            + [
                "--device-binding-file",
                "device.json",
                "--expected-device-binding-sha256",
                "0" * 64,
            ]
        )
        self.assertIn("must be absolute", str(exc))
        loader.assert_not_called()
        self.assertEqual(judge.calls, [])
        self.assertFalse(self.out.exists())

    def test_half_device_binding_pair_is_rejected_before_loader(self) -> None:
        binding_path, binding_sha = self._write_device_binding()
        cases = (
            ["--device-binding-file", str(binding_path)],
            ["--expected-device-binding-sha256", binding_sha],
        )
        for extra in cases:
            with self.subTest(extra=extra[0]):
                exc, judge, loader, _ = self._expect_rejected(
                    _base_args(self.env, self.out, self.cache) + extra
                )
                self.assertIn("must be provided together", str(exc))
                loader.assert_not_called()
                self.assertEqual(judge.calls, [])
                self.assertFalse(self.out.exists())

    def test_direct_success_writes_run_json_and_provenance(self) -> None:
        candidate = self.base / "candidate.py"
        candidate.write_text("# direct success\n", encoding="utf-8")
        judge = _ScriptedJudge([_PASS])
        stdout = io.StringIO()
        with (
            _active(*_patched_synthetic(self.env, judge)),
            contextlib.redirect_stdout(stdout),
        ):
            code = main(
                _base_args(self.env, self.out, self.cache)
                + ["--candidate", str(candidate)]
            )
        self.assertEqual(code, 0)
        payload = json.loads((self.out / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["workflow"], "kb-musa-direct")
        self.assertEqual(payload["benchmark_family"], "kb_musa")
        self.assertEqual(payload["leaderboard"], ["root"])
        node = payload["nodes"]["root"]
        self.assertTrue(node["correct"])
        # The fake official report is 0.25 ms / 0.5 ms; run.json stores seconds.
        self.assertEqual(node["runtime"], 0.00025)
        self.assertEqual(node["score"], 0.00025)
        self.assertEqual(node["reference_runtime"], 0.0005)
        self.assertEqual(node["speedup"], 2.0)
        self.assertEqual(
            node["reference_runtimes"],
            {"kb_musa_official_musa_event": 0.0005},
        )
        self.assertEqual(
            node["primary_reference"], "kb_musa_official_musa_event"
        )
        self.assertEqual(
            payload["reference_runtimes"],
            {"kb_musa_official_musa_event": 0.0005},
        )
        self.assertEqual(
            payload["speedups"], {"kb_musa_official_musa_event": 2.0}
        )
        # CLI display goes through shorten_runtime: 0.00025 s -> 250.0 us.
        self.assertIn("runtime=250.0 us", stdout.getvalue())
        meta = payload["run_meta"]
        self.assertTrue(meta["direct_candidate"])
        self.assertFalse(meta["model_invoked"])
        self.assertEqual(meta["provider"]["providers"], [])
        self.assertEqual(meta["attempts"]["count"], 1)
        self.assertEqual(meta["evidence"]["hardware"], "hardware_pending")
        self.assertEqual(meta["evidence"]["device_identity"], "not_recorded")
        self.assertEqual(meta["judge_transport"], "test_injected")
        self.assertEqual(meta["requested_settings"]["profile"], "official_default")
        self.assertEqual(meta["requested_settings"]["input_trials"], 2)
        self.assertEqual(
            (self.out / "best_code.py").read_text(encoding="utf-8"),
            "# direct success\n",
        )
        records = [
            json.loads(line)
            for line in (self.out / "judge_attempts.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["judge_transport"], "test_injected")
        self.assertEqual(records[0]["requested_settings"]["profile"], "official_default")
        self.assertEqual(records[0]["judge"]["official_settings"]["input_trials"], 2)
        self.assertTrue(records[0]["judge"]["settings_verified"])
        # The attempt provenance keeps the official millisecond values and speedup.
        self.assertEqual(records[0]["judge"]["candidate_median_event_ms"], 0.25)
        self.assertEqual(records[0]["judge"]["reference_median_event_ms"], 0.5)
        self.assertEqual(records[0]["judge"]["speedup"], 2.0)
        # The persisted evaluation record is already in seconds.
        self.assertEqual(records[0]["evaluation"]["runtime"], 0.00025)
        self.assertEqual(records[0]["evaluation"]["score"], 0.00025)
        self.assertEqual(records[0]["evaluation"]["reference_runtime"], 0.0005)
        self.assertEqual(
            records[0]["evaluation"]["reference_runtimes"],
            {"kb_musa_official_musa_event": 0.0005},
        )
        self.assertEqual(
            Path(records[0]["candidate_path"]).read_text(encoding="utf-8"),
            "# direct success\n",
        )
        self.assertEqual(judge.candidate_texts, ["# direct success\n"])
        self.assertEqual(
            Path(judge.calls[0].candidate_path).read_text(encoding="utf-8"),
            "# direct success\n",
        )

    def test_empty_existing_output_directory_is_accepted(self) -> None:
        self.out.mkdir()
        candidate = self.base / "candidate.py"
        candidate.write_text("# empty output run\n", encoding="utf-8")
        judge = _ScriptedJudge([_PASS])
        with _active(*_patched_synthetic(self.env, judge)):
            code = main(
                _base_args(self.env, self.out, self.cache)
                + ["--candidate", str(candidate)]
            )
        self.assertEqual(code, 0)
        self.assertTrue((self.out / "run.json").is_file())

    def test_direct_failure_keeps_candidate_and_official_feedback(self) -> None:
        candidate = self.base / "candidate.py"
        candidate.write_text("# direct failure\n", encoding="utf-8")
        judge = _ScriptedJudge([_FAIL_COMPILE])
        with _active(*_patched_synthetic(self.env, judge)):
            code = main(
                _base_args(self.env, self.out, self.cache)
                + ["--candidate", str(candidate)]
            )
        self.assertEqual(code, 0)
        payload = json.loads((self.out / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["workflow"], "kb-musa-direct")
        self.assertEqual(payload["leaderboard"], [])
        node = payload["nodes"]["root"]
        self.assertFalse(node["correct"])
        self.assertIsNone(node["score"])
        self.assertIsNone(node["speedup"])
        loaded = load_run(self.out / "run.json")
        self.assertEqual(loaded.nodes["root"].score, float("inf"))
        meta = payload["run_meta"]
        self.assertEqual(meta["attempts"]["count"], 1)
        record = meta["attempts"]["records"][0]
        self.assertFalse(record["passed"])
        self.assertEqual(record["failure_stage"], "compile")
        self.assertEqual(record["failure_type"], "fake_compile_failure")
        self.assertTrue(Path(record["candidate_path"]).is_file())
        self.assertTrue(Path(record["result_path"]).is_file())
        self.assertEqual(
            (self.out / "best_code.py").read_text(encoding="utf-8"),
            "# direct failure\n",
        )

    def test_generation_uses_real_workflow_and_repairs(self) -> None:
        provider = _ScriptedKbProvider()
        judge = _ScriptedJudge([_FAIL_COMPILE, _FAIL_COMPILE, _PASS])
        with _active(*_patched_synthetic(self.env, judge, provider)):
            code = main(
                _base_args(self.env, self.out, self.cache)
                + ["--max-attempts", "2"]
            )
        self.assertEqual(code, 0)
        self.assertEqual(provider.plan_calls, 1)
        self.assertEqual(provider.code_calls, 1)
        self.assertEqual(provider.debug_calls, 1)
        self.assertEqual(len(judge.calls), 3)
        payload = json.loads((self.out / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["workflow"], "stark")
        self.assertEqual(payload["benchmark_family"], "kb_musa")
        best = payload["nodes"][payload["best_node_id"]]
        self.assertTrue(best["correct"])
        # The same official 0.25 ms / 0.5 ms fixture is persisted as seconds.
        self.assertEqual(best["runtime"], 0.00025)
        self.assertEqual(best["score"], 0.00025)
        self.assertEqual(best["reference_runtime"], 0.0005)
        self.assertEqual(best["speedup"], 2.0)
        self.assertEqual(
            best["reference_runtimes"],
            {"kb_musa_official_musa_event": 0.0005},
        )
        meta = payload["run_meta"]
        self.assertEqual(meta["attempts"]["count"], 3)

        self.assertTrue(meta["provider_invoked"])
        self.assertFalse(meta["model_invoked"])
        self.assertEqual(
            meta["provider"]["providers"][0]["profile"], "fake-kb-provider"
        )
        self.assertEqual(
            meta["provider"]["provider_name"], "mock"
        )
        records = meta["attempts"]["records"]
        self.assertEqual([item["attempt"] for item in records], [1, 2, 3])
        self.assertFalse(records[0]["passed"])
        self.assertFalse(records[1]["passed"])
        self.assertTrue(records[2]["passed"])
        # The provenance summary keeps the official millisecond medians.
        self.assertEqual(records[2]["candidate_median_event_ms"], 0.25)
        self.assertEqual(records[2]["reference_median_event_ms"], 0.5)
        self.assertEqual(records[2]["speedup"], 2.0)
        self.assertEqual(records[2]["score"], 0.00025)
        self.assertEqual(
            len({item["candidate_path"] for item in records}), 3
        )
        for record, candidate_text in zip(records, judge.candidate_texts):
            self.assertEqual(
                Path(record["candidate_path"]).read_text(encoding="utf-8"),
                candidate_text,
            )
            self.assertEqual(
                record["candidate_sha256"],
                _sha256_bytes(candidate_text.encode("utf-8")),
            )

    def test_generation_writes_http_usage_to_its_own_output(self) -> None:
        from src.experiment.resource_cost import http_attempt

        class MeteredProvider(_ScriptedKbProvider):
            def propose_plan(self, task, node, context):
                with http_attempt("test-model") as event:
                    event.update({"input_tokens": 30, "output_tokens": 10, "total_tokens": 40})
                return super().propose_plan(task, node, context)

        provider = MeteredProvider()
        judge = _ScriptedJudge([_FAIL_COMPILE, _FAIL_COMPILE, _PASS])
        old_log = os.environ.get("PYRAMID_COST_LOG")
        with _active(*_patched_synthetic(self.env, judge, provider)):
            self.assertEqual(main(_base_args(self.env, self.out, self.cache)
                                  + ["--max-attempts", "2"]), 0)
        self.assertEqual(os.environ.get("PYRAMID_COST_LOG"), old_log)
        self.assertTrue((self.out / "cost_http.jsonl").is_file())
        meta = json.loads((self.out / "run.json").read_text(encoding="utf-8"))["run_meta"]
        self.assertEqual(meta["tokens"]["requests"], 1)
        self.assertEqual(meta["tokens"]["total_tokens"], 40)
        self.assertEqual(meta["tokens"]["accounting_status"], "complete")
        self.assertIsNone(meta["cost_cny"])
        self.assertEqual(meta["cost_reason"], "price_unavailable")

    def test_deliberation_cost_log_before_first_judge_is_accepted(self) -> None:
        from src.experiment.resource_cost import http_attempt

        class MeteredDeliberation:
            last_events = []

            def run(self, task, config):
                with http_attempt("test-deliberation-model") as event:
                    event.update({"input_tokens": 12, "output_tokens": 8,
                                  "total_tokens": 20})
                return None

            def close(self):
                pass

        provider = _ScriptedKbProvider()
        judge = _ScriptedJudge([_FAIL_COMPILE, _FAIL_COMPILE, _PASS])
        with _active(*_patched_synthetic(self.env, judge, provider),
                     mock.patch("src.cli._build_musa_deliberation_runner",
                                return_value=MeteredDeliberation())):
            self.assertEqual(main(_base_args(self.env, self.out, self.cache)
                                  + ["--max-attempts", "2", "--deliberation"]), 0)
        self.assertEqual(len(judge.calls), 3)
        meta = json.loads((self.out / "run.json").read_text(encoding="utf-8"))["run_meta"]
        self.assertEqual(meta["tokens"]["requests"], 1)
        self.assertEqual(meta["tokens"]["total_tokens"], 20)
        self.assertTrue((self.out / "cost_http.jsonl").is_file())

    def test_model_without_http_records_has_unknown_cost(self) -> None:
        from types import SimpleNamespace

        provider = _ScriptedKbProvider()
        provider.config = SimpleNamespace(model="test-model")
        judge = _ScriptedJudge([_FAIL_COMPILE, _FAIL_COMPILE, _PASS])
        with _active(*_patched_synthetic(self.env, judge, provider)):
            self.assertEqual(main(_base_args(self.env, self.out, self.cache)
                                  + ["--max-attempts", "2"]), 0)
        meta = json.loads((self.out / "run.json").read_text(encoding="utf-8"))["run_meta"]
        self.assertEqual(meta["tokens"]["accounting_status"], "no_http_records")
        self.assertIsNone(meta["cost_cny"])
        self.assertEqual(meta["cost_reason"], "no_http_records_for_model_provider")

    def test_phase_two_records_root_revalidation_and_phase_one_run(self) -> None:
        provider = _ScriptedKbProvider()
        judge = _ScriptedJudge([_FAIL_COMPILE, _FAIL_COMPILE, _PASS, _PASS, _PASS])
        with _active(*_patched_synthetic(self.env, judge, provider)):
            self.assertEqual(main(_base_args(self.env, self.out, self.cache) + [
                "--max-attempts", "3", "--phase-two-split-attempts", "2",
            ]), 0)
        self.assertEqual(len(judge.calls), 5)
        payload = json.loads((self.out / "run.json").read_text(encoding="utf-8"))
        meta = payload["run_meta"]
        self.assertEqual(meta["phase_transition"]["status"], "rerooted")
        self.assertEqual(meta["phase_transition"]["diagnostics_status"], "unavailable")
        self.assertEqual(meta["attempts"]["count"], 5)
        self.assertTrue((self.out / "phase1" / "run.json").is_file())
        self.assertEqual(payload["nodes"]["root"]["code"],
                         json.loads((self.out / "phase1" / "run.json").read_text(encoding="utf-8"))
                         ["nodes"][meta["phase_transition"]["phase1_best_node_id"]]["code"])

    def test_generation_all_failure_keeps_real_candidate_and_infinite_score(self) -> None:
        provider = _ScriptedKbProvider()
        judge = _ScriptedJudge([_FAIL_COMPILE])
        with _active(*_patched_synthetic(self.env, judge, provider)):
            code = main(
                _base_args(self.env, self.out, self.cache)
                + ["--max-attempts", "2"]
            )
        self.assertEqual(code, 0)
        payload = json.loads((self.out / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["leaderboard"], [])
        self.assertFalse(payload["submitted_is_root"])
        best = payload["nodes"][payload["best_node_id"]]
        self.assertFalse(best["correct"])
        self.assertIsNone(best["score"])
        self.assertIsNone(best["speedup"])
        meta = payload["run_meta"]
        self.assertEqual(meta["attempts"]["count"], 3)
        self.assertEqual(meta["submission_reason"], "best_parseable_failure")
        self.assertTrue(
            all(item["passed"] is False for item in meta["attempts"]["records"])
        )
        loaded = load_run(self.out / "run.json")
        self.assertEqual(loaded.nodes[loaded.best_node_id].score, float("inf"))
        self.assertTrue((self.out / "best_code.py").is_file())


if __name__ == "__main__":
    unittest.main()
