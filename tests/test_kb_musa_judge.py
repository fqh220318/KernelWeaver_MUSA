"""Static/cpu tests for the fail-closed KB-MUSA official-judge adapter.

Every subprocess in this module is either a synthetic KB-MUSA checkout whose
``scripts/evaluate_musa_candidate.py`` is a controlled fake runner, or a mocked
``subprocess.run`` for the real-checkout input-binding test.  The real
colleague runner, torch, torch_musa, any device runtime and any model API are
never invoked.  The real-checkout class fails (never skips) when the CHECKS
environment roots are missing.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import os
import subprocess
import sys
import tempfile
import unittest
import uuid
from dataclasses import replace
from pathlib import Path
from unittest import mock

from src.evaluation.kb_musa_candidate import build_kb_musa_candidate_task
from src.evaluation.kb_musa_judge import (
    PRIMARY_REFERENCE,
    KbMusaJudgeConfig,
    KbMusaJudgeError,
    kb_musa_judge_to_evaluation_result,
    run_kb_musa_judge,
)
from src.evaluation.kb_musa_source import (
    KbMusaSourceInventory,
    KbMusaSourceTask,
    load_kb_musa_source_inventory,
)
from src.models import TaskSpec
from src.utils import shorten_runtime

_REAL_KB_COMMIT = "1954875805b1e5c324848b82f1da9d37fe52b813"
_REAL_AUDIT_SHA256 = "6048031d9d2619fd9fa02de338f623f245b2fbd4361fec17e55303ce63ed135b"
_REAL_RUNNER_SHA256 = "b9921d0c01b0ee10d1b08dc6303eabf45d6f6092e7ef706fc58af50291caf927"
_REAL_IMPL_SHA256 = "0892f453d521d5be15c8612782b2d0c4ae29ef36941fa5ecd0eac8e9fb4d104e"
_REAL_TASK = (1, 19)
_REAL_SUBPROCESS_RUN = subprocess.run
_MISSING = object()

_FAKE_RUNNER = r'''"""Controlled fake KB-MUSA runner used only by adapter unit tests.

It implements the observable official CLI surface needed by the adapter:
it refuses an existing output directory, creates the fresh output directory,
writes only this invocation's result.json/probe, and never imports torch,
torch_musa, kernelbench or any device runtime.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def candidate_sha256(path):
    return hashlib.sha256(
        Path(path).read_text(encoding="utf-8").encode("utf-8")
    ).hexdigest()


def option(name):
    return sys.argv[sys.argv.index(name) + 1]


def main():
    output = Path(option("--output-dir"))
    if os.path.lexists(output):
        print("fake runner: output directory already exists", file=sys.stderr, flush=True)
        return 98
    output.mkdir(parents=True)
    probe = {
        "argv": list(sys.argv),
        "cwd": os.getcwd(),
        "pythonpath": os.environ.get("PYTHONPATH"),
        "python_dont_write_bytecode": bool(sys.flags.dont_write_bytecode),
        "output_existed_before": False,
        "output_dir": str(output),
        "python": sys.executable,
    }
    (output / "fake_probe.json").write_text(
        json.dumps(probe, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    scenario_path = os.environ.get("KB_JUDGE_FAKE_SCENARIO")
    scenario = {}
    if scenario_path:
        scenario = json.loads(Path(scenario_path).read_text(encoding="utf-8"))
    sys.stdout.write(scenario.get("stdout", ""))
    sys.stderr.write(scenario.get("stderr", ""))
    sys.stdout.flush()
    sys.stderr.flush()
    sleep_seconds = scenario.get("sleep_seconds", 0)
    if sleep_seconds:
        time.sleep(float(sleep_seconds))
    raw_result = scenario.get("raw_result")
    if raw_result is not None:
        (output / "result.json").write_text(raw_result, encoding="utf-8")
        return int(scenario.get("returncode", 0))
    if scenario.get("omit_result"):
        return int(scenario.get("returncode", 0))
    root = Path(option("--root"))
    level_text, problem_text = option("--task").split(":", 1)
    level, problem_id = int(level_text), int(problem_text)
    manifest = json.loads(
        (root / "docs" / "task_manifest.json").read_text(encoding="utf-8")
    )
    entry = None
    for candidate_entry in manifest["tasks"]:
        if (
            candidate_entry["level"] == level
            and candidate_entry["problem_id"] == problem_id
        ):
            entry = candidate_entry
            break
    if entry is None:
        raise SystemExit("fake runner: task not found in docs/task_manifest.json")
    candidate_path = Path(option("--candidate"))
    result = {
        "schema_version": 1,
        "status": "correct",
        "correct": True,
        "compiled": True,
        "loaded": True,
        "candidate_static_valid": True,
        "timing_method": "musa_event",
        "level": level,
        "problem_id": problem_id,
        "source_sha256": entry["source_sha256"],
        "candidate_sha256": candidate_sha256(candidate_path),
        "reference_audit_sha256": sha256(option("--reference-audit-manifest")),
        "reference_audit_status": "supported",
        "candidate_median_event_ms": 1.25,
        "reference_median_event_ms": 2.5,
        "speedup": 2.0,
        "custom_op_call_count": {"kb_musa_fake_forward": 4},
        "settings": {
            "input_trials": int(option("--input-trials")),
            "warmup": int(option("--warmup")),
            "repeats": int(option("--repeats")),
            "max_jobs": int(option("--max-jobs")),
            "seed": int(option("--seed")),
            "atol": float(option("--atol")),
            "rtol": float(option("--rtol")),
            "compile_timeout": float(option("--compile-timeout")),
            "worker_timeout": float(option("--worker-timeout")),
            "boundary_cases": "--boundary-cases" in sys.argv,
        },
        "runtime": {
            "python": sys.version.split()[0],
            "torch": "fake-torch",
            "torch_musa": "fake-torch-musa",
            "device": "musa:0",
            "device_name": "Controlled Fake MUSA Device",
            "torchada_imported": False,
        },
        "trials": [],
    }
    for key in scenario.get("drop", []):
        result.pop(key, None)
    result.update(scenario.get("overrides", {}))
    (output / "result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=True) + "\n",
        encoding="utf-8",
    )
    mutate = scenario.get("mutate_candidate")
    if mutate is not None:
        Path(option("--candidate")).write_text(mutate, encoding="utf-8")
    return int(scenario.get("returncode", 0))


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, document: object) -> None:
    path.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _make_synthetic_checkout(
    base: Path,
) -> tuple[Path, Path, Path, str]:
    kb_root = base / "kb"
    scripts = kb_root / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "evaluate_musa_candidate.py").write_text(
        _FAKE_RUNNER, encoding="utf-8"
    )
    implementation = kb_root / "src" / "kernelbench" / "candidate_eval.py"
    implementation.parent.mkdir(parents=True)
    implementation.write_text(
        '"""Controlled fake candidate_eval implementation for adapter tests."""\n',
        encoding="utf-8",
    )
    source = kb_root / "KernelBench" / "level1" / "1_fake.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        '"""Controlled fake KB-MUSA problem source; never executed."""\n',
        encoding="utf-8",
    )
    task_manifest = {
        "schema_version": 1,
        "scope": "synthetic KW-KBM-03 adapter fixture",
        "tasks": [
            {
                "level": 1,
                "problem_id": 1,
                "path": "KernelBench/level1/1_fake.py",
                "source_sha256": _sha256(source),
            }
        ],
    }
    docs = kb_root / "docs"
    docs.mkdir()
    _write_json(docs / "task_manifest.json", task_manifest)

    audit_manifest = {
        "complete": True,
        "schema_version": 1,
        "results": [
            {
                "level": 1,
                "problem_id": 1,
                "source_sha256": _sha256(source),
                "status": "supported",
                "fallback_check": {"status": "no_observed_cpu_fallback"},
            }
        ],
        "status_counts": {"supported": 1, "unsupported": 0},
    }
    audit = base / "audit" / "manifest.json"
    audit.parent.mkdir()
    _write_json(audit, audit_manifest)

    subprocess.run(["git", "init", "-q", str(kb_root)], check=True)
    subprocess.run(
        ["git", "-C", str(kb_root), "config", "user.email", "kw-kbm03@example.invalid"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(kb_root), "config", "user.name", "KW KBM-03 Test"],
        check=True,
    )
    subprocess.run(["git", "-C", str(kb_root), "add", "-A"], check=True)
    subprocess.run(
        ["git", "-C", str(kb_root), "commit", "-q", "-m", "synthetic KB-MUSA checkout"],
        check=True,
    )
    commit = subprocess.run(
        ["git", "-C", str(kb_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return kb_root.resolve(), source.resolve(), audit.resolve(), commit


class _FakeCheckoutCase(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory(prefix="kw_kbm03_fake_")
        self.addCleanup(self._temp.cleanup)
        self.base = Path(self._temp.name)
        self.kb_root, self.source, self.audit, self.commit = _make_synthetic_checkout(
            self.base
        )
        self.candidate = self.base / "candidate.py"
        self.candidate.write_text(
            '"""Controlled candidate file for adapter tests."""\n', encoding="utf-8"
        )
        self.output_root = self.base / "output"
        self.cache_root = self.base / "cache"
        self.scenario_path = self.base / "scenario.json"
        self.task_manifest = self.kb_root / "docs" / "task_manifest.json"
        self.runner_path = self.kb_root / "scripts" / "evaluate_musa_candidate.py"
        self.implementation_path = (
            self.kb_root / "src" / "kernelbench" / "candidate_eval.py"
        )
        self.runner_sha = _sha256(self.runner_path)
        self.implementation_sha = _sha256(self.implementation_path)
        self.task = KbMusaSourceTask(
            level=1,
            problem_id=1,
            source_path=self.source,
            source_sha256=_sha256(self.source),
            audit_status="supported",
            eligible=True,
        )
        self.inventory = KbMusaSourceInventory(
            kb_root=self.kb_root,
            kb_commit=self.commit,
            task_manifest_path=self.task_manifest,
            task_manifest_sha256=_sha256(self.task_manifest),
            audit_manifest_path=self.audit,
            audit_manifest_sha256=_sha256(self.audit),
            tasks=(self.task,),
            eligible_tasks=(self.task,),
            excluded_tasks=(),
        )

    def _config(self, **overrides: object) -> KbMusaJudgeConfig:
        values: dict[str, object] = {
            "inventory": self.inventory,
            "candidate_path": self.candidate,
            "output_root": self.output_root,
            "cache_root": self.cache_root,
            "python_executable": sys.executable,
            "timeout_seconds": 10.0,
            "expected_runner_sha256": self.runner_sha,
            "expected_candidate_eval_sha256": self.implementation_sha,
            "level": 1,
            "problem_id": 1,
            "compile_timeout_seconds": 2.0,
            "worker_timeout_seconds": 2.0,
        }
        values.update(overrides)
        return KbMusaJudgeConfig(**values)  # type: ignore[arg-type]

    def _write_scenario(self, scenario: dict[str, object] | None) -> None:
        payload: dict[str, object] = {
            "stdout": "fake-stdout\n",
            "stderr": "fake-stderr\n",
        }
        payload.update(scenario or {})
        _write_json(self.scenario_path, payload)

    def _invoke(
        self,
        scenario: dict[str, object] | None = None,
        *,
        extra_env: dict[str, str] | None = None,
        **overrides: object,
    ):
        self._write_scenario(scenario)
        environment = {"KB_JUDGE_FAKE_SCENARIO": str(self.scenario_path)}
        if extra_env:
            environment.update(extra_env)
        with mock.patch.dict(os.environ, environment, clear=False):
            return run_kb_musa_judge(self._config(**overrides))

    def _probe(self, result) -> dict[str, object]:
        return json.loads(
            (result.invocation_dir / "fake_probe.json").read_text(encoding="utf-8")
        )

    def _mapped(self, result):
        return kb_musa_judge_to_evaluation_result(result)

    def _assert_no_invocations(self, root: Path | None = None) -> None:
        target = root if root is not None else self.output_root
        if target.exists():
            self.assertEqual(list(target.glob("invocation-*")), [])

    def _task_spec(self, **overrides: object) -> TaskSpec:
        values: dict[str, object] = {
            "name": "kw-kbm03-fake-task",
            "description": "controlled adapter test task",
            "source_code": "",
            "reference_code": "",
            "function_name": "forward",
            "reference_function_name": "forward",
            "test_cases": [],
            "benchmark_cases": [],
            "tags": ["kb_musa"],
            "benchmark_family": "kb_musa",
            "entry_kind": "callable",
            "level": 1,
            "problem_id": 1,
            "backend": "musa",
            "source_origin": str(self.source),
        }
        values.update(overrides)
        return TaskSpec(**values)  # type: ignore[arg-type]


class SuccessContractTests(_FakeCheckoutCase):
    def test_success_contract_argv_cwd_env_fresh_dir_and_mapping(self) -> None:
        judge = self._invoke()
        self.assertTrue(judge.passed, judge.contract_errors)
        self.assertEqual(judge.failure_stage, "none")
        self.assertIsNone(judge.failure_type)
        self.assertTrue(judge.compile_ok)
        self.assertEqual(judge.contract_errors, ())

        self.assertEqual(judge.level, 1)
        self.assertEqual(judge.problem_id, 1)
        self.assertEqual(judge.kb_root, self.kb_root)
        self.assertEqual(judge.kb_commit, self.commit)
        self.assertEqual(judge.source_path, self.source)
        self.assertEqual(judge.source_sha256, _sha256(self.source))
        self.assertEqual(judge.candidate_path, self.candidate.resolve())
        self.assertEqual(judge.candidate_sha256, _sha256(self.candidate))
        self.assertEqual(judge.audit_manifest_sha256, _sha256(self.audit))
        self.assertEqual(judge.task_manifest_sha256, _sha256(self.task_manifest))
        self.assertEqual(judge.runner_sha256, self.runner_sha)
        self.assertEqual(judge.candidate_eval_sha256, self.implementation_sha)
        self.assertEqual(judge.runner_path, self.runner_path)
        self.assertEqual(judge.candidate_eval_path, self.implementation_path)

        self.assertEqual(judge.output_root, self.output_root.resolve())
        self.assertEqual(judge.invocation_dir.parent, judge.output_root)
        self.assertTrue(judge.invocation_dir.name.startswith("invocation-"))
        self.assertEqual(judge.result_path, judge.invocation_dir / "result.json")
        self.assertTrue(judge.result_path.is_file())
        self.assertEqual(judge.report_sha256, _sha256(judge.result_path))
        self.assertFalse(judge.timed_out)
        self.assertEqual(judge.returncode, 0)
        self.assertEqual(judge.timeout_seconds, 10.0)
        self.assertEqual(judge.compile_timeout_seconds, 2.0)
        self.assertEqual(judge.worker_timeout_seconds, 2.0)
        self.assertEqual(
            judge.custom_op_call_count, {"kb_musa_fake_forward": 4}
        )
        self.assertEqual(judge.reference_median_event_ms, 2.5)
        self.assertEqual(judge.candidate_median_event_ms, 1.25)
        self.assertEqual(judge.speedup, 2.0)
        self.assertIn("fake-stdout", judge.stdout_tail)
        self.assertIn("fake-stderr", judge.stderr_tail)

        self.assertTrue(os.path.samefile(judge.command[0], sys.executable))
        self.assertEqual(judge.command[1], "-B")
        expected_flags = {
            "--root": str(judge.kb_root),
            "--task": "1:1",
            "--candidate": str(judge.candidate_path),
            "--reference-audit-manifest": str(judge.audit_manifest_path),
            "--output-dir": str(judge.invocation_dir),
            "--cache-root": str(judge.cache_root),
            "--compile-timeout": "2.0",
            "--worker-timeout": "2.0",
            "--max-jobs": "2",
            "--input-trials": "2",
            "--warmup": "2",
            "--repeats": "5",
            "--seed": "0",
            "--atol": "0.001",
            "--rtol": "0.001",
        }
        for flag, value in expected_flags.items():
            self.assertIn(flag, judge.command)
            self.assertEqual(judge.command[judge.command.index(flag) + 1], value)
        self.assertNotIn("--boundary-cases", judge.command)
        for legacy in ("--task-dir", "--submission", "--backend", "--build-dir", "--output"):
            self.assertNotIn(legacy, judge.command)
        self.assertEqual(judge.cwd, judge.kb_root)
        self.assertEqual(judge.child_pythonpath, str(judge.kb_root / "src"))
        self.assertTrue(judge.settings_verified)
        self.assertEqual(
            judge.requested_settings,
            {
                "input_trials": 2,
                "warmup": 2,
                "repeats": 5,
                "max_jobs": 2,
                "seed": 0,
                "atol": 0.001,
                "rtol": 0.001,
                "boundary_cases": False,
                "compile_timeout": 2.0,
                "worker_timeout": 2.0,
            },
        )
        self.assertEqual(judge.official_settings, judge.requested_settings)
        self.assertIs(judge.boundary_cases_reported, False)

        probe = self._probe(judge)
        self.assertEqual(Path(str(probe["argv"][0])), judge.runner_path)
        self.assertEqual(Path(str(probe["cwd"])), judge.kb_root)
        self.assertEqual(probe["pythonpath"], str(judge.kb_root / "src"))
        self.assertTrue(probe["python_dont_write_bytecode"])
        self.assertFalse(probe["output_existed_before"])
        self.assertEqual(Path(str(probe["output_dir"])), judge.invocation_dir)
        self.assertTrue(os.path.samefile(str(probe["python"]), judge.command[0]))
        for flag, value in expected_flags.items():
            self.assertIn(flag, probe["argv"])
            self.assertEqual(probe["argv"][probe["argv"].index(flag) + 1], value)
        self.assertNotIn("--boundary-cases", probe["argv"])

        evaluation = self._mapped(judge)
        self.assertTrue(evaluation.compile_ok)
        self.assertTrue(evaluation.correct)
        self.assertEqual(evaluation.failure_stage, "none")
        self.assertIsNone(evaluation.failure_type)
        # The fake official report gives 1.25 ms / 2.5 ms; KW common fields are seconds.
        self.assertEqual(evaluation.runtime, 0.00125)
        self.assertEqual(evaluation.score, 0.00125)
        self.assertEqual(evaluation.reference_runtime, 0.0025)
        self.assertEqual(evaluation.speedup, 2.0)
        self.assertEqual(evaluation.primary_reference, PRIMARY_REFERENCE)
        self.assertEqual(
            evaluation.reference_runtimes, {PRIMARY_REFERENCE: 0.0025}
        )
        self.assertEqual(evaluation.speedups, {PRIMARY_REFERENCE: 2.0})
        # shorten_runtime takes seconds and renders microseconds: 0.00125 s -> 1250 us.
        self.assertEqual(shorten_runtime(evaluation.runtime), "1250.0 us")
        self.assertEqual(shorten_runtime(evaluation.reference_runtime), "2500.0 us")
        # Official millisecond provenance and the report SHA stay untouched.
        self.assertEqual(judge.candidate_median_event_ms, 1.25)
        self.assertEqual(judge.reference_median_event_ms, 2.5)
        self.assertEqual(judge.official_result["candidate_median_event_ms"], 1.25)
        self.assertEqual(judge.official_result["reference_median_event_ms"], 2.5)
        self.assertEqual(judge.official_result["speedup"], 2.0)
        self.assertEqual(judge.speedup, 2.0)
        self.assertEqual(judge.report_sha256, _sha256(judge.result_path))
        joined_logs = "\n".join(evaluation.logs)
        self.assertIn(PRIMARY_REFERENCE, joined_logs)
        self.assertIn("kb_musa_official_runtime", joined_logs)
        self.assertIn("candidate_median_event_ms=1.25", joined_logs)
        self.assertNotIn("torch_eager", joined_logs)

    def test_crlf_candidate_matches_official_text_normalisation(self) -> None:
        self.candidate.write_bytes(
            b'"""candidate with CRLF newlines"""\r\nvalue = 1\r\n'
        )
        judge = self._invoke()
        self.assertTrue(judge.passed, judge.contract_errors)
        normalised = hashlib.sha256(
            self.candidate.read_text(encoding="utf-8").encode("utf-8")
        ).hexdigest()
        raw = hashlib.sha256(self.candidate.read_bytes()).hexdigest()
        self.assertEqual(judge.candidate_sha256, normalised)
        self.assertNotEqual(normalised, raw)

    def test_task_spec_selection_succeeds(self) -> None:
        judge = self._invoke(task=self._task_spec(), level=None, problem_id=None)
        self.assertTrue(judge.passed, judge.contract_errors)
        self.assertEqual(judge.level, 1)
        self.assertEqual(judge.problem_id, 1)
        self.assertEqual(judge.source_path, self.source)

    def test_parent_environment_does_not_override_explicit_binding(self) -> None:
        legacy = self.base / "legacy" / "kernelbench"
        legacy.mkdir(parents=True)
        (legacy / "__init__.py").write_text("# legacy package\n", encoding="utf-8")
        judge = self._invoke(
            extra_env={
                "PYTHONPATH": str(legacy),
                "KB_MUSA_ROOT": "/nonexistent/kb",
                "KB_MUSA_AUDIT_MANIFEST": "/nonexistent/audit.json",
            }
        )
        self.assertTrue(judge.passed, judge.contract_errors)
        self.assertEqual(judge.kb_root, self.kb_root)
        probe = self._probe(judge)
        self.assertEqual(probe["pythonpath"], str(self.kb_root / "src"))
        self.assertEqual(Path(str(probe["cwd"])), self.kb_root)


class JudgeSettingsContractTests(_FakeCheckoutCase):
    def _settings(self) -> dict[str, object]:
        return {
            "input_trials": 2,
            "warmup": 2,
            "repeats": 5,
            "max_jobs": 2,
            "seed": 0,
            "atol": 0.001,
            "rtol": 0.001,
            "compile_timeout": 2.0,
            "worker_timeout": 2.0,
            "boundary_cases": False,
        }

    def _invoke_with_settings(self, settings: object):
        return self._invoke({"overrides": {"settings": settings}})

    def test_settings_missing_key_fails_closed(self) -> None:
        settings = self._settings()
        del settings["repeats"]
        judge = self._invoke_with_settings(settings)
        self.assertFalse(judge.passed)
        self.assertTrue(
            any("settings.repeats is missing" in error for error in judge.contract_errors),
            judge.contract_errors,
        )
        self.assertFalse(judge.settings_verified)

    def test_settings_wrong_values_fail_closed(self) -> None:
        cases = {
            "input_trials": 3,
            "warmup": 9,
            "repeats": 1,
            "max_jobs": 8,
            "seed": 1,
            "atol": 0.002,
            "rtol": 0.0005,
            "compile_timeout": 3.0,
            "worker_timeout": 4.0,
        }
        for key, value in cases.items():
            with self.subTest(key=key):
                settings = self._settings()
                settings[key] = value
                judge = self._invoke_with_settings(settings)
                self.assertFalse(judge.passed)
                self.assertTrue(
                    any(
                        f"settings.{key} does not match" in error
                        for error in judge.contract_errors
                    ),
                    judge.contract_errors,
                )

    def test_settings_non_finite_zero_negative_bool_fail_closed(self) -> None:
        cases: tuple[tuple[str, object], ...] = (
            ("input_trials", True),
            ("warmup", 0),
            ("repeats", -1),
            ("max_jobs", False),
            ("seed", True),
            ("seed", -1),
            ("atol", float("nan")),
            ("rtol", float("inf")),
            ("atol", 0.0),
            ("rtol", -1.0),
            ("compile_timeout", float("nan")),
            ("worker_timeout", 0.0),
            ("boundary_cases", 0),
        )
        for key, value in cases:
            with self.subTest(key=key, value=value):
                settings = self._settings()
                settings[key] = value
                judge = self._invoke_with_settings(settings)
                self.assertFalse(judge.passed)
                self.assertTrue(
                    any(
                        f"settings.{key}" in error
                        for error in judge.contract_errors
                    ),
                    judge.contract_errors,
                )

    def test_settings_not_an_object_fails_closed(self) -> None:
        judge = self._invoke_with_settings([])
        self.assertFalse(judge.passed)
        self.assertTrue(
            any("settings must be a JSON object" in error for error in judge.contract_errors)
        )

    def test_boundary_cases_mismatch_fails_closed(self) -> None:
        settings = self._settings()
        settings["boundary_cases"] = True
        judge = self._invoke_with_settings(settings)
        self.assertFalse(judge.passed)
        self.assertTrue(
            any(
                "settings.boundary_cases does not match" in error
                for error in judge.contract_errors
            )
        )

    def test_boundary_cases_absent_is_recorded_as_not_reported(self) -> None:
        settings = self._settings()
        del settings["boundary_cases"]
        judge = self._invoke_with_settings(settings)
        self.assertTrue(judge.passed, judge.contract_errors)
        self.assertTrue(judge.settings_verified)
        self.assertIsNone(judge.boundary_cases_reported)

    def test_boundary_cases_true_is_passed_and_verified(self) -> None:
        settings = self._settings()
        settings["boundary_cases"] = True
        judge = self._invoke(
            {"overrides": {"settings": settings}}, boundary_cases=True
        )
        self.assertTrue(judge.passed, judge.contract_errors)
        self.assertIn("--boundary-cases", judge.command)
        self.assertIn("--boundary-cases", self._probe(judge)["argv"])
        self.assertIs(judge.boundary_cases_reported, True)

    def test_explicit_smoke_settings_are_forwarded(self) -> None:
        judge = self._invoke(
            input_trials=1,
            warmup=1,
            repeats=3,
            max_jobs=1,
            seed=7,
            atol=0.001,
            rtol=0.001,
            boundary_cases=False,
        )
        self.assertTrue(judge.passed, judge.contract_errors)
        for flag, value in (
            ("--input-trials", "1"),
            ("--warmup", "1"),
            ("--repeats", "3"),
            ("--max-jobs", "1"),
            ("--seed", "7"),
            ("--atol", "0.001"),
            ("--rtol", "0.001"),
        ):
            self.assertEqual(judge.command[judge.command.index(flag) + 1], value)
        probe = self._probe(judge)
        for flag, value in (
            ("--input-trials", "1"),
            ("--warmup", "1"),
            ("--repeats", "3"),
            ("--max-jobs", "1"),
            ("--seed", "7"),
        ):
            self.assertEqual(probe["argv"][probe["argv"].index(flag) + 1], value)
        self.assertEqual(judge.requested_settings["input_trials"], 1)
        self.assertEqual(judge.requested_settings["seed"], 7)

    def test_extra_settings_keys_are_allowed(self) -> None:
        settings = self._settings()
        settings["future_official_field"] = "ignored"
        judge = self._invoke_with_settings(settings)
        self.assertTrue(judge.passed, judge.contract_errors)

    def test_failed_result_without_settings_keeps_original_failure(self) -> None:
        raw = json.dumps(
            {
                "schema_version": 1,
                "status": "failed",
                "correct": False,
                "compiled": False,
                "loaded": False,
                "failure_stage": "static",
                "failure_type": "candidate_static_rejection",
                "failure_message": "controlled early failure without settings",
            }
        )
        judge = self._invoke({"raw_result": raw, "returncode": 1})
        self.assertFalse(judge.passed)
        self.assertEqual(judge.failure_stage, "compile")
        self.assertEqual(judge.failure_type, "candidate_static_rejection")
        self.assertIsNone(judge.official_settings)
        self.assertFalse(judge.settings_verified)
        self.assertFalse(judge.compile_ok)

    def test_invalid_config_settings_fail_before_launch(self) -> None:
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
                with self.assertRaises(KbMusaJudgeError):
                    self._invoke(**{field: value})
                self._assert_no_invocations()


class FreshnessTests(_FakeCheckoutCase):
    def test_same_output_root_reuses_nothing(self) -> None:
        first = self._invoke(
            {
                "overrides": {
                    "candidate_median_event_ms": 1.0,
                    "reference_median_event_ms": 3.0,
                    "speedup": 3.0,
                }
            }
        )
        first_report = first.result_path.read_bytes()
        second = self._invoke(
            {
                "overrides": {
                    "candidate_median_event_ms": 5.0,
                    "reference_median_event_ms": 10.0,
                    "speedup": 2.0,
                }
            }
        )
        self.assertTrue(first.passed, first.contract_errors)
        self.assertTrue(second.passed, second.contract_errors)
        self.assertNotEqual(first.invocation_dir, second.invocation_dir)
        self.assertTrue(first.invocation_dir.is_dir())
        self.assertTrue(second.invocation_dir.is_dir())
        self.assertEqual(first.result_path.read_bytes(), first_report)
        self.assertEqual(second.candidate_median_event_ms, 5.0)
        self.assertEqual(
            json.loads(second.result_path.read_text(encoding="utf-8"))[
                "candidate_median_event_ms"
            ],
            5.0,
        )

    def test_stale_invocation_report_is_never_reused(self) -> None:
        self.output_root.mkdir(parents=True)
        stale_dir = self.output_root / "invocation-stale-report"
        stale_dir.mkdir()
        stale_result = stale_dir / "result.json"
        stale_payload = {
            "schema_version": 1,
            "status": "correct",
            "correct": True,
            "marker": "stale",
        }
        _write_json(stale_result, stale_payload)
        stale_bytes = stale_result.read_bytes()

        judge = self._invoke({"omit_result": True})
        self.assertFalse(judge.passed)
        self.assertNotEqual(judge.invocation_dir, stale_dir)
        self.assertEqual(stale_result.read_bytes(), stale_bytes)
        self.assertFalse(judge.result_path.exists())
        self.assertEqual(
            judge.failure_type, "kb_musa_judge_missing_result"
        )
        self.assertTrue(
            any("did not write" in error for error in judge.contract_errors)
        )

    def test_uuid_collision_skips_a_preexisting_invocation_path(self) -> None:
        self.output_root.mkdir(parents=True)
        first_uuid = uuid.UUID(int=1)
        second_uuid = uuid.UUID(int=2)
        stale_dir = self.output_root / f"invocation-{first_uuid.hex}"
        stale_dir.mkdir()
        with mock.patch(
            "src.evaluation.kb_musa_judge.uuid.uuid4",
            side_effect=[first_uuid, second_uuid],
        ):
            judge = self._invoke()
        self.assertTrue(judge.passed, judge.contract_errors)
        self.assertEqual(judge.invocation_dir.name, f"invocation-{second_uuid.hex}")
        self.assertEqual(list(stale_dir.iterdir()), [])


class FailureContractTests(_FakeCheckoutCase):
    @staticmethod
    def _failure_overrides(
        stage: str, failure_type: str, *, compiled: bool
    ) -> dict[str, object]:
        return {
            "status": "failed",
            "correct": False,
            "compiled": compiled,
            "loaded": False,
            "failure_stage": stage,
            "failure_type": failure_type,
            "failure_message": f"official {stage} failure",
        }

    def _assert_failure_mapping(
        self, judge, expected_stage: str, expected_type: str, compiled: bool
    ) -> None:
        self.assertFalse(judge.passed)
        self.assertEqual(judge.failure_stage, expected_stage)
        self.assertEqual(judge.failure_type, expected_type)
        self.assertEqual(judge.compile_ok, compiled)
        self.assertIsNone(judge.candidate_median_event_ms)
        self.assertIsNone(judge.reference_median_event_ms)
        self.assertIsNone(judge.speedup)
        evaluation = self._mapped(judge)
        self.assertFalse(evaluation.correct)
        self.assertEqual(evaluation.compile_ok, compiled)
        self.assertEqual(evaluation.failure_stage, expected_stage)
        self.assertEqual(evaluation.failure_type, expected_type)
        self.assertEqual(evaluation.score, float("inf"))
        self.assertIsNone(evaluation.runtime)
        self.assertIsNone(evaluation.reference_runtime)
        self.assertIsNone(evaluation.speedup)
        self.assertEqual(evaluation.primary_reference, PRIMARY_REFERENCE)
        self.assertIn(expected_type, "\n".join(evaluation.logs))

    def test_ordinary_runtime_failure(self) -> None:
        judge = self._invoke(
            {
                "returncode": 1,
                "overrides": self._failure_overrides(
                    "runtime", "candidate_worker_timeout", compiled=True
                ),
            }
        )
        self._assert_failure_mapping(
            judge, "runtime", "candidate_worker_timeout", True
        )
        self.assertEqual(judge.official_status, "failed")
        self.assertEqual(judge.official_failure_stage, "runtime")
        self.assertEqual(judge.official_failure_type, "candidate_worker_timeout")

    def test_compile_failure(self) -> None:
        judge = self._invoke(
            {
                "returncode": 1,
                "overrides": self._failure_overrides(
                    "compile", "musa_builder_error", compiled=False
                ),
            }
        )
        self._assert_failure_mapping(judge, "compile", "musa_builder_error", False)

    def test_correctness_failure(self) -> None:
        judge = self._invoke(
            {
                "returncode": 1,
                "overrides": self._failure_overrides(
                    "correctness", "correctness_mismatch", compiled=True
                ),
            }
        )
        self._assert_failure_mapping(judge, "correctness", "correctness_mismatch", True)

    def test_official_stage_mapping_matrix(self) -> None:
        cases = (
            ("static", "compile", False),
            ("compile", "compile", False),
            ("runtime", "runtime", True),
            ("correctness", "correctness", True),
            ("cold_correctness", "correctness", True),
            ("warmup_correctness", "correctness", True),
            ("boundary_correctness", "correctness", True),
            ("performance", "runtime", True),
            ("input_creation", "runtime", True),
            ("module_loading", "runtime", True),
            ("model_initialization", "runtime", True),
            ("runtime_initialization", "runtime", True),
        )
        for official_stage, expected_stage, compiled in cases:
            with self.subTest(official_stage=official_stage):
                judge = self._invoke(
                    {
                        "returncode": 1,
                        "overrides": self._failure_overrides(
                            official_stage,
                            f"{official_stage}_failure",
                            compiled=compiled,
                        ),
                    }
                )
                self._assert_failure_mapping(
                    judge,
                    expected_stage,
                    f"{official_stage}_failure",
                    compiled,
                )
                self.assertEqual(judge.official_failure_stage, official_stage)

    def test_static_failure_with_incomplete_early_fields(self) -> None:
        judge = self._invoke(
            {
                "returncode": 1,
                "drop": [
                    "candidate_sha256",
                    "reference_audit_sha256",
                    "reference_audit_status",
                    "candidate_static_valid",
                    "loaded",
                ],
                "overrides": self._failure_overrides(
                    "static", "candidate_static_rejection", compiled=False
                ),
            }
        )
        self.assertFalse(judge.passed)
        self.assertEqual(judge.failure_stage, "compile")
        self.assertEqual(judge.failure_type, "candidate_static_rejection")
        self.assertFalse(judge.compile_ok)
        self.assertEqual(judge.official_failure_stage, "static")

    def test_failed_status_with_zero_returncode_is_contradictory(self) -> None:
        judge = self._invoke(
            {
                "returncode": 0,
                "overrides": self._failure_overrides(
                    "correctness", "correctness_mismatch", compiled=True
                ),
            }
        )
        self.assertFalse(judge.passed)
        self.assertEqual(judge.failure_type, "kb_musa_judge_contract_error")
        self.assertFalse(judge.compile_ok)
        self.assertTrue(
            any("return code 0" in error for error in judge.contract_errors)
        )

    def test_success_with_nonzero_returncode_is_rejected(self) -> None:
        judge = self._invoke({"returncode": 1})
        self.assertFalse(judge.passed)
        self.assertFalse(judge.compile_ok)
        self.assertEqual(judge.official_status, "correct")
        self.assertTrue(
            any(
                "contradicts status='correct'" in error
                for error in judge.contract_errors
            )
        )
        self.assertIsNone(judge.candidate_median_event_ms)
        self.assertIsNone(self._mapped(judge).speedup)

    def test_success_with_failed_status_is_rejected(self) -> None:
        judge = self._invoke({"overrides": {"status": "failed"}})
        self.assertFalse(judge.passed)
        self.assertTrue(
            any("correct=true contradicts" in error for error in judge.contract_errors)
        )
        self.assertEqual(judge.failure_type, "kb_musa_judge_contract_error")

    def test_success_with_correct_false_is_rejected(self) -> None:
        judge = self._invoke({"overrides": {"correct": False}})
        self.assertFalse(judge.passed)
        self.assertTrue(
            any("correct must be literal JSON true" in error for error in judge.contract_errors)
        )

    def test_success_requires_each_literal_true_field(self) -> None:
        for field in ("correct", "compiled", "loaded", "candidate_static_valid"):
            with self.subTest(field=field):
                judge = self._invoke({"overrides": {field: False}})
                self.assertFalse(judge.passed)
                self.assertTrue(
                    any(field in error for error in judge.contract_errors),
                    judge.contract_errors,
                )

    def test_success_requires_schema_and_timing_method(self) -> None:
        judge = self._invoke({"overrides": {"schema_version": 2}})
        self.assertFalse(judge.passed)
        self.assertTrue(any("schema_version" in error for error in judge.contract_errors))
        judge = self._invoke({"overrides": {"timing_method": "cuda_event"}})
        self.assertFalse(judge.passed)
        self.assertTrue(any("timing_method" in error for error in judge.contract_errors))

    def test_success_requires_each_mandatory_field(self) -> None:
        fields = (
            "schema_version",
            "status",
            "correct",
            "compiled",
            "loaded",
            "candidate_static_valid",
            "timing_method",
            "level",
            "problem_id",
            "source_sha256",
            "candidate_sha256",
            "reference_audit_sha256",
            "reference_audit_status",
            "reference_median_event_ms",
            "candidate_median_event_ms",
            "speedup",
            "custom_op_call_count",
            "settings",
        )
        for field in fields:
            with self.subTest(field=field):
                judge = self._invoke({"drop": [field]})
                self.assertFalse(judge.passed)
                self.assertTrue(judge.contract_errors)
                self.assertTrue(
                    any(field in error for error in judge.contract_errors),
                    judge.contract_errors,
                )

    def test_identity_binding_mismatches(self) -> None:
        cases = (
            ("level", 2),
            ("problem_id", 2),
            ("source_sha256", "0" * 64),
            ("candidate_sha256", "1" * 64),
            ("reference_audit_sha256", "2" * 64),
            ("reference_audit_status", "unsupported"),
        )
        for field, value in cases:
            with self.subTest(field=field):
                judge = self._invoke({"overrides": {field: value}})
                self.assertFalse(judge.passed)
                self.assertTrue(
                    any(field in error for error in judge.contract_errors),
                    judge.contract_errors,
                )

    def test_custom_op_call_count_failures(self) -> None:
        cases = (
            ("empty", {"custom_op_call_count": {}}),
            ("all_zero", {"custom_op_call_count": {"fake_forward": 0}}),
            ("bool", {"custom_op_call_count": {"fake_forward": True}}),
            ("negative", {"custom_op_call_count": {"fake_forward": -1}}),
            ("not_object", {"custom_op_call_count": []}),
        )
        for label, overrides in cases:
            with self.subTest(case=label):
                judge = self._invoke({"overrides": overrides})
                self.assertFalse(judge.passed)
                self.assertTrue(
                    any(
                        "custom_op_call_count" in error
                        for error in judge.contract_errors
                    ),
                    judge.contract_errors,
                )
        judge = self._invoke({"drop": ["custom_op_call_count"]})
        self.assertFalse(judge.passed)
        self.assertTrue(
            any("custom_op_call_count" in error for error in judge.contract_errors)
        )

    def test_invalid_event_values(self) -> None:
        values = (float("nan"), 0.0, -1.0)
        for field in (
            "reference_median_event_ms",
            "candidate_median_event_ms",
            "speedup",
        ):
            for value in values:
                with self.subTest(field=field, value=value):
                    judge = self._invoke({"overrides": {field: value}})
                    self.assertFalse(judge.passed)
                    self.assertTrue(
                        any(field in error for error in judge.contract_errors),
                        judge.contract_errors,
                    )

    def test_speedup_must_match_event_medians(self) -> None:
        judge = self._invoke({"overrides": {"speedup": 9.0}})
        self.assertFalse(judge.passed)
        self.assertTrue(
            any("speedup is inconsistent" in error for error in judge.contract_errors)
        )

    def test_missing_result_fails_closed(self) -> None:
        judge = self._invoke({"omit_result": True})
        self.assertFalse(judge.passed)
        self.assertEqual(judge.failure_type, "kb_musa_judge_missing_result")
        self.assertEqual(judge.failure_stage, "runtime")
        self.assertFalse(judge.compile_ok)
        self.assertFalse(judge.result_path.exists())
        self.assertIsNone(judge.official_result)
        evaluation = self._mapped(judge)
        self.assertFalse(evaluation.correct)
        self.assertEqual(evaluation.score, float("inf"))
        self.assertTrue(
            any("did not write" in error for error in judge.contract_errors)
        )

    def test_corrupt_result_fails_closed(self) -> None:
        judge = self._invoke({"raw_result": "{not valid json"})
        self.assertFalse(judge.passed)
        self.assertEqual(judge.failure_type, "kb_musa_judge_invalid_result")
        self.assertIsNone(judge.official_result)
        self.assertIsNotNone(judge.report_sha256)
        self.assertTrue(judge.result_path.is_file())

    def test_non_object_result_fails_closed(self) -> None:
        judge = self._invoke({"raw_result": "[]"})
        self.assertFalse(judge.passed)
        self.assertEqual(judge.failure_type, "kb_musa_judge_invalid_result")
        self.assertIsNone(judge.official_result)

    def test_timeout_fails_closed(self) -> None:
        judge = self._invoke(
            {"sleep_seconds": 5.0},
            timeout_seconds=0.3,
            compile_timeout_seconds=0.1,
            worker_timeout_seconds=0.1,
        )
        self.assertFalse(judge.passed)
        self.assertTrue(judge.timed_out)
        self.assertIsNone(judge.returncode)
        self.assertEqual(judge.failure_type, "kb_musa_judge_timeout")
        self.assertFalse(judge.result_path.exists())
        self.assertEqual(judge.failure_stage, "runtime")
        self.assertTrue(any("timed out" in error for error in judge.contract_errors))
        evaluation = self._mapped(judge)
        self.assertFalse(evaluation.correct)
        self.assertEqual(evaluation.score, float("inf"))

    def test_candidate_changed_during_run_fails_closed(self) -> None:
        before = self.candidate.read_text(encoding="utf-8")
        judge = self._invoke(
            {"mutate_candidate": '"""mutated while the judge was running"""\n'}
        )
        self.assertFalse(judge.passed)
        self.assertEqual(judge.failure_type, "kb_musa_judge_candidate_changed")
        self.assertEqual(judge.official_status, "correct")
        self.assertTrue(
            any("candidate source changed" in error for error in judge.contract_errors)
        )
        self.assertIsNone(judge.candidate_median_event_ms)
        self.assertNotEqual(self.candidate.read_text(encoding="utf-8"), before)


class PreflightFailClosedTests(_FakeCheckoutCase):
    def test_runner_sha_drift_raises(self) -> None:
        with self.runner_path.open("ab") as handle:
            handle.write(b"\n# drift\n")
        with self.assertRaises(KbMusaJudgeError) as caught:
            self._invoke()
        self.assertIn("runner SHA-256 mismatch", str(caught.exception))
        self._assert_no_invocations()

    def test_candidate_eval_sha_drift_raises(self) -> None:
        with self.implementation_path.open("ab") as handle:
            handle.write(b"\n# drift\n")
        with self.assertRaises(KbMusaJudgeError) as caught:
            self._invoke()
        self.assertIn("candidate_eval implementation SHA-256 mismatch", str(caught.exception))
        self._assert_no_invocations()

    def test_kb_head_drift_raises(self) -> None:
        subprocess.run(
            [
                "git",
                "-C",
                str(self.kb_root),
                "commit",
                "--allow-empty",
                "-q",
                "-m",
                "synthetic HEAD drift",
            ],
            check=True,
        )
        with self.assertRaises(KbMusaJudgeError) as caught:
            self._invoke()
        self.assertIn("HEAD drifted", str(caught.exception))
        self._assert_no_invocations()

    def test_audit_sha_drift_raises(self) -> None:
        with self.audit.open("ab") as handle:
            handle.write(b"\n")
        with self.assertRaises(KbMusaJudgeError) as caught:
            self._invoke()
        self.assertIn("reference audit manifest SHA-256 mismatch", str(caught.exception))
        self._assert_no_invocations()

    def test_task_manifest_sha_drift_raises(self) -> None:
        with self.task_manifest.open("ab") as handle:
            handle.write(b"\n")
        with self.assertRaises(KbMusaJudgeError) as caught:
            self._invoke()
        self.assertIn("docs/task_manifest.json SHA-256 mismatch", str(caught.exception))
        self._assert_no_invocations()

    def test_source_sha_drift_raises(self) -> None:
        with self.source.open("ab") as handle:
            handle.write(b"\n")
        with self.assertRaises(KbMusaJudgeError) as caught:
            self._invoke()
        self.assertIn("source SHA-256 mismatch", str(caught.exception))
        self._assert_no_invocations()

    def test_wrong_task_selection_raises(self) -> None:
        with self.subTest(level=2, problem_id=2):
            with self.assertRaises(KbMusaJudgeError):
                self._invoke(level=2, problem_id=2)
        with self.subTest(level=9, problem_id=1):
            with self.assertRaises(KbMusaJudgeError):
                self._invoke(level=9, problem_id=1)
        self._assert_no_invocations()

    def test_unsupported_task_raises(self) -> None:
        blocked = replace(
            self.task,
            eligible=False,
            audit_status="unsupported",
            exclusion_reason="reference audit status is unsupported",
        )
        inventory = replace(
            self.inventory,
            tasks=(blocked,),
            eligible_tasks=(),
            excluded_tasks=(blocked,),
        )
        with self.assertRaises(KbMusaJudgeError) as caught:
            self._invoke(inventory=inventory)
        self.assertIn("not eligible", str(caught.exception))
        self._assert_no_invocations()

    def test_task_spec_validation_raises(self) -> None:
        cases = {
            "wrong_family": self._task_spec(benchmark_family="kernelbench"),
            "wrong_backend": self._task_spec(backend="cuda"),
            "wrong_origin": self._task_spec(source_origin=str(self.candidate)),
            "no_origin": self._task_spec(source_origin=None),
        }
        for label, spec in cases.items():
            with self.subTest(case=label):
                with self.assertRaises(KbMusaJudgeError):
                    self._invoke(task=spec, level=None, problem_id=None)
        with self.subTest(case="level_contradiction"):
            with self.assertRaises(KbMusaJudgeError):
                self._invoke(task=self._task_spec(level=2), level=1, problem_id=None)
        self._assert_no_invocations()

    def test_output_and_cache_roots_must_be_separate_from_kb(self) -> None:
        with self.subTest(case="output_inside_kb"):
            with self.assertRaises(KbMusaJudgeError):
                self._invoke(output_root=self.kb_root / "runs")
        with self.subTest(case="cache_inside_kb"):
            with self.assertRaises(KbMusaJudgeError):
                self._invoke(cache_root=self.kb_root / "cache")
        shared = self.base / "shared"
        with self.subTest(case="same_root"):
            with self.assertRaises(KbMusaJudgeError):
                self._invoke(output_root=shared, cache_root=shared)
        output_file = self.base / "output-file"
        output_file.write_text("not a directory\n", encoding="utf-8")
        with self.subTest(case="output_is_file"):
            with self.assertRaises(KbMusaJudgeError):
                self._invoke(output_root=output_file)
        self._assert_no_invocations()
        self._assert_no_invocations(self.kb_root / "runs")
        self._assert_no_invocations(self.kb_root / "cache")
        self._assert_no_invocations(shared)

    def test_python_executable_validation_raises(self) -> None:
        with self.subTest(case="relative"):
            with self.assertRaises(KbMusaJudgeError):
                self._invoke(python_executable="python")
        missing = self.base / "missing-python"
        with self.subTest(case="missing"):
            with self.assertRaises(KbMusaJudgeError):
                self._invoke(python_executable=missing)
        not_executable = self.base / "python-not-executable"
        not_executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        not_executable.chmod(0o644)
        with self.subTest(case="not_executable"):
            with self.assertRaises(KbMusaJudgeError):
                self._invoke(python_executable=not_executable)
        self._assert_no_invocations()

    def test_timeout_config_validation_raises(self) -> None:
        with self.subTest(case="outer_shorter_than_official_limits"):
            with self.assertRaises(KbMusaJudgeError) as caught:
                self._invoke(timeout_seconds=3.0)
            self.assertIn("compile_timeout_seconds", str(caught.exception))
        with self.subTest(case="zero_outer"):
            with self.assertRaises(KbMusaJudgeError):
                self._invoke(timeout_seconds=0.0)
        with self.subTest(case="zero_compile"):
            with self.assertRaises(KbMusaJudgeError):
                self._invoke(compile_timeout_seconds=0.0)
        with self.subTest(case="negative_worker"):
            with self.assertRaises(KbMusaJudgeError):
                self._invoke(worker_timeout_seconds=-1.0)
        with self.subTest(case="nan_outer"):
            with self.assertRaises(KbMusaJudgeError):
                self._invoke(timeout_seconds=float("nan"))
        self._assert_no_invocations()

    def test_expected_sha_validation_raises(self) -> None:
        with self.assertRaises(KbMusaJudgeError):
            self._invoke(expected_runner_sha256="not-a-sha256")
        self._assert_no_invocations()

    def test_task_spec_branch_succeeds(self) -> None:
        judge = self._invoke(task=self._task_spec(), level=None, problem_id=None)
        self.assertTrue(judge.passed, judge.contract_errors)


class AdapterSourceIsolationTests(unittest.TestCase):
    def test_adapter_source_has_no_device_or_legacy_dependencies(self) -> None:
        import src.evaluation.kb_musa_judge as module

        source = inspect.getsource(module)
        tree = ast.parse(source)
        imported_roots: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_roots.update(
                    alias.name.split(".", 1)[0] for alias in node.names
                )
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_roots.add(node.module.split(".", 1)[0])
        self.assertFalse(imported_roots & {"torch", "torch_musa", "kernelbench"})
        self.assertNotIn("device_instance_id", source)
        self.assertNotIn("snapshot_id", source)
        self.assertNotIn("core.sshCommand", source)
        for legacy in ("--task-dir", "--submission", "--backend", "--build-dir", "--output"):
            self.assertNotIn(f'"{legacy}"', source)
        self.assertEqual(PRIMARY_REFERENCE, "kb_musa_official_musa_event")


class RealKbMusaJudgeInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        kb_root_env = os.environ.get("KB_MUSA_ROOT")
        audit_env = os.environ.get("KB_MUSA_AUDIT_MANIFEST")
        if not kb_root_env or not audit_env:
            raise RuntimeError(
                "KB_MUSA_ROOT and KB_MUSA_AUDIT_MANIFEST must be set: the real "
                "KB-MUSA inventory and a real candidate task must be exercised; "
                "skipping is not allowed."
            )
        cls._temp = tempfile.TemporaryDirectory(prefix="kw_kbm03_real_")
        cls.base = Path(cls._temp.name)
        cls.kb_root = Path(kb_root_env).resolve()
        cls.audit_manifest = Path(audit_env).resolve()
        cls.inventory = load_kb_musa_source_inventory(
            cls.kb_root,
            cls.audit_manifest,
            expected_kb_commit=_REAL_KB_COMMIT,
            expected_audit_sha256=_REAL_AUDIT_SHA256,
        )
        cls.task_spec = build_kb_musa_candidate_task(cls.inventory, *_REAL_TASK)
        cls.candidate = cls.base / "candidate.py"
        cls.candidate.write_text(cls.task_spec.source_code, encoding="utf-8")
        cls.output_root = cls.base / "output"
        cls.cache_root = cls.base / "cache"

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temp.cleanup()

    def test_real_inputs_are_bound_through_official_cli_with_mocked_process(self) -> None:
        self.assertEqual(self.inventory.kb_commit, _REAL_KB_COMMIT)
        self.assertEqual(
            self.inventory.audit_manifest_sha256, _REAL_AUDIT_SHA256
        )
        task_entry = next(
            entry
            for entry in self.inventory.tasks
            if (entry.level, entry.problem_id) == _REAL_TASK
        )
        candidate_sha256 = _sha256(self.candidate)
        runner_calls: list[list[str]] = []

        def fake_run(command, **kwargs):
            if command[0] == "git":
                return _REAL_SUBPROCESS_RUN(command, **kwargs)
            runner_calls.append(list(command))
            self.assertTrue(os.path.samefile(command[0], sys.executable))
            self.assertEqual(command[1], "-B")
            self.assertEqual(
                Path(command[2]),
                self.kb_root / "scripts" / "evaluate_musa_candidate.py",
            )
            self.assertEqual(Path(kwargs["cwd"]), self.kb_root)
            self.assertEqual(kwargs["env"]["PYTHONPATH"], str(self.kb_root / "src"))
            self.assertEqual(kwargs["env"]["PYTHONDONTWRITEBYTECODE"], "1")
            output = Path(command[command.index("--output-dir") + 1])
            self.assertFalse(output.exists())
            output.mkdir(parents=True)
            result = {
                "schema_version": 1,
                "status": "correct",
                "correct": True,
                "compiled": True,
                "loaded": True,
                "candidate_static_valid": True,
                "timing_method": "musa_event",
                "level": _REAL_TASK[0],
                "problem_id": _REAL_TASK[1],
                "source_sha256": task_entry.source_sha256,
                "candidate_sha256": candidate_sha256,
                "reference_audit_sha256": self.inventory.audit_manifest_sha256,
                "reference_audit_status": "supported",
                "candidate_median_event_ms": 0.25,
                "reference_median_event_ms": 0.5,
                "speedup": 2.0,
                "custom_op_call_count": {"kb_musa_l1_p19_forward": 12},
                "settings": {
                    "input_trials": 2,
                    "warmup": 2,
                    "repeats": 5,
                    "max_jobs": 2,
                    "seed": 0,
                    "atol": 0.001,
                    "rtol": 0.001,
                    "compile_timeout": 900.0,
                    "worker_timeout": 300.0,
                    "boundary_cases": False,
                },
                "runtime": {
                    "python": "3.10",
                    "torch": "mocked-torch",
                    "torch_musa": "mocked-torch-musa",
                    "device": "musa:0",
                    "device_name": "Mocked official result device metadata",
                    "torchada_imported": False,
                },
                "trials": [],
            }
            (output / "result.json").write_text(
                json.dumps(result, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(
                command, 0, stdout='{"status": "correct"}\n', stderr=""
            )

        config = KbMusaJudgeConfig(
            inventory=self.inventory,
            task=self.task_spec,
            candidate_path=self.candidate,
            output_root=self.output_root,
            cache_root=self.cache_root,
            python_executable=sys.executable,
            timeout_seconds=1800.0,
            expected_runner_sha256=_REAL_RUNNER_SHA256,
            expected_candidate_eval_sha256=_REAL_IMPL_SHA256,
            compile_timeout_seconds=900.0,
            worker_timeout_seconds=300.0,
        )
        with mock.patch(
            "src.evaluation.kb_musa_judge.subprocess.run", side_effect=fake_run
        ):
            judge = run_kb_musa_judge(config)

        self.assertEqual(len(runner_calls), 1)
        self.assertTrue(judge.passed, judge.contract_errors)
        self.assertTrue(judge.settings_verified)
        self.assertEqual(judge.requested_settings["input_trials"], 2)
        self.assertEqual(judge.official_settings["worker_timeout"], 300.0)
        self.assertIs(judge.boundary_cases_reported, False)
        self.assertEqual(judge.level, _REAL_TASK[0])
        self.assertEqual(judge.problem_id, _REAL_TASK[1])
        self.assertEqual(judge.kb_commit, _REAL_KB_COMMIT)
        self.assertEqual(judge.source_sha256, task_entry.source_sha256)
        self.assertEqual(judge.source_path, Path(task_entry.source_path).resolve())
        self.assertEqual(judge.candidate_sha256, candidate_sha256)
        self.assertEqual(judge.audit_manifest_sha256, _REAL_AUDIT_SHA256)
        self.assertEqual(judge.runner_sha256, _REAL_RUNNER_SHA256)
        self.assertEqual(judge.candidate_eval_sha256, _REAL_IMPL_SHA256)
        self.assertEqual(judge.cwd, self.kb_root)
        self.assertEqual(judge.child_pythonpath, str(self.kb_root / "src"))
        self.assertEqual(judge.returncode, 0)
        self.assertFalse(judge.timed_out)
        self.assertEqual(judge.report_sha256, _sha256(judge.result_path))
        self.assertEqual(
            judge.official_runtime,
            {
                "python": "3.10",
                "torch": "mocked-torch",
                "torch_musa": "mocked-torch-musa",
                "device": "musa:0",
                "device_name": "Mocked official result device metadata",
                "torchada_imported": False,
            },
        )
        runtime_json = json.dumps(judge.official_runtime, sort_keys=True)
        self.assertNotIn("device_instance_id", runtime_json)
        self.assertNotIn("snapshot_id", runtime_json)

        evaluation = kb_musa_judge_to_evaluation_result(judge)
        self.assertTrue(evaluation.compile_ok)
        self.assertTrue(evaluation.correct)
        self.assertEqual(evaluation.failure_stage, "none")
        # Mocked official report: 0.25 ms / 0.5 ms -> 0.00025 s / 0.0005 s.
        self.assertEqual(evaluation.runtime, 0.00025)
        self.assertEqual(evaluation.score, 0.00025)
        self.assertEqual(evaluation.reference_runtime, 0.0005)
        self.assertEqual(
            evaluation.reference_runtimes, {PRIMARY_REFERENCE: 0.0005}
        )
        self.assertEqual(shorten_runtime(evaluation.runtime), "250.0 us")
        self.assertEqual(evaluation.speedup, 2.0)
        self.assertEqual(judge.candidate_median_event_ms, 0.25)
        self.assertEqual(judge.reference_median_event_ms, 0.5)
        self.assertEqual(judge.official_result["candidate_median_event_ms"], 0.25)
        self.assertEqual(judge.official_result["reference_median_event_ms"], 0.5)
        self.assertEqual(judge.official_result["speedup"], 2.0)
        self.assertEqual(judge.report_sha256, _sha256(judge.result_path))
        self.assertEqual(evaluation.primary_reference, PRIMARY_REFERENCE)
        self.assertIn("kb_musa_official_runtime", "\n".join(evaluation.logs))
        self.assertEqual(
            len(list(self.output_root.glob("invocation-*"))), 1
        )
        self.assertEqual(list(self.cache_root.iterdir()), [])
        self.assertFalse((judge.invocation_dir / "build.log").exists())


    def test_real_inputs_smoke_profile_are_forwarded_to_official_cli(self) -> None:
        output_root = self.base / "smoke_output"
        cache_root = self.base / "smoke_cache"
        task_entry = next(
            entry
            for entry in self.inventory.tasks
            if (entry.level, entry.problem_id) == _REAL_TASK
        )
        candidate_sha256 = _sha256(self.candidate)
        runner_calls: list[list[str]] = []
        requested_settings = {
            "input_trials": 1,
            "warmup": 1,
            "repeats": 3,
            "max_jobs": 1,
            "seed": 7,
            "atol": 0.001,
            "rtol": 0.001,
            "compile_timeout": 900.0,
            "worker_timeout": 300.0,
            "boundary_cases": False,
        }

        def fake_run(command, **kwargs):
            if command[0] == "git":
                return _REAL_SUBPROCESS_RUN(command, **kwargs)
            runner_calls.append(list(command))
            for flag, value in (
                ("--input-trials", "1"),
                ("--warmup", "1"),
                ("--repeats", "3"),
                ("--max-jobs", "1"),
                ("--seed", "7"),
                ("--atol", "0.001"),
                ("--rtol", "0.001"),
            ):
                self.assertEqual(command[command.index(flag) + 1], value)
            self.assertNotIn("--boundary-cases", command)
            output = Path(command[command.index("--output-dir") + 1])
            output.mkdir(parents=True)
            result = {
                "schema_version": 1,
                "status": "correct",
                "correct": True,
                "compiled": True,
                "loaded": True,
                "candidate_static_valid": True,
                "timing_method": "musa_event",
                "level": _REAL_TASK[0],
                "problem_id": _REAL_TASK[1],
                "source_sha256": task_entry.source_sha256,
                "candidate_sha256": candidate_sha256,
                "reference_audit_sha256": self.inventory.audit_manifest_sha256,
                "reference_audit_status": "supported",
                "candidate_median_event_ms": 0.25,
                "reference_median_event_ms": 0.5,
                "speedup": 2.0,
                "custom_op_call_count": {"kb_musa_l1_p19_forward": 12},
                "settings": requested_settings,
                "runtime": {
                    "python": "3.10",
                    "torch": "mocked-torch",
                    "torch_musa": "mocked-torch-musa",
                    "device": "musa:0",
                    "device_name": "Mocked official result device metadata",
                    "torchada_imported": False,
                },
                "trials": [],
            }
            (output / "result.json").write_text(
                json.dumps(result, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(
                command, 0, stdout='{"status": "correct"}\n', stderr=""
            )

        config = KbMusaJudgeConfig(
            inventory=self.inventory,
            task=self.task_spec,
            candidate_path=self.candidate,
            output_root=output_root,
            cache_root=cache_root,
            python_executable=sys.executable,
            timeout_seconds=1800.0,
            expected_runner_sha256=_REAL_RUNNER_SHA256,
            expected_candidate_eval_sha256=_REAL_IMPL_SHA256,
            compile_timeout_seconds=900.0,
            worker_timeout_seconds=300.0,
            input_trials=1,
            warmup=1,
            repeats=3,
            max_jobs=1,
            seed=7,
            atol=0.001,
            rtol=0.001,
            boundary_cases=False,
        )
        with mock.patch(
            "src.evaluation.kb_musa_judge.subprocess.run", side_effect=fake_run
        ):
            judge = run_kb_musa_judge(config)
        self.assertEqual(len(runner_calls), 1)
        self.assertTrue(judge.passed, judge.contract_errors)
        self.assertTrue(judge.settings_verified)
        self.assertEqual(judge.requested_settings, requested_settings)
        self.assertEqual(judge.official_settings, requested_settings)
        self.assertIs(judge.boundary_cases_reported, False)
        self.assertEqual(judge.kb_commit, _REAL_KB_COMMIT)
        self.assertEqual(judge.audit_manifest_sha256, _REAL_AUDIT_SHA256)
        self.assertEqual(judge.runner_sha256, _REAL_RUNNER_SHA256)
        self.assertEqual(judge.candidate_eval_sha256, _REAL_IMPL_SHA256)


if __name__ == "__main__":
    unittest.main()
