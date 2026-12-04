"""Tests for the W3 MUSA surface: run-musa, judge adapter, trace, guidance, ledger."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import stark.cli as stark_cli
from stark.cli import _build_parser, main
from src.config import (
    load_prompt_guidance,
    prompt_guidance_choices,
    resolve_prompt_guidance,
)
from src.core.loader import KernelBenchLoader, MusaTaskLoader
from src.evaluation.musa_judge import (
    MusaJudgeConfig,
    attach_judge_to_run,
    find_run_candidate,
    infer_precision,
    judge_fingerprint,
    run_musa_judge,
    sha256_file,
)
from src.models import RunResult, SearchNode, StarkConfig, TaskSpec
from src.providers.openai_provider import _task_prompt_suffix
from src.providers.prompt_guidance import (
    clear_prompt_guidance,
    guidance_suffix,
    prompt_guidance_state,
    set_prompt_guidance,
)

ROOT = Path(__file__).resolve().parents[1]
GUIDANCE_SHA256 = "2d35fa5687b0aeab905c26d4e27f86831411a227fe6dbfbba099d9892e850db6"
MUSA_REPO = Path(os.environ.get("KERNELWEAVER_MUSA_REPO", "/root/MUSA_Operator_Compliance"))
MUSA_GENERATED = Path(os.environ.get("KERNELWEAVER_MUSA_GENERATED", "/root/w3_0_generated"))
B_TIER_TASK = MUSA_REPO / "musa_operator_eval" / "tasks" / "sdpa_forward_pilot"


def _problem_source(forward_body: str = "return x + 1.0") -> str:
    return "\n".join(
        [
            "import torch",
            "import torch.nn as nn",
            "",
            "class Model(nn.Module):",
            "    def __init__(self):",
            "        super().__init__()",
            "",
            "    def forward(self, x):",
            f"        {forward_body}",
            "",
            "def get_inputs():",
            "    return [torch.rand(4, 4)]",
            "",
            "def get_init_inputs():",
            "    return []",
            "",
        ]
    )


def _write_eval_repo(root: Path) -> Path:
    """Minimal MUSA-aware KernelBench checkout for the resolver.

    Only the entry points ``resolve_evaluation_repo`` validates are created; no
    kernelbench symbol is imported because the mock task fails the static trace
    gate before the evaluator reaches the import.
    """
    package = root / "src" / "kernelbench"
    package.mkdir(parents=True, exist_ok=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "gpu.py").write_text("def is_gpu_available():\n    return False\n", encoding="utf-8")
    return root


def _write_task(task_dir: Path, tier: str = "B_library", task_id: str = "mock_b_v0") -> Path:
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "problem.py").write_text(_problem_source(), encoding="utf-8")
    (task_dir / "task.json").write_text(
        json.dumps(
            {
                "tier": tier,
                "id": task_id,
                "family": "mock",
                "problem_file": "problem.py",
                "tensor_contract": {"input_dtypes": ["float32"]},
                "tolerance_profiles": {
                    "default": {"float32": {"atol": 0.001, "rtol": 0.001, "max_abs_error": 0.05}}
                },
            }
        ),
        encoding="utf-8",
    )
    return task_dir


def _musa_task() -> TaskSpec:
    return TaskSpec(
        name="mock_task",
        description="mock",
        source_code="",
        reference_code="",
        function_name="ModelNew",
        reference_function_name="Model",
        test_cases=[],
        benchmark_cases=[],
        tags=["musa", "musa_eval", "b_library"],
        benchmark_family="musa_eval",
        backend="musa",
        entry_kind="model_class",
    )


class GuidanceTests(unittest.TestCase):
    def tearDown(self):
        clear_prompt_guidance()

    def test_guidance_profile_is_versioned_and_frozen(self):
        self.assertIn("sdpa_perf_v1", prompt_guidance_choices())
        profile = load_prompt_guidance("sdpa_perf_v1")
        raw = (ROOT / "configs" / "guidance" / "sdpa_perf_v1.txt").read_bytes()
        self.assertEqual(profile["sha256"], GUIDANCE_SHA256)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), GUIDANCE_SHA256)
        self.assertEqual(profile["chars"], len(raw.decode("utf-8")))

    def test_guidance_defaults_off(self):
        self.assertIsNone(resolve_prompt_guidance(None, "quick"))
        self.assertEqual(guidance_suffix("code"), "")
        self.assertEqual(prompt_guidance_state(), {"profile": None, "chars": 0})

    def test_unknown_guidance_profile_raises(self):
        with self.assertRaises(ValueError):
            load_prompt_guidance("../etc/passwd")

    def test_guidance_is_appended_only_when_active(self):
        task = _musa_task()
        off = _task_prompt_suffix(task, "code")
        text = load_prompt_guidance("sdpa_perf_v1")["text"]
        set_prompt_guidance(text, "sdpa_perf_v1")
        on = _task_prompt_suffix(task, "code")
        self.assertTrue(on.startswith(off))
        self.assertTrue(on.endswith("\n" + text.strip() + "\n"))
        self.assertGreater(prompt_guidance_state()["chars"], 0)
        clear_prompt_guidance()
        self.assertEqual(_task_prompt_suffix(task, "code"), off)

    def test_musa_task_prompt_states_the_tier_contract(self):
        task = _musa_task()
        code_prompt = _task_prompt_suffix(task, "code")
        self.assertIn("_stark_dispatch_trace(selected_path)", code_prompt)
        self.assertIn("torch_musa", code_prompt)
        task.tags = ["musa", "musa_eval", "a_kernel"]
        a_prompt = _task_prompt_suffix(task, "plan")
        self.assertIn("__global__", a_prompt)
        self.assertIn("m.def", a_prompt)


class MusaTraceScaffoldTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_b_tier_scaffold_carries_the_dispatch_trace_contract(self):
        task = MusaTaskLoader().load_task_package(_write_task(self.root / "task"))
        source = task.source_code
        required_fields = ("case_id", "selected_path", "probe_status")
        for field in required_fields:
            self.assertIn(f'"{field}"', source)
        self.assertIn("_stark_dispatch_trace", source)
        self.assertIn('"KB_DISPATCH_TRACE"', source)
        self.assertIn('"KB_DISPATCH_CASE_ID"', source)
        self.assertIn("import json", source)
        self.assertIn("import os", source)
        self.assertIn("import math", source)
        self.assertNotIn("kernelbench.musa_extension", source)
        compile(source, str(self.root / "scaffold.py"), "exec")

    def test_a_tier_scaffold_does_not_get_the_trace_helper(self):
        _write_task(self.root / "task", tier="A_kernel", task_id="mock_a_v0")
        task = MusaTaskLoader().load_task_package(self.root / "task")
        self.assertNotIn("_stark_dispatch_trace", task.source_code)
        self.assertIn("from kernelbench.musa_extension import load_inline", task.source_code)

    def test_multiline_forward_and_reference_helpers_keep_valid_indentation(self):
        task_dir = self.root / "task_nested"
        task_dir.mkdir()
        (task_dir / "problem.py").write_text(
            "\n".join(
                [
                    "import torch",
                    "import torch.nn as nn",
                    "",
                    "class Model(nn.Module):",
                    "    def __init__(self):",
                    "        super().__init__()",
                    "",
                    "    def _width(self, x):",
                    "        return x.shape[1]",
                    "",
                    "    def forward(self, x):",
                    "        if x.dim() == 2:",
                    "            width = self._width(x)",
                    "        else:",
                    "            width = x.shape[-1]",
                    "        return x[..., :width]",
                    "",
                    "def get_inputs():",
                    "    return [torch.rand(2, 3)]",
                    "",
                    "def get_init_inputs():",
                    "    return []",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        (task_dir / "task.json").write_text(
            json.dumps(
                {
                    "tier": "B_library",
                    "id": "nested_b",
                    "problem_file": "problem.py",
                    "tensor_contract": {"input_dtypes": ["float32"]},
                    "tolerance_profiles": {
                        "default": {"float32": {"atol": 0.001, "rtol": 0.001, "max_abs_error": 0.05}}
                    },
                }
            ),
            encoding="utf-8",
        )
        task = MusaTaskLoader().load_task_package(task_dir)
        source = task.source_code
        compile(source, str(task_dir / "scaffold.py"), "exec")
        self.assertIn("def _width(self, x):", source)
        self.assertIn("            width = self._width(x)", source)

    def test_structural_static_audit_proxy_passes(self):
        """Mirror the judge's literal check (stdlib-only on every host)."""
        task = MusaTaskLoader().load_task_package(_write_task(self.root / "task"))
        source = task.source_code
        # The judge strips comments before these checks; the fields and env
        # variables below live in executable code, so they survive.
        missing = [field for field in ("case_id", "selected_path", "probe_status") if f'"{field}"' not in source]
        self.assertEqual(missing, [])
        for env_var in ("KB_DISPATCH_TRACE", "KB_DISPATCH_CASE_ID"):
            self.assertIn(f'"{env_var}"', source)

    @unittest.skipUnless(
        B_TIER_TASK.is_dir() and (MUSA_GENERATED / "sdpa_forward_pilot").is_dir(),
        "real MUSA repo + generated cases are required for the judge static-audit check",
    )
    def test_b_tier_scaffold_passes_the_official_static_audit(self):
        scaffold = MusaTaskLoader().load_task_package(B_TIER_TASK).source_code
        submission = self.root / "model_new.py"
        submission.write_text(scaffold, encoding="utf-8")
        report = self.root / "static_report.json"
        command = [
            sys.executable,
            str(MUSA_REPO / "musa_operator_eval" / "evaluator" / "run_task.py"),
            "--task-dir",
            str(B_TIER_TASK),
            "--submission",
            str(submission),
            "--precision",
            "fp16",
            "--generated-dir",
            str(MUSA_GENERATED / "sdpa_forward_pilot"),
            "--static-only",
            "--output",
            str(report),
        ]
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
            check=False,
        )
        payload = json.loads(report.read_text(encoding="utf-8"))
        self.assertEqual(
            completed.returncode,
            0,
            msg=f"static audit failed: {payload.get('static_audit')} {completed.stderr[-2000:]}",
        )
        self.assertTrue(payload["summary"]["passed_overall"])


class RunMusaCliTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.task_dir = _write_task(self.root / "task")
        self.eval_repo = _write_eval_repo(self.root / "eval_repo")

    def tearDown(self):
        clear_prompt_guidance()
        self._tmp.cleanup()

    def test_parser_accepts_run_musa_arguments(self):
        args = _build_parser().parse_args(
            [
                "run-musa",
                "--task-dir",
                str(self.task_dir),
                "--output-dir",
                str(self.root / "out"),
                "--provider",
                "mock",
                "--search-config",
                "main_memory_off",
                "--judge",
                "run_task",
                "--judge-repo",
                "/opt/musa",
                "--guidance",
                "sdpa_perf_v1",
            ]
        )
        self.assertEqual(args.command, "run-musa")
        self.assertEqual(args.task_dir, str(self.task_dir))
        self.assertEqual(args.judge, "run_task")
        self.assertEqual(args.guidance, "sdpa_perf_v1")
        self.assertEqual(args.runtime_config, "musa_single")

    def test_mock_run_writes_kernelbench_shaped_run_json(self):
        output = self.root / "run_off"
        code = main(
            [
                "run-musa",
                "--task-dir",
                str(self.task_dir),
                "--output-dir",
                str(output),
                "--provider",
                "mock",
                "--route-config",
                "all_mock",
                "--search-config",
                "main_memory_off",
                "--runtime-config",
                "musa_single",
                "--kernelbench-root",
                str(self.eval_repo),
                "--max-attempts",
                "1",
                "--no-isolation",
            ]
        )
        self.assertEqual(code, 0)
        payload = json.loads((output / "run.json").read_text(encoding="utf-8"))
        self.assertIn("nodes", payload)
        self.assertIn(payload["best_node_id"], payload["nodes"])
        self.assertTrue((output / "best_code.py").is_file())
        meta = payload["run_meta"]
        for key in (
            "framework",
            "framework_commit",
            "backend",
            "device",
            "memory_profile",
            "attempts_budget",
            "cost_cny",
            "tokens",
            "guidance_profile",
            "guidance_sha256",
            "guidance_chars",
            "guidance_active_chars",
            "snapshot_id",
            "device_instance_id",
            "judge_commit",
        ):
            self.assertIn(key, meta)
        self.assertEqual(meta["framework"], "kernelweaver")
        self.assertEqual(meta["backend"], "musa")
        self.assertEqual(meta["device"], "musa:0")
        self.assertEqual(meta["memory_profile"], "off")
        self.assertEqual(meta["attempts_budget"], 1)
        self.assertIsNone(meta["guidance_profile"])
        self.assertEqual(meta["guidance_active_chars"], 0)
        self.assertEqual(meta["tokens"]["requests"], 0)
        self.assertEqual(meta["cost_cny"], 0.0)
        self.assertEqual(payload["config"]["prompt_guidance_profile"], None)
        self.assertEqual(payload["config"]["prompt_guidance_sha256"], None)

    def test_mock_run_records_guidance_provenance(self):
        output = self.root / "run_guided"
        code = main(
            [
                "run-musa",
                "--task-dir",
                str(self.task_dir),
                "--output-dir",
                str(output),
                "--provider",
                "mock",
                "--route-config",
                "all_mock",
                "--search-config",
                "main_memory_off",
                "--runtime-config",
                "musa_single",
                "--kernelbench-root",
                str(self.eval_repo),
                "--max-attempts",
                "1",
                "--no-isolation",
                "--guidance",
                "sdpa_perf_v1",
            ]
        )
        self.assertEqual(code, 0)
        meta = json.loads((output / "run.json").read_text(encoding="utf-8"))["run_meta"]
        self.assertEqual(meta["guidance_profile"], "sdpa_perf_v1")
        self.assertEqual(meta["guidance_sha256"], GUIDANCE_SHA256)
        self.assertEqual(meta["guidance_chars"], len(load_prompt_guidance("sdpa_perf_v1")["text"]))
        self.assertGreater(meta["guidance_active_chars"], 0)
        self.assertEqual(meta["cost_cny"], 0.0)

    def test_mock_run_isolates_the_long_term_journal(self):
        output = self.root / "run_longterm"
        code = main(
            [
                "run-musa",
                "--task-dir",
                str(self.task_dir),
                "--output-dir",
                str(output),
                "--provider",
                "mock",
                "--route-config",
                "all_mock",
                "--search-config",
                "main_memory_longterm",
                "--runtime-config",
                "musa_single",
                "--kernelbench-root",
                str(self.eval_repo),
                "--max-attempts",
                "1",
                "--no-isolation",
            ]
        )
        self.assertEqual(code, 0)
        self.assertTrue((output / "long_term_memory.json").is_file())
        meta = json.loads((output / "run.json").read_text(encoding="utf-8"))["run_meta"]
        self.assertEqual(meta["memory_profile"], "longterm")

    def test_direct_candidate_mode_skips_the_llm_and_writes_run_json(self):
        candidate = self.root / "candidate.py"
        candidate.write_text(_problem_source("return x * 2.0"), encoding="utf-8")
        fake_repo = MusaJudgeAdapterTests._fake_repo_for(self.root / "judge_repo_direct")
        output = self.root / "run_direct"
        code = main(
            [
                "run-musa",
                "--task-dir",
                str(self.task_dir),
                "--output-dir",
                str(output),
                "--candidate",
                str(candidate),
                "--route-config",
                "all_mock",
                "--search-config",
                "main_memory_off",
                "--runtime-config",
                "musa_single",
                "--max-attempts",
                "1",
                "--judge",
                "run_task",
                "--judge-repo",
                str(fake_repo),
                "--judge-generated-dir",
                str(self.root / "generated"),
                "--judge-build-dir",
                str(self.root / "judge_build_direct"),
            ]
        )
        self.assertEqual(code, 0)
        payload = json.loads((output / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["workflow"], "direct-candidate")
        self.assertEqual(payload["nodes"]["root"]["code"], candidate.read_text(encoding="utf-8"))
        self.assertEqual((output / "best_code.py").read_text(encoding="utf-8"), candidate.read_text(encoding="utf-8"))
        self.assertTrue(payload["run_meta"]["direct_candidate"])
        self.assertEqual(payload["run_meta"]["attempts_budget"], 1)
        self.assertTrue(payload["judge"]["passed"])

    def test_mock_run_with_run_task_judge_attaches_the_payload(self):
        fake_repo = MusaJudgeAdapterTests._fake_repo_for(self.root / "judge_repo")
        output = self.root / "run_judged"
        code = main(
            [
                "run-musa",
                "--task-dir",
                str(self.task_dir),
                "--output-dir",
                str(output),
                "--provider",
                "mock",
                "--route-config",
                "all_mock",
                "--search-config",
                "main_memory_off",
                "--runtime-config",
                "musa_single",
                "--max-attempts",
                "1",
                "--no-isolation",
                "--judge",
                "run_task",
                "--judge-repo",
                str(fake_repo),
                "--judge-generated-dir",
                str(self.root / "generated"),
                "--judge-build-dir",
                str(self.root / "judge_build"),
            ]
        )
        self.assertEqual(code, 0)
        payload = json.loads((output / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["judge"]["kind"], "run_task")
        self.assertTrue(payload["judge"]["passed"])
        self.assertEqual(payload["run_meta"]["judge_commit"], None)
        self.assertTrue(payload["run_meta"]["judge"]["passed"])

    def test_conflicting_explicit_eval_roots_fail_closed(self):
        other = _write_eval_repo(self.root / "other_eval")
        with self.assertRaises(SystemExit) as ctx:
            main(
                [
                    "run-musa",
                    "--task-dir",
                    str(self.task_dir),
                    "--output-dir",
                    str(self.root / "out_conflict"),
                    "--kernelbench-root",
                    str(self.eval_repo),
                    "--judge-repo",
                    str(other),
                ]
            )
        self.assertIn("same evaluation repo root", str(ctx.exception))

    def test_kernelbench_root_only_is_the_single_eval_repo(self):
        candidate = self.root / "candidate.py"
        candidate.write_text(_problem_source("return x * 2.0"), encoding="utf-8")
        output = self.root / "run_root_only"
        saved = os.environ.pop("KERNELWEAVER_KERNELBENCH_ROOT", None)
        try:
            code = main(
                [
                    "run-musa",
                    "--task-dir",
                    str(self.task_dir),
                    "--output-dir",
                    str(output),
                    "--candidate",
                    str(candidate),
                    "--kernelbench-root",
                    str(self.eval_repo),
                    "--no-isolation",
                ]
            )
        finally:
            if saved is not None:
                os.environ["KERNELWEAVER_KERNELBENCH_ROOT"] = saved
        self.assertEqual(code, 0)
        self.assertEqual(os.environ.get("KERNELWEAVER_KERNELBENCH_ROOT"), saved)
        meta = json.loads((output / "run.json").read_text(encoding="utf-8"))["run_meta"]
        self.assertEqual(meta["eval_repo"], str(self.eval_repo.resolve()))
        self.assertEqual(meta["eval_repo_source"], "--kernelbench-root")
        self.assertEqual(meta["judge"]["eval_repo"], str(self.eval_repo.resolve()))

    def test_run_musa_exports_the_resolved_root_to_the_evaluator(self):
        candidate = self.root / "candidate.py"
        candidate.write_text(_problem_source("return x * 2.0"), encoding="utf-8")
        captured: dict[str, str | None] = {}
        # ``stark.cli`` is the compatibility namespace that actually executes the
        # CLI module; patch the evaluator class it imported, not the src copy.
        original_evaluate = stark_cli.KernelBenchPaperEvaluator.evaluate

        def fake_evaluate(self, task, code, config):
            captured["root"] = os.environ.get("KERNELWEAVER_KERNELBENCH_ROOT")
            return original_evaluate(self, task, code, config)

        saved = os.environ.pop("KERNELWEAVER_KERNELBENCH_ROOT", None)
        try:
            with patch.object(stark_cli.KernelBenchPaperEvaluator, "evaluate", fake_evaluate):
                code = main(
                    [
                        "run-musa",
                        "--task-dir",
                        str(self.task_dir),
                        "--output-dir",
                        str(self.root / "run_env_export"),
                        "--candidate",
                        str(candidate),
                        "--kernelbench-root",
                        str(self.eval_repo),
                        "--no-isolation",
                    ]
                )
        finally:
            if saved is not None:
                os.environ["KERNELWEAVER_KERNELBENCH_ROOT"] = saved
        self.assertEqual(code, 0)
        self.assertEqual(captured["root"], str(self.eval_repo.resolve()))
        self.assertEqual(os.environ.get("KERNELWEAVER_KERNELBENCH_ROOT"), saved)

    def test_run_musa_without_eval_repo_fails_closed(self):
        candidate = self.root / "candidate.py"
        candidate.write_text(_problem_source("return x * 2.0"), encoding="utf-8")
        saved = os.environ.pop("KERNELWEAVER_KERNELBENCH_ROOT", None)
        try:
            with self.assertRaises(SystemExit) as ctx:
                main(
                    [
                        "run-musa",
                        "--task-dir",
                        str(self.task_dir),
                        "--output-dir",
                        str(self.root / "out_none"),
                        "--candidate",
                        str(candidate),
                    ]
                )
        finally:
            if saved is not None:
                os.environ["KERNELWEAVER_KERNELBENCH_ROOT"] = saved
        self.assertIn("KernelBench", str(ctx.exception))

    def test_judge_repo_must_be_the_musa_fork(self):
        plain = self.root / "plain_judge_repo"
        runner = plain / "musa_operator_eval" / "evaluator" / "run_task.py"
        runner.parent.mkdir(parents=True)
        runner.write_text("import sys\nsys.exit(0)\n", encoding="utf-8")
        with self.assertRaises(SystemExit) as ctx:
            main(
                [
                    "run-musa",
                    "--task-dir",
                    str(self.task_dir),
                    "--output-dir",
                    str(self.root / "out_plain"),
                    "--judge",
                    "run_task",
                    "--judge-repo",
                    str(plain),
                ]
            )
        self.assertIn("not a MUSA-aware KernelBench fork", str(ctx.exception))

    def _strict_judge_args(self, fake_repo: Path, output: Path, extra: list[str] | None = None) -> list[str]:
        candidate = self.root / "candidate_strict.py"
        candidate.write_text(_problem_source("return x * 2.0"), encoding="utf-8")
        args = [
            "run-musa",
            "--task-dir",
            str(self.task_dir),
            "--output-dir",
            str(output),
            "--candidate",
            str(candidate),
            "--judge",
            "run_task",
            "--judge-repo",
            str(fake_repo),
            "--no-isolation",
        ]
        if extra:
            args.extend(extra)
        return args

    def test_strict_judge_pass_keeps_exit_zero(self):
        fake_repo = MusaJudgeAdapterTests._fake_repo_for(self.root / "judge_strict_ok", passed=True)
        output = self.root / "run_strict_ok"
        code = main(self._strict_judge_args(fake_repo, output, ["--require-judge-pass"]))
        self.assertEqual(code, 0)
        payload = json.loads((output / "run.json").read_text(encoding="utf-8"))
        self.assertTrue(payload["judge"]["passed"])

    def test_strict_judge_failure_returns_two_after_saving(self):
        fake_repo = MusaJudgeAdapterTests._fake_repo_for(self.root / "judge_strict_fail", passed=False)
        output = self.root / "run_strict_fail"
        code = main(self._strict_judge_args(fake_repo, output, ["--require-judge-pass"]))
        self.assertEqual(code, 2)
        payload = json.loads((output / "run.json").read_text(encoding="utf-8"))
        self.assertFalse(payload["judge"]["passed"])
        self.assertIn("returncode", payload["judge"])
        self.assertIn("report_path", payload["judge"])
        self.assertTrue((output / "best_code.py").is_file())

    def test_default_exit_stays_zero_when_the_judge_fails(self):
        fake_repo = MusaJudgeAdapterTests._fake_repo_for(self.root / "judge_default_fail", passed=False)
        output = self.root / "run_default_fail"
        code = main(self._strict_judge_args(fake_repo, output))
        self.assertEqual(code, 0)
        payload = json.loads((output / "run.json").read_text(encoding="utf-8"))
        self.assertFalse(payload["judge"]["passed"])

    def test_require_judge_pass_needs_the_run_task_judge(self):
        with self.assertRaises(SystemExit) as ctx:
            main(
                [
                    "run-musa",
                    "--task-dir",
                    str(self.task_dir),
                    "--output-dir",
                    str(self.root / "out_flag"),
                    "--require-judge-pass",
                ]
            )
        self.assertIn("requires --judge run_task", str(ctx.exception))

    def test_require_judge_pass_rejects_static_only(self):
        fake_repo = MusaJudgeAdapterTests._fake_repo_for(self.root / "judge_strict_static")
        with self.assertRaises(SystemExit) as ctx:
            main(
                [
                    "run-musa",
                    "--task-dir",
                    str(self.task_dir),
                    "--output-dir",
                    str(self.root / "out_flag_static"),
                    "--judge",
                    "run_task",
                    "--judge-repo",
                    str(fake_repo),
                    "--judge-static-only",
                    "--require-judge-pass",
                ]
            )
        self.assertIn("judge-static-only", str(ctx.exception))


class MusaJudgeAdapterTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _fake_repo(self) -> Path:
        return self._fake_repo_for(self.root / "musa_repo")

    @staticmethod
    def _fake_repo_for(repo: Path, passed: bool = True) -> Path:
        fork = repo / "src" / "kernelbench"
        fork.mkdir(parents=True, exist_ok=True)
        (fork / "__init__.py").write_text("", encoding="utf-8")
        (fork / "gpu.py").write_text("def is_gpu_available():\n    return False\n", encoding="utf-8")
        runner = repo / "musa_operator_eval" / "evaluator" / "run_task.py"
        runner.parent.mkdir(parents=True)
        report_line = (
            "report = {'summary': {'passed_overall': "
            + ("True" if passed else "False")
            + ", 'exit_code': 0, 'cases': 2, 'passed': 2, 'failed': 0, 'skipped': 0}, 'cases': []}"
        )
        runner.write_text(
            "\n".join(
                [
                    "import argparse, json",
                    "p = argparse.ArgumentParser()",
                    "p.add_argument('--task-dir')",
                    "p.add_argument('--submission')",
                    "p.add_argument('--output')",
                    "p.add_argument('--build-dir')",
                    "p.add_argument('--generated-dir')",
                    "p.add_argument('--precision')",
                    "p.add_argument('--backend')",
                    "p.add_argument('--static-only', action='store_true')",
                    "a = p.parse_args()",
                    report_line,
                    "open(a.output, 'w').write(json.dumps(report))",
                ]
            ),
            encoding="utf-8",
        )
        return repo

    def test_infer_precision_from_task_contract(self):
        task = _write_task(self.root / "task")
        self.assertEqual(infer_precision(task), "fp32")
        (task / "task.json").write_text(
            json.dumps({"tensor_contract": {"input_dtypes": ["float16"]}}), encoding="utf-8"
        )
        self.assertEqual(infer_precision(task), "fp16")

    def test_judge_payload_records_path_hash_and_summary(self):
        repo = self._fake_repo()
        task = _write_task(self.root / "task")
        submission = self.root / "model_new.py"
        submission.write_text(_problem_source(), encoding="utf-8")
        config = MusaJudgeConfig(eval_repo=repo, task_dir=task)
        payload = run_musa_judge(config, submission, self.root / "judge_out")
        self.assertTrue(payload["passed"])
        self.assertEqual(payload["kind"], "run_task")
        self.assertEqual(payload["returncode"], 0)
        self.assertEqual(payload["summary"]["cases"], 2)
        self.assertEqual(payload["runner_sha256"], sha256_file(payload["runner"]))
        self.assertTrue(Path(payload["report_path"]).is_file())

    def test_attach_judge_updates_run_json(self):
        run_dir = self.root / "run"
        run_dir.mkdir()
        (run_dir / "best_code.py").write_text("class ModelNew: pass\n", encoding="utf-8")
        (run_dir / "run.json").write_text(json.dumps({"task_name": "t", "nodes": {}}), encoding="utf-8")
        payload = {"kind": "run_task", "runner": "/tmp/run_task.py", "eval_repo_commit": "abc", "returncode": 0}
        attach_judge_to_run(run_dir / "run.json", payload)
        saved = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["judge"]["kind"], "run_task")
        self.assertEqual(saved["run_meta"]["judge_commit"], "abc")
        self.assertEqual(find_run_candidate(run_dir), run_dir / "best_code.py")


class CostLedgerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _load_module(self):
        spec = importlib.util.spec_from_file_location(
            "musa_budget_ledger_test", ROOT / "scripts" / "musa_budget_ledger.py"
        )
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        return module

    def _write_run(self, name: str, prompt: int, completion: int, cost=None) -> Path:
        run_dir = self.root / name
        run_dir.mkdir()
        payload = {
            "task_name": name,
            "run_profile": "main",
            "search_profile": "main_memory_longterm",
            "backend": "musa",
            "run_meta": {
                "framework": "kernelweaver",
                "framework_commit": "deadbeef",
                "backend": "musa",
                "device": "musa:0",
                "memory_profile": "longterm",
                "attempts_budget": 5,
                "cost_cny": cost,
                "tokens": {
                    "requests": 2,
                    "prompt_tokens": prompt,
                    "completion_tokens": completion,
                    "total_tokens": prompt + completion,
                },
                "provider": {"providers": [{"role": "plan", "profile": "openai-compatible", "model": "mock-model"}]},
                "hostname": "h",
                "environment": {"snapshot_id": "snap", "device_instance_id": "dev"},
                "judge_commit": "judge-sha",
            },
        }
        (run_dir / "run.json").write_text(json.dumps(payload), encoding="utf-8")
        return run_dir / "run.json"

    def test_recorded_cost_wins_and_is_appended(self):
        module = self._load_module()
        run = self._write_run("a", 1000, 500, cost=0.0123)
        row = module.load_usage(run)
        self.assertEqual(module.resolve_cost(row, 3.0, 15.0), (0.0123, "recorded"))
        ledger = self.root / "ledger.jsonl"
        old_argv = sys.argv
        try:
            sys.argv = [
                "musa_budget_ledger.py",
                "--runs",
                str(run),
                "--out",
                str(ledger),
                "--json",
            ]
            self.assertEqual(module.main(), 0)
        finally:
            sys.argv = old_argv
        line = json.loads(ledger.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(line["estimated_cny"], 0.0123)
        self.assertEqual(line["memory_profile"], "longterm")

    def test_estimate_and_gate(self):
        module = self._load_module()
        run = self._write_run("b", 1_000_000, 0)
        row = module.load_usage(run)
        cost, source = module.resolve_cost(row, 50.0, 0.0)
        self.assertEqual(source, "estimated")
        self.assertAlmostEqual(cost, 50.0)
        self.assertEqual(module.decision(cost, 40.0, 50.0), "hard_stop")
        self.assertEqual(module.decision(None, 40.0, 50.0), "usage_only")


class RunMetaHelperTests(unittest.TestCase):
    def test_save_run_persists_run_meta(self):
        from src.io import save_run
        from src.models import RunResult

        with tempfile.TemporaryDirectory() as tmp:
            node = {
                "root": SearchNode(node_id="root", parent_id=None, depth=0, code="x", origin="root")
            }
            result = RunResult(
                task_name="t",
                config=StarkConfig(),
                best_node_id="root",
                leaderboard=["root"],
                nodes=node,
                selection_history=[],
                stats={},
            )
            path = save_run(result, tmp, run_meta={"framework": "kernelweaver"})
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["run_meta"]["framework"], "kernelweaver")


if __name__ == "__main__":
    unittest.main()
