import ast
import importlib.util
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.backends import (
    KERNELBENCH_BACKENDS,
    backend_device_type,
    is_musa_backend,
    is_supported_kernelbench_backend,
    normalize_backend,
)
from src.config import backend_choices, validate_backend
from src.core.loader import KernelBenchLoader, MusaTaskLoadError, MusaTaskLoader
from src.evaluation import musa_runtime
from src.evaluation.evaluator_paper import (
    KernelBenchPaperEvaluator,
    _accepts_keyword,
    _paper_exception_stage,
    _paper_failure_from_metadata,
    _static_audit_enabled,
)
from src.models import StarkConfig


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


def _write_problem(root: Path, directory: str, filename: str) -> Path:
    level_dir = root / "KernelBench" / directory
    level_dir.mkdir(parents=True, exist_ok=True)
    problem_path = level_dir / filename
    problem_path.write_text(_problem_source(), encoding="utf-8")
    return problem_path


class BackendTests(unittest.TestCase):
    def test_musa_is_a_first_class_kernelbench_backend(self):
        self.assertIn("musa", KERNELBENCH_BACKENDS)
        self.assertIn("musa", backend_choices())
        self.assertTrue(is_supported_kernelbench_backend("musa"))
        self.assertTrue(is_musa_backend(" MUSA "))
        self.assertEqual(normalize_backend("MUSA"), "musa")
        self.assertEqual(backend_device_type("musa"), "musa")
        self.assertEqual(backend_device_type("cuda"), "cuda")
        self.assertIsNone(backend_device_type("triton"))

    def test_validate_backend_rejects_unknown_names(self):
        self.assertEqual(validate_backend("musa"), "musa")
        with self.assertRaises(ValueError):
            validate_backend("cuda-musa")


class MusaScaffoldTests(unittest.TestCase):
    def setUp(self):
        self.loader = KernelBenchLoader()
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_a_tier_scaffold_uses_musa_extension_loader(self):
        _write_problem(self.root, "level1", "7_Add.py")
        task = self.loader.load_official_problem(self.root, 1, 7, backend="musa", tier="A_kernel")
        source = task.source_code
        self.assertEqual(task.backend, "musa")
        self.assertIn("a_kernel", task.tags)
        self.assertIn("from kernelbench.musa_extension import load_inline", source)
        self.assertNotIn("from torch.utils.cpp_extension import load_inline", source)
        self.assertIn("MUSA_CPP_SRC", source)
        self.assertIn("MUSA_CU_SRC", source)
        self.assertIn("#include <musa_runtime.h>", source)
        self.assertIn("functions=functions", source)
        self.assertIn("_stark_exported_functions", source)
        anchors = [region.anchor_name for region in task.grounded_regions]
        self.assertIn("musa_cpp", anchors)
        self.assertIn("musa_cu", anchors)
        ast.parse(source)

    def test_b_tier_scaffold_is_library_only(self):
        _write_problem(self.root, "level1", "8_Add.py")
        task = self.loader.load_official_problem(self.root, 1, 8, backend="musa", tier="B_library")
        source = task.source_code
        self.assertIn("b_library", task.tags)
        self.assertIn("MUSA_TIER = 'B_library'", source)
        self.assertIn("import torch_musa", source)
        self.assertIn("musa_library", [region.anchor_name for region in task.grounded_regions])
        self.assertNotIn("kernelbench.musa_extension", source)
        self.assertNotIn("MUSA_CU_SRC", source)
        ast.parse(source)

    def test_invalid_musa_tier_is_rejected(self):
        _write_problem(self.root, "level1", "9_Add.py")
        with self.assertRaises(ValueError):
            self.loader.load_official_problem(self.root, 1, 9, backend="musa", tier="C_tier")

    def test_musa_level_suffix_directory_is_a_fallback(self):
        _write_problem(self.root, "level1_musa", "7_Add.py")
        task = self.loader.load_official_problem(self.root, 1, 7, backend="musa")
        self.assertIn("7_Add.py", task.source_origin)
        self.assertEqual(task.backend, "musa")


class MusaTaskLoaderTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.task_dir = self.root / "gemm_a"
        self.task_dir.mkdir()
        (self.task_dir / "problem.py").write_text(_problem_source("return x + 1.0"), encoding="utf-8")
        (self.task_dir / "task.json").write_text(
            json.dumps(
                {
                    "tier": "A_kernel",
                    "id": "gemm_a_v0",
                    "family": "gemm",
                    "problem_file": "problem.py",
                    "tensor_contract": {"input_dtypes": ["float32"]},
                    "tolerance_profiles": {
                        "default": {"float32": {"atol": 0.001, "rtol": 0.001, "max_abs_error": 0.05}}
                    },
                }
            ),
            encoding="utf-8",
        )
        (self.task_dir / "public_cases.json").write_text(
            json.dumps({"cases": [{"case_id": "smoke_001", "seed": 1}]}), encoding="utf-8"
        )

    def tearDown(self):
        self._tmp.cleanup()

    def test_load_task_package(self):
        task = MusaTaskLoader().load_task_package(self.task_dir)
        self.assertEqual(task.name, "gemm_a_v0")
        self.assertEqual(task.backend, "musa")
        self.assertEqual(task.benchmark_family, "musa_eval")
        self.assertIn("a_kernel", task.tags)
        self.assertEqual(task.source_root, str(self.task_dir.resolve()))
        self.assertIn("from kernelbench.musa_extension import load_inline", task.source_code)

    def test_private_package_is_rejected(self):
        private_dir = self.root / "private" / "gemm_a"
        shutil.copytree(self.task_dir, private_dir)
        with self.assertRaises(MusaTaskLoadError):
            MusaTaskLoader().load_task_package(private_dir)

    def test_invalid_tier_is_rejected(self):
        payload = json.loads((self.task_dir / "task.json").read_text(encoding="utf-8"))
        payload["tier"] = "B_unknown"
        (self.task_dir / "task.json").write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaises(MusaTaskLoadError):
            MusaTaskLoader().load_task_package(self.task_dir)


class MusaEvaluatorUnitTests(unittest.TestCase):
    def test_static_audit_defaults_on_for_musa(self):
        self.assertTrue(_static_audit_enabled(StarkConfig(), "musa"))
        self.assertFalse(_static_audit_enabled(StarkConfig(), "cuda"))
        self.assertFalse(_static_audit_enabled(StarkConfig(kernelbench_static_check=False), "musa"))
        self.assertTrue(_static_audit_enabled(StarkConfig(kernelbench_static_check=True), "cuda"))

    def test_static_check_keyword_detection(self):
        def with_keyword(static_check=False):
            return static_check

        def without_keyword():
            return None

        self.assertTrue(_accepts_keyword(with_keyword, "static_check"))
        self.assertFalse(_accepts_keyword(without_keyword, "static_check"))

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "torch is required")
    def test_musa_exception_classification(self):
        import torch

        self.assertEqual(
            _paper_exception_stage(torch, RuntimeError("MUSA extension build failed for x: mcc fatal"), backend="musa"),
            ("compile", "musa_compile_error"),
        )
        stage, failure_type = _paper_exception_stage(
            torch, RuntimeError("MUSA kernel launch error: invalid configuration argument"), backend="musa"
        )
        self.assertEqual(stage, "runtime")

    def test_static_audit_failure_is_a_compile_failure(self):
        stage, failure_type = _paper_failure_from_metadata(
            {"static_audit_errors": ["Imports non-whitelisted library: kernelbench"]}, backend="musa"
        )
        self.assertEqual((stage, failure_type), ("compile", "static_audit_error"))

    def test_musa_lazy_build_failure_is_musa_compile(self):
        stage, failure_type = _paper_failure_from_metadata(
            {"runtime_error": "MUSA extension build failed for x: mcc fatal"}, backend="musa"
        )
        self.assertEqual((stage, failure_type), ("compile", "musa_compile_error"))

    def test_musa_snapshot_logs(self):
        environment = musa_runtime.MusaEnvironment(
            device="musa:0",
            device_name="MTT S4000",
            platform="musa",
            torch_version="2.2.0",
            torch_musa_version="1.3.0",
            torchada_version="0.1.74",
            snapshot_id="snap",
            device_instance_id="dev",
            musa_visible_devices="0",
            musa_home=None,
            torch_extensions_dir=None,
            device_count=1,
        )
        logs = musa_runtime.snapshot_logs(environment)
        self.assertIn("musa_device=musa:0", logs)
        self.assertIn("musa_device_name=MTT S4000", logs)
        self.assertIn("snapshot_id=snap", logs)
        self.assertIn("device_instance_id=dev", logs)
        self.assertIn("musa_home=unset", logs)

    def test_source_root_candidates_honours_env_override(self):
        with patch.dict(os.environ, {"KERNELWEAVER_KERNELBENCH_ROOT": "/opt/musa/kb"}, clear=False):
            candidates = musa_runtime.source_root_candidates(None)
        self.assertIn(Path("/opt/musa/kb/src"), candidates)

    def test_evaluator_fails_closed_without_musa_environment(self):
        from src.models import TaskSpec

        task = TaskSpec(
            name="musa_task",
            description="musa",
            source_code="",
            reference_code="",
            function_name="ModelNew",
            reference_function_name="Model",
            test_cases=[],
            benchmark_cases=[],
            backend="musa",
            entry_kind="model_class",
        )
        config = StarkConfig(kernelbench_static_check=True)
        with patch.dict(os.environ, {"STARK_PAPER_EVAL_ISOLATION": "0"}):
            with patch.object(
                musa_runtime,
                "probe_musa_environment",
                side_effect=musa_runtime.MusaEnvironmentError("no device"),
            ):
                result = KernelBenchPaperEvaluator().evaluate(task, "class ModelNew: pass", config)
        self.assertTrue(result.is_failure)
        self.assertEqual(result.failure_type, "musa_environment_error")
        self.assertFalse(result.compile_ok)

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "torch is required")
    def test_evaluator_passes_musa_device_backend_and_static_check(self):
        from src.models import TaskSpec

        class FakeDevice:
            type = "musa"

            def __str__(self):
                return "musa:0"

        environment = musa_runtime.MusaEnvironment(
            device=FakeDevice(),
            device_name="MTT S4000",
            platform="musa",
            torch_version="2.2.0",
            torch_musa_version="1.3.0",
            torchada_version="0.1.74",
            snapshot_id="snap",
            device_instance_id="dev",
            musa_visible_devices="0",
            musa_home=None,
            torch_extensions_dir=None,
            device_count=1,
        )
        captured = {}

        class FakeResult:
            compiled = True
            correctness = True
            runtime = 1.5
            ref_runtime = 3.0
            metadata = {"device": "musa:0", "hardware": "MTT S4000", "tier": "A_kernel"}

        def fake_eval(static_check=False, **kwargs):
            captured.update(kwargs)
            captured["static_check"] = static_check
            return FakeResult()

        def fake_measure_ref(**kwargs):
            return {"mean": 3.0}

        task = TaskSpec(
            name="musa_task",
            description="musa",
            source_code="",
            reference_code="",
            function_name="ModelNew",
            reference_function_name="Model",
            test_cases=[],
            benchmark_cases=[],
            backend="musa",
            entry_kind="model_class",
        )
        config = StarkConfig(
            kernelbench_static_check=True,
            num_correct_trials=2,
            num_perf_trials=3,
            device="musa:0",
        )
        with patch.dict(os.environ, {"STARK_PAPER_EVAL_ISOLATION": "0"}):
            with patch.object(musa_runtime, "probe_musa_environment", return_value=environment):
                with patch(
                    "src.evaluation.evaluator_paper._load_official_kernelbench_symbols",
                    return_value=(fake_eval, fake_measure_ref),
                ):
                    with patch("torch.cuda.is_available", side_effect=AssertionError("must not be called")):
                        result = KernelBenchPaperEvaluator().evaluate(task, "class ModelNew: pass", config)

        self.assertFalse(result.is_failure)
        self.assertEqual(captured["backend"], "musa")
        self.assertTrue(captured["static_check"])
        self.assertEqual(captured["num_correct_trials"], 2)
        self.assertEqual(captured["num_perf_trials"], 3)
        self.assertIn("musa_device=musa:0", result.logs)
        self.assertIn("static_audit=requested", result.logs)

    def test_musa_device_type_strings_do_not_need_torch_musa_on_import(self):
        # The evaluator only imports torch inside the probe path; importing the
        # helper module on a CPU-only host must stay side-effect free.
        self.assertEqual(musa_runtime.MUSA_DEVICE_TYPE, "musa")
        self.assertEqual(musa_runtime.DEFAULT_MUSA_DEVICE, "musa:0")


if __name__ == "__main__":
    unittest.main()
