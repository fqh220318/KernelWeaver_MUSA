"""Regression tests for the KernelWeaver MUSA port fixes.

They cover the framework defects the MUSA review traced to the port itself:
scaffold signature truncation, anchor normalization dropping out-of-anchor
repairs, the lost failure excerpt, the B-tier import whitelist, the submission
fallback to the root scaffold, and the graded dtype/tolerance contract.
"""

import ast
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from src.core.loader import KernelBenchLoader, MusaTaskLoader
from src.core.tree import select_submission_node
from src.musa_contract import (
    MusaContractError,
    MusaTaskContract,
    filter_allowed_imports,
    import_is_allowed,
)
from src.models import SearchNode, StarkConfig, TaskSpec
from src.utils import (
    AnchorScaffoldError,
    extract_anchor_names,
    failure_log_excerpt,
    normalize_anchor_scaffold,
    preserve_anchor_scaffold,
    scan_anchor_regions,
)

TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None


def _task_json(tier, dtype, tolerance, policy=None, scope=None):
    return {
        "tier": tier,
        "tensor_contract": {"input_dtypes": [dtype]},
        "tolerance_profiles": {"default": {dtype: tolerance}},
        "library_policy": policy or {},
        "kernel_scope": scope,
        "starter": {"frozen": ["task.json", "problem.py"]},
    }


def _contract(task_json, root=".", cases=None):
    return MusaTaskContract.from_task_package(root, task_json, cases or [])


def _node(node_id, code, *, compile_ok=False, correct=False, stage=None, depth=1):
    return SearchNode(
        node_id=node_id,
        parent_id="root",
        depth=depth,
        code=code,
        origin="plan_code",
        compile_ok=compile_ok,
        correct=correct,
        latest_failure_stage=stage,
    )


class SignatureExtractionTests(unittest.TestCase):
    def test_multiline_signature_keeps_defaults_and_annotations(self):
        source = (
            "class Model:\n"
            "    def __init__(self, in_features, out_features, kernel_size,\n"
            "                 num_groups, bias_shape=(1, 1, 1)):\n"
            "        self.num_groups = num_groups\n"
            "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n"
            "        return x\n"
        )
        module = ast.parse(source)
        init_node = module.body[0].body[0]
        forward_node = module.body[0].body[1]
        loader = KernelBenchLoader()
        self.assertEqual(
            loader._extract_signature(source, init_node),
            "__init__(self, in_features, out_features, kernel_size, num_groups, bias_shape=(1, 1, 1))",
        )
        self.assertEqual(
            loader._extract_signature(source, forward_node),
            "forward(self, x: torch.Tensor)",
        )

    def test_signature_survives_append_class_body(self):
        source = (
            "import torch\n"
            "import torch.nn as nn\n"
            "class Model(nn.Module):\n"
            "    def __init__(self,\n"
            "                 self_ignored,\n"
            "                 *args,\n"
            "                 scale=1.0,\n"
            "                 **kwargs):\n"
            "        super().__init__()\n"
            "    def forward(self, x):\n"
            "        return x\n"
            "def get_init_inputs():\n"
            "    return []\n"
            "def get_inputs():\n"
            "    return []\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            problem = Path(tmpdir) / "problem.py"
            problem.write_text(source, encoding="utf-8")
            info = KernelBenchLoader()._inspect_problem(problem)
        self.assertIn("__init__(self, self_ignored, *args, scale=1.0, **kwargs)", info.init_signature)
        parts = ["import torch", "import torch.nn as nn", "", "class ModelNew(nn.Module):"]
        KernelBenchLoader()._append_class_body(parts, info, level=1, forward_intro=[])
        ast.parse("\n".join(parts))


class AnchorParserTests(unittest.TestCase):
    def test_single_parser_rejects_nested_duplicate_and_unterminated(self):
        nested = (
            "# <<<IMPROVE:a>>>\n"
            "# <<<IMPROVE:b>>>\n"
            "# <<<END_IMPROVE>>>\n"
            "# <<<END_IMPROVE>>>\n"
        )
        self.assertTrue(scan_anchor_regions(nested).errors)
        duplicate = (
            "# <<<IMPROVE:a>>>\nx\n# <<<END_IMPROVE>>>\n"
            "# <<<IMPROVE:a>>>\ny\n# <<<END_IMPROVE>>>\n"
        )
        self.assertTrue(scan_anchor_regions(duplicate).errors)
        unterminated = "# <<<IMPROVE:a>>>\nx\n"
        self.assertTrue(scan_anchor_regions(unterminated).errors)
        stray_end = "# <<<END_IMPROVE>>>\n"
        self.assertTrue(scan_anchor_regions(stray_end).errors)

    def test_repeated_module_output_is_rejected(self):
        original = (
            "def helper():\n    return 1\n"
            "# <<<IMPROVE:helpers>>>\nold\n# <<<END_IMPROVE>>>\n"
            "class ModelNew:\n    pass\n"
        )
        candidate = (
            "def helper():\n    return 1\n"
            "# <<<IMPROVE:helpers>>>\nnew\n# <<<END_IMPROVE>>>\n"
            "class ModelNew:\n    pass\n"
        ) * 2
        self.assertIsNone(normalize_anchor_scaffold(original, candidate))


class AnchorNormalizationTests(unittest.TestCase):
    def test_body_only_edit_uses_the_trusted_scaffold(self):
        original = "header = 1\n# <<<IMPROVE:x>>>\nold\n# <<<END_IMPROVE>>>\nfooter = 2\n"
        candidate = "header = 1\n# <<<IMPROVE:x>>>\nnew\n# <<<END_IMPROVE>>>\nfooter = 2\n"
        self.assertEqual(
            normalize_anchor_scaffold(original, candidate),
            "header = 1\n# <<<IMPROVE:x>>>\nnew\n# <<<END_IMPROVE>>>\nfooter = 2\n",
        )
        self.assertTrue(preserve_anchor_scaffold(original, candidate))

    def test_out_of_anchor_signature_repair_is_preserved(self):
        # An older scaffold could carry a truncated signature; a model that
        # repairs it must not get the invalid line back.
        original = (
            "def build(a,:\n"
            "    pass\n"
            "# <<<IMPROVE:x>>>\n"
            "old\n"
            "# <<<END_IMPROVE>>>\n"
        )
        candidate = (
            "def build(a, b=1):\n"
            "    pass\n"
            "# <<<IMPROVE:x>>>\n"
            "new\n"
            "# <<<END_IMPROVE>>>\n"
        )
        normalized = normalize_anchor_scaffold(original, candidate)
        self.assertEqual(normalized, candidate)
        ast.parse(normalized)

    def test_unparseable_candidate_falls_back_to_the_valid_merge(self):
        original = "header = 1\n# <<<IMPROVE:x>>>\nold\n# <<<END_IMPROVE>>>\nfooter = 2\n"
        candidate = "changed header\n# <<<IMPROVE:x>>>\nnew\n# <<<END_IMPROVE>>>\nchanged footer\n"
        self.assertEqual(
            normalize_anchor_scaffold(original, candidate),
            "header = 1\n# <<<IMPROVE:x>>>\nnew\n# <<<END_IMPROVE>>>\nfooter = 2\n",
        )

    def test_unsafe_merge_raises_instead_of_restoring_invalid_code(self):
        original = (
            "def build(a,:\n"
            "    pass\n"
            "# <<<IMPROVE:x>>>\n"
            "old\n"
            "# <<<END_IMPROVE>>>\n"
        )
        candidate = (
            "def build(a, b:\n"
            "    pass\n"
            "# <<<IMPROVE:x>>>\n"
            "new\n"
            "# <<<END_IMPROVE>>>\n"
        )
        with self.assertRaises(AnchorScaffoldError):
            normalize_anchor_scaffold(original, candidate)


class FailureExcerptTests(unittest.TestCase):
    def test_first_error_line_wins_over_environment_metadata(self):
        logs = [
            "paper_eval_error: name 'math' is not defined",
            "static_audit=requested",
            "musa_platform=musa",
            "snapshot_id=musa-5f9d7b9dd1233a68",
        ]
        self.assertEqual(
            failure_log_excerpt(logs), "paper_eval_error: name 'math' is not defined"
        )

    def test_multiline_compiler_message_reports_the_fatal_line(self):
        logs = [
            "musa_extension_build_stdout",
            "In file included from /x/musa.cu:1:\n"
            "/x/musa.cu:3:10: fatal error: c10/musa/MUSAGuard.h: No such file or directory",
            "musa_device=musa:0",
        ]
        self.assertEqual(
            failure_log_excerpt(logs),
            "/x/musa.cu:3:10: fatal error: c10/musa/MUSAGuard.h: No such file or directory",
        )

    def test_metadata_only_logs_have_no_excerpt(self):
        self.assertIsNone(failure_log_excerpt(["static_audit=requested", "musa_device=musa:0"]))


class MusaContractTests(unittest.TestCase):
    def test_contract_reads_precision_and_declared_tolerance(self):
        contract = _contract(
            _task_json("B_library", "float16", {"atol": 0.02, "rtol": 0.02, "max_abs_error": 0.05})
        )
        self.assertEqual(contract.precision, "fp16")
        self.assertEqual(contract.tolerance(), {"atol": 0.02, "rtol": 0.02, "max_abs_error": 0.05})
        self.assertEqual(contract.frozen_paths, ("task.json", "problem.py"))

    def test_contract_uses_the_case_declared_profile(self):
        task_json = {
            "tier": "A_kernel",
            "tensor_contract": {"input_dtypes": ["float32"]},
            "tolerance_profiles": {
                "default": {"float32": {"atol": 0.001, "rtol": 0.001}},
                "loose": {"float32": {"atol": 0.02, "rtol": 0.02}},
            },
        }
        contract = _contract(task_json, cases=[{"tolerance_profile": "loose"}])
        self.assertEqual(contract.tolerance(), {"atol": 0.02, "rtol": 0.02})

    def test_contract_refuses_a_missing_tolerance_instead_of_inventing_one(self):
        task_json = {
            "tier": "B_library",
            "tensor_contract": {"input_dtypes": ["bfloat16"]},
            "tolerance_profiles": {"default": {"float16": {"atol": 0.02}}},
        }
        with self.assertRaises(MusaContractError):
            _contract(task_json)

    def test_import_whitelist_matches_the_judge_rule(self):
        policy = {"allowed_libraries": ["libmusa", "libmudnn"], "allowed_symbol_prefixes": ["musa", "mudnn"]}
        self.assertTrue(import_is_allowed("torch", policy))
        self.assertTrue(import_is_allowed("json", policy))
        self.assertTrue(import_is_allowed("torch_musa", policy))
        self.assertTrue(import_is_allowed("mudnn", policy))
        self.assertFalse(import_is_allowed("hashlib", policy))
        self.assertFalse(import_is_allowed("argparse2", policy))

    def test_b_tier_import_filter_drops_hashlib_and_keeps_plumbing(self):
        policy = {"allowed_libraries": ["libmusa"], "allowed_symbol_prefixes": ["musa"]}
        filtered = filter_allowed_imports(
            "import argparse\nimport hashlib\nimport importlib.util\nimport json\nimport torch\n"
            "from pathlib import Path\nimport torch.nn as nn\n",
            policy,
        )
        self.assertNotIn("hashlib", filtered)
        # argparse is stdlib plumbing in the judge's whitelist, so it stays.
        self.assertIn("import argparse", filtered)
        self.assertIn("import importlib.util", filtered)
        self.assertIn("from pathlib import Path", filtered)
        self.assertIn("import torch.nn as nn", filtered)

    def test_musa_scaffold_imports_are_filtered_and_math_is_guaranteed(self):
        loader = KernelBenchLoader()
        policy = {"allowed_libraries": [], "allowed_symbol_prefixes": []}
        b_imports = loader._ensure_musa_imports(
            "import argparse\nimport hashlib\nimport torch\nimport torch.nn as nn",
            tier="B_library",
            library_policy=policy,
        )
        self.assertNotIn("hashlib", b_imports)
        self.assertIn("import torch_musa", b_imports)
        self.assertIn("import math", b_imports)
        self.assertIn("import json", b_imports)
        a_imports = loader._ensure_musa_imports("import torch", tier="A_kernel")
        self.assertIn("import math", a_imports)
        self.assertIn("import hashlib", a_imports)
        self.assertIn("from kernelbench.musa_extension import load_inline", a_imports)


class SubmissionSelectionTests(unittest.TestCase):
    def test_compiled_failure_is_submitted_instead_of_the_root_scaffold(self):
        nodes = {
            "root": _node("root", "scaffold", depth=0, stage="compile"),
            "n1": _node("n1", "broken(", stage="compile"),
            "n2": _node("n2", "def f():\n    return 1\n", stage="correctness", depth=2),
        }
        node_id, reason = select_submission_node(nodes, "root")
        self.assertEqual(node_id, "n2")
        self.assertEqual(reason, "best_parseable_failure")

    def test_compiled_candidates_outrank_uncompiled_ones(self):
        nodes = {
            "root": _node("root", "scaffold", depth=0, stage="compile"),
            "n1": _node("n1", "def f():\n    return 1\n", stage="correctness", depth=2),
            "n2": _node("n2", "def g():\n    return 2\n", compile_ok=True, stage="runtime"),
        }
        self.assertEqual(select_submission_node(nodes, "root")[0], "n2")

    def test_unparseable_only_candidates_keep_the_root(self):
        nodes = {
            "root": _node("root", "scaffold", depth=0, stage="compile"),
            "n1": _node("n1", "def f(:\n", stage="compile"),
        }
        self.assertEqual(
            select_submission_node(nodes, "root"), ("root", "no_submittable_candidate")
        )


@unittest.skipUnless(TORCH_AVAILABLE, "torch is required for the dtype contract")
class PrecisionSettingsTests(unittest.TestCase):
    def test_precision_and_tolerance_come_from_the_task_contract(self):
        import torch
        from src.evaluation.evaluator_paper import _precision_settings, _tolerance_settings

        contract = _contract(
            _task_json("B_library", "bfloat16", {"atol": 0.04, "rtol": 0.04, "max_abs_error": 0.1})
        )
        task = TaskSpec(
            name="t",
            description="d",
            source_code="",
            reference_code="",
            function_name="ModelNew",
            reference_function_name="Model",
            test_cases=[],
            benchmark_cases=[],
            backend="musa",
            musa_contract=contract,
        )
        config = StarkConfig()
        dtype, name = _precision_settings(torch, "musa", task, config)
        self.assertEqual((dtype, name), (torch.bfloat16, "bf16"))
        self.assertEqual(
            _tolerance_settings(task, config),
            {"atol": 0.04, "rtol": 0.04, "max_abs_error": 0.1},
        )

    def test_explicit_config_overrides_the_contract(self):
        import torch
        from src.evaluation.evaluator_paper import _precision_settings, _tolerance_settings

        contract = _contract(_task_json("B_library", "float16", {"atol": 0.02}))
        task = TaskSpec(
            name="t",
            description="d",
            source_code="",
            reference_code="",
            function_name="ModelNew",
            reference_function_name="Model",
            test_cases=[],
            benchmark_cases=[],
            backend="musa",
            musa_contract=contract,
        )
        config = StarkConfig(paper_precision="fp32", paper_tolerance={"atol": 1e-4})
        self.assertEqual(_precision_settings(torch, "musa", task, config), (torch.float32, "fp32"))
        self.assertEqual(_tolerance_settings(task, config), {"atol": 1e-4})


class StaticAuditParameterTests(unittest.TestCase):
    def test_audit_requires_the_task_contract_instead_of_guessing(self):
        from src.evaluation.evaluator_paper import _musa_static_audit

        task = TaskSpec(
            name="t",
            description="d",
            source_code="",
            reference_code="",
            function_name="ModelNew",
            reference_function_name="Model",
            test_cases=[],
            benchmark_cases=[],
            backend="musa",
        )
        with self.assertRaises(ValueError):
            _musa_static_audit(task, "x = 1\n")


class MusaPackageLoadTests(unittest.TestCase):
    def test_package_load_attaches_contract_and_valid_scaffold(self):
        root = Path("/root/MUSA_Operator_Compliance/musa_operator_eval/tasks")
        package = root / "paged_kv_attention_b"
        if not package.is_dir():
            self.skipTest("MUSA evaluation repo is not present")
        task = MusaTaskLoader().load_task_package(package)
        ast.parse(task.source_code)
        self.assertEqual(task.musa_contract.precision, "fp16")
        self.assertNotIn("import hashlib", task.source_code)
        self.assertIn("import math", task.source_code)


class RunArtifactTests(unittest.TestCase):
    def test_run_json_marks_the_submitted_node(self):
        from src.io import save_run
        from src.models import RunResult

        result = RunResult(
            task_name="t",
            config=StarkConfig(),
            best_node_id="n2",
            leaderboard=[],
            nodes={
                "root": _node("root", "scaffold", depth=0, stage="compile"),
                "n2": _node("n2", "def f():\n    return 1\n", depth=1, stage="correctness"),
            },
            selection_history=[],
            stats={"submission_reason": "best_parseable_failure"},
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            run_path = save_run(result, tmpdir)
            payload = json.loads(run_path.read_text(encoding="utf-8"))
            submitted = (Path(tmpdir) / "best_code.py").read_text(encoding="utf-8")
        self.assertEqual(payload["submitted_node_id"], "n2")
        self.assertFalse(payload["submitted_is_root"])
        self.assertEqual(payload["stats"]["submission_reason"], "best_parseable_failure")
        self.assertEqual(submitted, "def f():\n    return 1\n")


if __name__ == "__main__":
    unittest.main()
