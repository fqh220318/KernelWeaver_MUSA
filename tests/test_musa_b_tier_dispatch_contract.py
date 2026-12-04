import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.evaluation.evaluator_paper import _musa_b_tier_trace_error
from src.musa_contract import MusaTaskContract


def _contract(expected_paths=("fused_library",)) -> MusaTaskContract:
    return MusaTaskContract(
        tier="B_library",
        input_dtypes=("float16",),
        dtype="float16",
        tolerance_profile="default",
        tolerance_profiles={"default": {"float16": {"atol": 0.01, "rtol": 0.01}}},
        library_policy={},
        kernel_scope=None,
        frozen_paths=(),
        expected_paths=tuple(expected_paths),
    )


def _task(**kwargs):
    return SimpleNamespace(
        tags=["b_library", "musa"],
        musa_contract=kwargs.get("musa_contract", _contract()),
    )


class MusaBTierDispatchContractTests(unittest.TestCase):
    def test_contract_from_package_collects_public_expected_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task_json = {
                "tier": "B_library",
                "tensor_contract": {"input_dtypes": ["float16"]},
                "tolerance_profiles": {
                    "default": {"float16": {"atol": 0.01, "rtol": 0.01}}
                },
                "library_policy": {},
                "starter": {"frozen": []},
            }
            public_cases = [
                {"case_id": "smoke_001", "expected_path": "fused_library"},
                {"case_id": "smoke_002", "expected_path": "fused_library"},
            ]
            contract = MusaTaskContract.from_task_package(root, task_json, public_cases)
        self.assertEqual(contract.expected_paths, ("fused_library",))

    def test_missing_trace_is_reported(self):
        error = _musa_b_tier_trace_error(
            _task(), "class ModelNew:\n    def forward(self, x):\n        return x\n", "musa"
        )
        self.assertIsNotNone(error)
        self.assertIn("b_tier_dispatch_trace_missing", error)

    def test_expected_path_literal_is_accepted(self):
        code = (
            "class ModelNew:\n"
            "    def forward(self, x):\n"
            "        _stark_dispatch_trace('fused_library')\n"
            "        return torch.bmm(x, x)\n"
        )
        self.assertIsNone(_musa_b_tier_trace_error(_task(), code, "musa"))

    def test_mismatched_literal_is_rejected_with_expected_path(self):
        code = (
            "class ModelNew:\n"
            "    def forward(self, x):\n"
            "        fused = callable(getattr(torch, '_grouped_mm', None))\n"
            "        _stark_dispatch_trace('fused_library' if fused else 'library_composition')\n"
            "        return torch.bmm(x, x)\n"
        )
        error = _musa_b_tier_trace_error(_task(), code, "musa")
        self.assertIsNotNone(error)
        self.assertIn("b_tier_dispatch_trace_path_mismatch", error)
        self.assertIn("library_composition", error)
        self.assertIn("fused_library", error)

    def test_no_expected_paths_keeps_old_presence_only_behaviour(self):
        code = (
            "class ModelNew:\n"
            "    def forward(self, x):\n"
            "        _stark_dispatch_trace('library_composition')\n"
            "        return x\n"
        )
        task = _task(musa_contract=None)
        self.assertIsNone(_musa_b_tier_trace_error(task, code, "musa"))


    def test_variable_path_call_is_not_rejected(self):
        code = (
            "class ModelNew:\n"
            "    def forward(self, x):\n"
            "        selected = 'fused_library' if x.numel() > 4 else 'library_composition'\n"
            "        _stark_dispatch_trace(selected)\n"
            "        return x\n"
        )
        self.assertIsNone(_musa_b_tier_trace_error(_task(), code, "musa"))

    def test_keyword_path_is_recognized(self):
        code = (
            "class ModelNew:\n"
            "    def forward(self, x):\n"
            "        _stark_dispatch_trace(selected_path='fused_library')\n"
            "        return x\n"
        )
        self.assertIsNone(_musa_b_tier_trace_error(_task(), code, "musa"))

    def test_unreachable_literal_call_does_not_count(self):
        code = (
            "class ModelNew:\n"
            "    def forward(self, x):\n"
            "        if False:\n"
            "            _stark_dispatch_trace('fused_library')\n"
            "        return x\n"
        )
        error = _musa_b_tier_trace_error(_task(), code, "musa")
        self.assertIsNotNone(error)
        self.assertIn("b_tier_dispatch_trace_missing", error)

    def test_unreachable_mismatched_literal_is_not_rejected(self):
        code = (
            "class ModelNew:\n"
            "    def forward(self, x):\n"
            "        _stark_dispatch_trace('fused_library')\n"
            "        if False:\n"
            "            _stark_dispatch_trace('library_composition')\n"
            "        return x\n"
        )
        self.assertIsNone(_musa_b_tier_trace_error(_task(), code, "musa"))

    def test_comment_and_string_mentions_do_not_count(self):
        code = (
            "class ModelNew:\n"
            "    def forward(self, x):\n"
            "        # _stark_dispatch_trace('fused_library')\n"
            "        note = \"_stark_dispatch_trace('fused_library')\"\n"
            "        return x\n"
        )
        error = _musa_b_tier_trace_error(_task(), code, "musa")
        self.assertIsNotNone(error)
        self.assertIn("b_tier_dispatch_trace_missing", error)

    def test_trace_call_in_another_function_does_not_count(self):
        code = (
            "def _record():\n"
            "    _stark_dispatch_trace('fused_library')\n"
            "\n"
            "class ModelNew:\n"
            "    def forward(self, x):\n"
            "        return x\n"
        )
        error = _musa_b_tier_trace_error(_task(), code, "musa")
        self.assertIsNotNone(error)
        self.assertIn("b_tier_dispatch_trace_missing", error)

    def test_reachable_literal_mismatch_is_rejected(self):
        code = (
            "class ModelNew:\n"
            "    def forward(self, x):\n"
            "        _stark_dispatch_trace('custom_fallback')\n"
            "        return x\n"
        )
        error = _musa_b_tier_trace_error(_task(), code, "musa")
        self.assertIsNotNone(error)
        self.assertIn("b_tier_dispatch_trace_path_mismatch", error)

    def test_literal_in_true_branch_counts(self):
        code = (
            "class ModelNew:\n"
            "    def forward(self, x):\n"
            "        if True:\n"
            "            _stark_dispatch_trace('fused_library')\n"
            "        return x\n"
        )
        self.assertIsNone(_musa_b_tier_trace_error(_task(), code, "musa"))

    def test_syntax_error_is_deferred_to_compile(self):
        code = "class ModelNew:\n    def forward(self, x):\n        return (\n"
        self.assertIsNone(_musa_b_tier_trace_error(_task(), code, "musa"))

    def test_multi_case_expected_paths_accept_any_expected_literal(self):
        task = _task(musa_contract=_contract(("fused_library", "library_composition")))
        code = (
            "class ModelNew:\n"
            "    def forward(self, x):\n"
            "        _stark_dispatch_trace('library_composition')\n"
            "        return x\n"
        )
        self.assertIsNone(_musa_b_tier_trace_error(task, code, "musa"))

    def test_constant_false_ifexp_ignores_unreachable_literal(self):
        code = (
            "class ModelNew:\n"
            "    def forward(self, x):\n"
            "        _stark_dispatch_trace('custom_fallback' if False else 'fused_library')\n"
            "        return x\n"
        )
        self.assertIsNone(_musa_b_tier_trace_error(_task(), code, "musa"))

    def test_constant_true_ifexp_ignores_unreachable_else(self):
        code = (
            "class ModelNew:\n"
            "    def forward(self, x):\n"
            "        _stark_dispatch_trace('fused_library' if True else 'custom_fallback')\n"
            "        return x\n"
        )
        self.assertIsNone(_musa_b_tier_trace_error(_task(), code, "musa"))

    def test_constant_true_ifexp_still_rejects_reachable_bad_literal(self):
        code = (
            "class ModelNew:\n"
            "    def forward(self, x):\n"
            "        _stark_dispatch_trace('custom_fallback' if True else 'fused_library')\n"
            "        return x\n"
        )
        error = _musa_b_tier_trace_error(_task(), code, "musa")
        self.assertIsNotNone(error)
        self.assertIn("b_tier_dispatch_trace_path_mismatch", error)
        self.assertIn("custom_fallback", error)

    def test_unknown_condition_ifexp_keeps_both_branches(self):
        code = (
            "class ModelNew:\n"
            "    def forward(self, x):\n"
            "        _stark_dispatch_trace('fused_library' if dynamic else 'custom_fallback')\n"
            "        return x\n"
        )
        error = _musa_b_tier_trace_error(_task(), code, "musa")
        self.assertIsNotNone(error)
        self.assertIn("b_tier_dispatch_trace_path_mismatch", error)
        self.assertIn("custom_fallback", error)

if __name__ == "__main__":
    unittest.main()
