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


if __name__ == "__main__":
    unittest.main()
