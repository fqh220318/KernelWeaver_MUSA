"""The MUSA task-package contract a submission is graded against.

One task directory declares its tier, dtype contract, tolerance profile,
library policy, kernel scope and frozen file list in ``task.json``.  The
loader builds the scaffold from that declaration and the evaluator grades with
it, so both sides read the same object instead of re-deriving a default from
the backend name.

The import rule mirrors ``kernel_static_checker.check_library_whitelist`` from
the evaluation repo: a module is plumbing, or its root is a declared
``allowed_libraries`` entry, or its root contains one of the declared
``allowed_symbol_prefixes``.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


# Verbatim from kernel_static_checker.LIBRARY_PLUMBING_ROOTS: stdlib plumbing
# plus torch/numpy, which no task can be asked to avoid.
LIBRARY_PLUMBING_ROOTS = frozenset({
    "abc", "argparse", "collections", "contextlib", "copy", "ctypes",
    "dataclasses", "enum", "functools", "importlib", "itertools", "json",
    "logging", "math", "operator", "os", "pathlib", "random", "re", "string",
    "sys", "textwrap", "time", "typing", "warnings",
    "numpy", "np",
    "torch",
})

PRECISION_NAME_BY_DTYPE = {
    "float32": "fp32",
    "float": "fp32",
    "float16": "fp16",
    "half": "fp16",
    "bfloat16": "bf16",
}


class MusaContractError(ValueError):
    """A task.json does not declare everything the loader and judge need."""


def normalize_library_name(library: str) -> str:
    """``libmudnn.so.2`` -> ``mudnn``; same rule as the evaluation repo."""
    stem = re.split(r"[/\\]", str(library))[-1]
    stem = stem.split(".")[0]
    if stem.lower().startswith("lib") and len(stem) > 3:
        stem = stem[3:]
    return stem.lower()


@dataclass(frozen=True, slots=True)
class MusaTaskContract:
    tier: str
    input_dtypes: tuple[str, ...]
    dtype: str
    tolerance_profile: str
    tolerance_profiles: dict[str, dict[str, dict[str, float]]]
    library_policy: dict[str, Any]
    kernel_scope: dict[str, Any] | None
    frozen_paths: tuple[str, ...]
    # Dispatch paths the task package's public cases declare (``expected_path``
    # in public_cases.json).  The evaluator's B-tier static gate compares the
    # paths recorded in candidate code against this set so a candidate that
    # records a different path fails fast in the search loop instead of only at
    # the official judge (R3B: kW ragged/paged_kv mislabeled a correct fused
    # implementation as ``library_composition`` and the judge rejected it).
    expected_paths: tuple[str, ...] = ()

    @classmethod
    def from_task_package(
        cls,
        task_root: str | Path,
        task_json: dict[str, Any],
        public_cases: list[dict[str, Any]] | None = None,
    ) -> "MusaTaskContract":
        root = Path(task_root)
        tier = str(task_json.get("tier") or "")
        tensor_contract = task_json.get("tensor_contract") or {}
        dtypes = tensor_contract.get("input_dtypes") if isinstance(tensor_contract, dict) else None
        if not isinstance(dtypes, list) or not dtypes:
            raise MusaContractError(
                f"{root / 'task.json'} must declare a non-empty tensor_contract.input_dtypes"
            )
        input_dtypes = tuple(str(dtype) for dtype in dtypes)
        for dtype in input_dtypes:
            if dtype not in PRECISION_NAME_BY_DTYPE:
                raise MusaContractError(
                    f"{root / 'task.json'} declares unsupported input dtype {dtype!r}; "
                    f"supported: {', '.join(sorted(PRECISION_NAME_BY_DTYPE))}"
                )
        dtype = input_dtypes[0]
        profiles = task_json.get("tolerance_profiles") or {}
        if not isinstance(profiles, dict) or not profiles:
            raise MusaContractError(f"{root / 'task.json'} must declare tolerance_profiles")
        profile_name = "default"
        for case in public_cases or []:
            declared = case.get("tolerance_profile") if isinstance(case, dict) else None
            if declared:
                profile_name = str(declared)
                break
        profile = profiles.get(profile_name)
        if not isinstance(profile, dict):
            raise MusaContractError(
                f"{root / 'task.json'} has no tolerance_profiles[{profile_name!r}]"
            )
        declared_tolerance = profile.get(dtype)
        if not isinstance(declared_tolerance, dict) or not declared_tolerance:
            raise MusaContractError(
                f"{root / 'task.json'} has no tolerance_profiles[{profile_name!r}][{dtype!r}]; "
                "the evaluator would have to invent a tolerance"
            )
        library_policy = task_json.get("library_policy") or {}
        kernel_scope = task_json.get("kernel_scope")
        frozen = (task_json.get("starter") or {}).get("frozen") or []
        expected_paths = tuple(
            dict.fromkeys(
                str(case.get("expected_path")).strip()
                for case in (public_cases or [])
                if isinstance(case, dict) and case.get("expected_path")
            )
        )
        return cls(
            tier=tier,
            input_dtypes=input_dtypes,
            dtype=dtype,
            tolerance_profile=profile_name,
            tolerance_profiles={
                str(name): {
                    str(case_dtype): {str(key): float(value) for key, value in values.items()}
                    for case_dtype, values in (entries or {}).items()
                }
                for name, entries in profiles.items()
            },
            library_policy=dict(library_policy),
            kernel_scope=dict(kernel_scope) if isinstance(kernel_scope, dict) else None,
            frozen_paths=tuple(str(path) for path in frozen),
            expected_paths=expected_paths,
        )

    @property
    def precision(self) -> str:
        """``fp16`` / ``bf16`` / ``fp32`` for the first declared input dtype."""
        return PRECISION_NAME_BY_DTYPE[self.dtype]

    def tolerance(self) -> dict[str, float]:
        return dict(self.tolerance_profiles[self.tolerance_profile][self.dtype])

    def allows_import(self, module_name: str) -> bool:
        return import_is_allowed(module_name, self.library_policy)


def import_is_allowed(module_name: str, library_policy: dict[str, Any] | None) -> bool:
    """Same verdict as the judge's ``check_library_whitelist`` for one import."""
    root = str(module_name).split(".")[0].lower()
    if root in LIBRARY_PLUMBING_ROOTS:
        return True
    policy = library_policy or {}
    allowed_roots = {
        normalize_library_name(name) for name in policy.get("allowed_libraries") or []
    }
    if root in allowed_roots:
        return True
    prefixes = [str(prefix).lower() for prefix in policy.get("allowed_symbol_prefixes") or []]
    return any(prefix in root for prefix in prefixes)


def filter_allowed_imports(source_code: str, library_policy: dict[str, Any] | None) -> str:
    """Drop imports the task's library policy rejects, keeping the allowed ones.

    A MUSA task package's ``problem.py`` imports whatever its reference and
    self-test need (``hashlib``, ``argparse``, ``importlib.util``).  Inheriting
    those into a B-tier scaffold puts a non-whitelisted import outside every
    editable anchor, so the judge's static audit rejects every candidate no
    matter what the model writes.
    """
    module = ast.parse(source_code)
    kept: list[str] = []
    for node in module.body:
        if isinstance(node, ast.Import):
            names = [
                alias
                for alias in node.names
                if import_is_allowed(alias.name, library_policy)
            ]
            if names:
                kept.append(ast.unparse(ast.Import(names=names)))
        elif isinstance(node, ast.ImportFrom):
            if node.module is not None and import_is_allowed(node.module, library_policy):
                kept.append(ast.unparse(node))
    return "\n".join(kept)
