"""Unit tests for the fail-closed KB-MUSA source inventory."""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.evaluation.kb_musa_source import (
    KbMusaSourceError,
    KbMusaSourceInventory,
    KbMusaSourceTask,
    load_kb_musa_source_inventory,
)

_REAL_KB_COMMIT = "1954875805b1e5c324848b82f1da9d37fe52b813"
_REAL_AUDIT_SHA256 = "6048031d9d2619fd9fa02de338f623f245b2fbd4361fec17e55303ce63ed135b"
_LEVEL_COUNTS = {1: 100, 2: 100, 3: 50}
_SUPPORTED = "supported"
_UNSUPPORTED = "unsupported"
_CLEAN_FALLBACK = "no_observed_cpu_fallback"
_CPU_FALLBACK = "cpu_work_observed"
_SYNTHETIC_UNSUPPORTED = {(3, 47), (3, 48), (3, 49), (3, 50)}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _problem_source(level: int, problem_id: int) -> str:
    return f'''"""Synthetic KernelBench problem L{level}/P{problem_id}."""

import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8, 8)

    def forward(self, x):
        return self.linear(x)


def get_inputs():
    return [torch.rand(4, 8)]


def get_init_inputs():
    return []
'''


def _tree_hashes(root: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or ".git" in path.parts:
            continue
        hashes[str(path.relative_to(root))] = _sha256_file(path)
    return hashes


def _build_fixture(kb_root: Path, audit_path: Path) -> str:
    tasks = []
    for level, count in _LEVEL_COUNTS.items():
        directory = kb_root / "KernelBench" / f"level{level}"
        directory.mkdir(parents=True)
        for problem_id in range(1, count + 1):
            relative = f"KernelBench/level{level}/{problem_id}_synthetic.py"
            source_path = kb_root / relative
            source_path.write_text(_problem_source(level, problem_id), encoding="utf-8")
            tasks.append(
                {
                    "level": level,
                    "path": relative,
                    "problem_id": problem_id,
                    "reference_status": "not_audited",
                    "source_sha256": _sha256_file(source_path),
                }
            )

    task_manifest = {
        "matching_reference_snapshot_commit": "0" * 40,
        "schema_version": 1,
        "scope": "synthetic unit-test inventory",
        "task_source_commit": "1" * 40,
        "tasks": tasks,
    }
    docs = kb_root / "docs"
    docs.mkdir()
    (docs / "task_manifest.json").write_text(
        json.dumps(task_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    results = []
    for task in tasks:
        key = (task["level"], task["problem_id"])
        supported = key not in _SYNTHETIC_UNSUPPORTED
        result = {
            "level": task["level"],
            "problem_id": task["problem_id"],
            "source_sha256": task["source_sha256"],
            "status": _SUPPORTED if supported else _UNSUPPORTED,
            "fallback_check": (
                {"status": _CLEAN_FALLBACK, "trials": []}
                if supported
                else {"log_warnings": []}
            ),
        }
        if not supported:
            result["failure_type"] = "unsupported_operator_or_dtype"
            result["failure_message"] = "synthetic unsupported result"
        results.append(result)

    audit = {
        "complete": True,
        "results": results,
        "schema_version": 1,
        "selected_tasks": [[level, problem_id] for level, problem_id in [
            (task["level"], task["problem_id"]) for task in tasks
        ]],
        "status_counts": {
            _SUPPORTED: len(tasks) - len(_SYNTHETIC_UNSUPPORTED),
            _UNSUPPORTED: len(_SYNTHETIC_UNSUPPORTED),
        },
    }
    audit_path.parent.mkdir(parents=True)
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    subprocess.run(["git", "init", "-q", str(kb_root)], check=True)
    subprocess.run(
        ["git", "-C", str(kb_root), "config", "user.email", "kb-musa-test@example.invalid"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(kb_root), "config", "user.name", "KB MUSA Test"],
        check=True,
    )
    subprocess.run(["git", "-C", str(kb_root), "add", "-A"], check=True)
    subprocess.run(
        ["git", "-C", str(kb_root), "commit", "-q", "-m", "synthetic KB-MUSA checkout"],
        check=True,
    )
    return subprocess.run(
        ["git", "-C", str(kb_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


class KbMusaSourceInventoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._fixture_root = tempfile.TemporaryDirectory(prefix="kb_musa_source_fixture_")
        cls.base = Path(cls._fixture_root.name)
        cls.base_kb = cls.base / "kb"
        cls.base_audit = cls.base / "audit" / "manifest.json"
        cls.commit = _build_fixture(cls.base_kb, cls.base_audit)
        cls.audit_sha256 = _sha256_file(cls.base_audit)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._fixture_root.cleanup()

    def _make_case(self) -> Path:
        case = Path(tempfile.mkdtemp(prefix="kb_musa_source_case_"))
        self.addCleanup(shutil.rmtree, case, ignore_errors=True)
        shutil.copytree(self.base, case, dirs_exist_ok=True)
        return case

    def _load(
        self,
        case: Path,
        *,
        commit: str | None = None,
        audit_sha256: str | None = None,
        kb_root: Path | None = None,
        audit_path: Path | None = None,
    ) -> KbMusaSourceInventory:
        audit = audit_path or (case / "audit" / "manifest.json")
        return load_kb_musa_source_inventory(
            kb_root or (case / "kb"),
            audit,
            expected_kb_commit=commit or self.commit,
            expected_audit_sha256=audit_sha256 or _sha256_file(audit),
        )

    @staticmethod
    def _read(path: Path) -> dict:
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _write(path: Path, document: dict) -> None:
        path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def _task_document(self, case: Path) -> dict:
        return self._read(case / "kb" / "docs" / "task_manifest.json")

    def _audit_document(self, case: Path) -> dict:
        return self._read(case / "audit" / "manifest.json")

    # ------------------------------------------------------------------
    # Positive inventory
    # ------------------------------------------------------------------
    def test_synthetic_inventory_positive(self) -> None:
        case = self._make_case()
        source_hashes_before = _tree_hashes(case / "kb")
        audit_hash_before = _sha256_file(case / "audit" / "manifest.json")

        inventory = self._load(case)

        self.assertEqual(inventory.kb_commit, self.commit)
        self.assertEqual(inventory.task_manifest_path, (case / "kb" / "docs" / "task_manifest.json").resolve())
        self.assertEqual(inventory.audit_manifest_path, (case / "audit" / "manifest.json").resolve())
        self.assertEqual(
            inventory.task_manifest_sha256,
            _sha256_file(case / "kb" / "docs" / "task_manifest.json"),
        )
        self.assertEqual(inventory.audit_manifest_sha256, self.audit_sha256)
        self.assertEqual(len(inventory.tasks), 250)
        self.assertEqual(
            {level: sum(1 for task in inventory.tasks if task.level == level) for level in _LEVEL_COUNTS},
            _LEVEL_COUNTS,
        )
        self.assertEqual(len(inventory.eligible_tasks), 246)
        self.assertEqual(len(inventory.excluded_tasks), 4)
        self.assertEqual(
            {(task.level, task.problem_id) for task in inventory.excluded_tasks},
            _SYNTHETIC_UNSUPPORTED,
        )
        self.assertEqual([(task.level, task.problem_id) for task in inventory.tasks],
                         sorted((task.level, task.problem_id) for task in inventory.tasks))

        for task in inventory.tasks:
            self.assertIsInstance(task, KbMusaSourceTask)
            self.assertTrue(task.source_path.is_absolute())
            self.assertTrue(task.source_path.is_file())
            self.assertTrue(task.source_path.is_relative_to((case / "kb").resolve()))
            self.assertEqual(task.source_sha256, _sha256_file(task.source_path))
            self.assertEqual(task.audit_status, self._expected_status(task))
            self.assertEqual(task.eligible, task.audit_status == _SUPPORTED)
            if task.eligible:
                self.assertIsNone(task.exclusion_reason)
            else:
                self.assertIsNotNone(task.exclusion_reason)
                self.assertIn(_UNSUPPORTED, task.exclusion_reason)

        self.assertEqual(_tree_hashes(case / "kb"), source_hashes_before)
        self.assertEqual(_sha256_file(case / "audit" / "manifest.json"), audit_hash_before)

        with self.assertRaises(dataclasses.FrozenInstanceError):
            inventory.tasks[0].level = 2  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            inventory.eligible_tasks = ()  # type: ignore[misc]

        self.assertFalse(hasattr(inventory.tasks[0], "source_code"))
        field_names = {field.name for field in dataclasses.fields(KbMusaSourceTask)}
        self.assertNotIn("source_code", field_names)
        self.assertIn("source_path", field_names)
        self.assertIn("audit_status", field_names)

    def _expected_status(self, task: KbMusaSourceTask) -> str:
        if (task.level, task.problem_id) in _SYNTHETIC_UNSUPPORTED:
            return _UNSUPPORTED
        return _SUPPORTED

    def test_reference_status_does_not_decide_eligibility(self) -> None:
        case = self._make_case()
        task_path = case / "kb" / "docs" / "task_manifest.json"
        document = self._read(task_path)
        by_key = {(entry["level"], entry["problem_id"]): entry for entry in document["tasks"]}
        by_key[(1, 1)]["reference_status"] = "unsupported"
        by_key[(3, 47)]["reference_status"] = "supported"
        self._write(task_path, document)

        inventory = self._load(case)

        eligible = {(task.level, task.problem_id) for task in inventory.eligible_tasks}
        excluded = {(task.level, task.problem_id) for task in inventory.excluded_tasks}
        self.assertIn((1, 1), eligible)
        self.assertIn((3, 47), excluded)

    # ------------------------------------------------------------------
    # Checkout, manifest and hash binding
    # ------------------------------------------------------------------
    def test_rejects_wrong_expected_kb_commit(self) -> None:
        case = self._make_case()
        with self.assertRaises(KbMusaSourceError):
            self._load(case, commit="0" * 40)

    def test_rejects_invalid_expected_sha256_formats(self) -> None:
        case = self._make_case()
        with self.assertRaises(KbMusaSourceError):
            self._load(case, commit="not-a-commit")
        with self.assertRaises(KbMusaSourceError):
            self._load(case, audit_sha256="not-a-sha256")

    def test_rejects_non_git_checkout_and_nested_root(self) -> None:
        no_git = Path(tempfile.mkdtemp(prefix="kb_musa_no_git_"))
        self.addCleanup(shutil.rmtree, no_git, ignore_errors=True)
        shutil.copytree(self.base / "kb", no_git / "kb", ignore=shutil.ignore_patterns(".git"))
        audit = no_git / "audit" / "manifest.json"
        audit.parent.mkdir(parents=True)
        shutil.copy2(self.base_audit, audit)
        with self.assertRaises(KbMusaSourceError):
            self._load(no_git, audit_sha256=self.audit_sha256)

        case = self._make_case()
        with self.assertRaises(KbMusaSourceError):
            self._load(case, kb_root=case / "kb" / "KernelBench")

    def test_rejects_missing_or_malformed_audit(self) -> None:
        case = self._make_case()
        with self.assertRaises(KbMusaSourceError):
            self._load(
                case,
                audit_path=case / "audit" / "missing.json",
                audit_sha256=self.audit_sha256,
            )

        malformed = case / "audit" / "malformed.json"
        malformed.write_text("{not valid json", encoding="utf-8")
        with self.assertRaises(KbMusaSourceError):
            self._load(case, audit_path=malformed, audit_sha256=self.audit_sha256)

    def test_rejects_incomplete_audit(self) -> None:
        case = self._make_case()
        audit_path = case / "audit" / "manifest.json"
        document = self._read(audit_path)
        document["complete"] = False
        self._write(audit_path, document)
        with self.assertRaises(KbMusaSourceError):
            self._load(case)

        case = self._make_case()
        audit_path = case / "audit" / "manifest.json"
        document = self._read(audit_path)
        del document["results"]
        self._write(audit_path, document)
        with self.assertRaises(KbMusaSourceError):
            self._load(case)

    def test_rejects_audit_sha256_mismatch(self) -> None:
        case = self._make_case()
        with self.assertRaises(KbMusaSourceError):
            self._load(case, audit_sha256="0" * 64)

    def test_rejects_task_source_sha256_mismatch(self) -> None:
        case = self._make_case()
        source = case / "kb" / "KernelBench" / "level1" / "1_synthetic.py"
        source.write_text(source.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")
        with self.assertRaises(KbMusaSourceError):
            self._load(case)

    def test_rejects_audit_source_sha256_mismatch(self) -> None:
        case = self._make_case()
        audit_path = case / "audit" / "manifest.json"
        document = self._read(audit_path)
        document["results"][0]["source_sha256"] = "0" * 64
        self._write(audit_path, document)
        with self.assertRaises(KbMusaSourceError):
            self._load(case)

    def test_rejects_audit_result_missing_field(self) -> None:
        case = self._make_case()
        audit_path = case / "audit" / "manifest.json"
        document = self._read(audit_path)
        del document["results"][0]["fallback_check"]
        self._write(audit_path, document)
        with self.assertRaises(KbMusaSourceError):
            self._load(case)

    # ------------------------------------------------------------------
    # Path and record integrity
    # ------------------------------------------------------------------
    def test_rejects_path_escape_and_mismatched_level_or_id(self) -> None:
        mutations = [
            ("escape", "../outside.py"),
            ("absolute", "/tmp/outside.py"),
            ("wrong-level", "KernelBench/level2/1_synthetic.py"),
            ("wrong-id", "KernelBench/level1/2_synthetic.py"),
        ]
        for label, bad_path in mutations:
            with self.subTest(label=label):
                case = self._make_case()
                task_path = case / "kb" / "docs" / "task_manifest.json"
                document = self._read(task_path)
                document["tasks"][0]["path"] = bad_path
                self._write(task_path, document)
                with self.assertRaises(KbMusaSourceError):
                    self._load(case)

    def test_rejects_symlink_path_escape(self) -> None:
        case = self._make_case()
        outside = case / "outside.py"
        outside.write_text(_problem_source(1, 1), encoding="utf-8")
        link = case / "kb" / "KernelBench" / "level1" / "1_link.py"
        link.symlink_to(outside)
        task_path = case / "kb" / "docs" / "task_manifest.json"
        document = self._read(task_path)
        document["tasks"][0]["path"] = "KernelBench/level1/1_link.py"
        document["tasks"][0]["source_sha256"] = _sha256_file(link)
        self._write(task_path, document)
        with self.assertRaises(KbMusaSourceError):
            self._load(case)

    def test_rejects_duplicate_extra_or_missing_task_records(self) -> None:
        case = self._make_case()
        task_path = case / "kb" / "docs" / "task_manifest.json"
        document = self._read(task_path)
        document["tasks"][1] = dict(document["tasks"][0])
        self._write(task_path, document)
        with self.assertRaises(KbMusaSourceError):
            self._load(case)

        case = self._make_case()
        task_path = case / "kb" / "docs" / "task_manifest.json"
        document = self._read(task_path)
        document["tasks"].append(dict(document["tasks"][0]))
        self._write(task_path, document)
        with self.assertRaises(KbMusaSourceError):
            self._load(case)

        case = self._make_case()
        task_path = case / "kb" / "docs" / "task_manifest.json"
        document = self._read(task_path)
        del document["tasks"][-1]
        self._write(task_path, document)
        with self.assertRaises(KbMusaSourceError):
            self._load(case)

    def test_rejects_missing_or_extra_audit_results(self) -> None:
        case = self._make_case()
        audit_path = case / "audit" / "manifest.json"
        document = self._read(audit_path)
        del document["results"][-1]
        self._write(audit_path, document)
        with self.assertRaises(KbMusaSourceError):
            self._load(case)

        case = self._make_case()
        audit_path = case / "audit" / "manifest.json"
        document = self._read(audit_path)
        document["results"][-1]["level"] = 1
        document["results"][-1]["problem_id"] = 999
        self._write(audit_path, document)
        with self.assertRaises(KbMusaSourceError):
            self._load(case)

    def test_rejects_duplicate_audit_result(self) -> None:
        case = self._make_case()
        audit_path = case / "audit" / "manifest.json"
        document = self._read(audit_path)
        document["results"][1] = dict(document["results"][0])
        self._write(audit_path, document)
        with self.assertRaises(KbMusaSourceError):
            self._load(case)

    # ------------------------------------------------------------------
    # Audit statuses and fallbacks
    # ------------------------------------------------------------------
    def test_rejects_unknown_audit_status(self) -> None:
        case = self._make_case()
        audit_path = case / "audit" / "manifest.json"
        document = self._read(audit_path)
        document["results"][0]["status"] = "maybe_supported"
        self._write(audit_path, document)
        with self.assertRaises(KbMusaSourceError):
            self._load(case)

    def test_rejects_supported_with_cpu_fallback(self) -> None:
        case = self._make_case()
        audit_path = case / "audit" / "manifest.json"
        document = self._read(audit_path)
        document["results"][0]["fallback_check"]["status"] = _CPU_FALLBACK
        self._write(audit_path, document)
        with self.assertRaises(KbMusaSourceError):
            self._load(case)

    def test_rejects_unknown_or_missing_fallback_status(self) -> None:
        case = self._make_case()
        audit_path = case / "audit" / "manifest.json"
        document = self._read(audit_path)
        document["results"][0]["fallback_check"]["status"] = "not_checked"
        self._write(audit_path, document)
        with self.assertRaises(KbMusaSourceError):
            self._load(case)

        case = self._make_case()
        audit_path = case / "audit" / "manifest.json"
        document = self._read(audit_path)
        document["results"][0]["fallback_check"] = {"log_warnings": []}
        self._write(audit_path, document)
        with self.assertRaises(KbMusaSourceError):
            self._load(case)

    def test_rejects_contradictory_audit_summaries(self) -> None:
        case = self._make_case()
        audit_path = case / "audit" / "manifest.json"
        document = self._read(audit_path)
        document["status_counts"][_SUPPORTED] -= 1
        self._write(audit_path, document)
        with self.assertRaises(KbMusaSourceError):
            self._load(case)

        case = self._make_case()
        audit_path = case / "audit" / "manifest.json"
        document = self._read(audit_path)
        document["selected_tasks"][0] = [1, 999]
        self._write(audit_path, document)
        with self.assertRaises(KbMusaSourceError):
            self._load(case)

    # ------------------------------------------------------------------
    # KernelWeaver static parse
    # ------------------------------------------------------------------
    def test_rejects_kw_loader_selecting_a_different_file(self) -> None:
        case = self._make_case()
        extra = case / "kb" / "KernelBench" / "level1" / "1_aaa.py"
        extra.write_text(_problem_source(1, 1), encoding="utf-8")
        with self.assertRaises(KbMusaSourceError):
            self._load(case)

    def test_module_source_has_no_forbidden_imports_or_discovery(self) -> None:
        module_path = Path(__file__).resolve().parents[1] / "src" / "evaluation" / "kb_musa_source.py"
        source = module_path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported_roots: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_roots.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported_roots.add(node.module.split(".")[0])
        self.assertFalse(imported_roots & {"torch", "torch_musa", "kernelbench"})
        self.assertNotIn("os.environ", source)
        self.assertNotIn("getenv", source)
        self.assertNotIn("getcwd", source)
        self.assertNotIn("exec(", source)

    # ------------------------------------------------------------------
    # Real checkout (CHECKS provides the two environment roots)
    # ------------------------------------------------------------------
    def test_real_checkout_when_environment_is_set(self) -> None:
        kb_root = os.environ.get("KB_MUSA_ROOT")
        audit_manifest = os.environ.get("KB_MUSA_AUDIT_MANIFEST")
        if not kb_root or not audit_manifest:
            self.skipTest("KB_MUSA_ROOT and KB_MUSA_AUDIT_MANIFEST are not set")

        imported_before = set(sys.modules)

        inventory = load_kb_musa_source_inventory(
            Path(kb_root),
            Path(audit_manifest),
            expected_kb_commit=_REAL_KB_COMMIT,
            expected_audit_sha256=_REAL_AUDIT_SHA256,
        )

        self.assertEqual(inventory.kb_commit, _REAL_KB_COMMIT)
        self.assertEqual(inventory.audit_manifest_sha256, _REAL_AUDIT_SHA256)
        self.assertEqual(len(inventory.tasks), 250)
        self.assertEqual(
            {level: sum(1 for task in inventory.tasks if task.level == level) for level in _LEVEL_COUNTS},
            _LEVEL_COUNTS,
        )
        self.assertEqual(len(inventory.eligible_tasks), 241)
        self.assertEqual(len(inventory.excluded_tasks), 9)
        self.assertEqual(
            sum(1 for task in inventory.tasks if task.audit_status == _SUPPORTED), 241
        )
        self.assertEqual(
            sum(1 for task in inventory.tasks if task.audit_status == _UNSUPPORTED), 9
        )
        for task in inventory.eligible_tasks:
            self.assertEqual(task.audit_status, _SUPPORTED)
            self.assertTrue(task.eligible)
        for task in inventory.excluded_tasks:
            self.assertEqual(task.audit_status, _UNSUPPORTED)
            self.assertFalse(task.eligible)
        for task in inventory.tasks:
            self.assertTrue(task.source_path.is_file())
            self.assertTrue(task.source_path.is_relative_to(Path(kb_root).resolve()))
            self.assertEqual(task.source_sha256, _sha256_file(task.source_path))

        imported_during_lookup = set(sys.modules) - imported_before
        self.assertNotIn("torch", imported_during_lookup)
        self.assertNotIn("torch_musa", imported_during_lookup)
        self.assertFalse(any(name == "kernelbench" or name.startswith("kernelbench.")
                             for name in imported_during_lookup))


if __name__ == "__main__":
    unittest.main()
