"""Static/cpu tests for the KW-KBM-02 KB-MUSA candidate scaffold builder.

The real L1/P19, L2/P12 and L3/P1 cases use the two roots supplied by the task
CHECKS environment.  They fail (never skip) when those roots are missing.
Every parser acceptance below is a static contract result only: no MUSA
compile, runtime call, correctness or hardware claim is made.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import io
import os
import sys
import tempfile
import textwrap
import tokenize
import types
import unittest
from pathlib import Path
from unittest import mock

from src.evaluation.kb_musa_candidate import (
    KbMusaCandidateError,
    build_kb_musa_candidate_task,
)
from src.evaluation.kb_musa_source import (
    KbMusaSourceInventory,
    KbMusaSourceTask,
    load_kb_musa_source_inventory,
)
from src.models import AgentContext, NodeSnapshot, SearchNode, TaskSpec
from src.providers.openai_provider import (
    OpenAICompatibleConfig,
    OpenAICompatibleProvider,
    _task_prompt_suffix,
)
from src.providers.prompt_guidance import clear_prompt_guidance, set_prompt_guidance
from src.utils import scan_anchor_regions

_REAL_KB_COMMIT = "1954875805b1e5c324848b82f1da9d37fe52b813"
_REAL_AUDIT_SHA256 = "6048031d9d2619fd9fa02de338f623f245b2fbd4361fec17e55303ce63ed135b"
_REAL_TASKS = ((1, 19), (2, 12), (3, 1))
_OFFICIAL_PARSER_NAME = "kw_kbm02_official_candidate"
_DECLARATIONS = ("MUSA_CPP_SRC", "MUSA_DEVICE_SRC", "MUSA_FUNCTIONS")
_EXPECTED_ANCHORS = (
    "imports",
    "musa_cpp",
    "musa_device",
    "musa_functions",
    "init_body",
    "forward_body",
)
_OLD_PLATFORM_TOKENS = (
    "CUDA",
    "cuda",
    "load_inline",
    "cpp_extension",
    "MUSA_CU_SRC",
    "musa_cu",
    "_stark",
    "B_library",
    "B-tier",
    "dispatch",
)

_SYNTHETIC_REFERENCE = '''"""Synthetic reference used only for fail-closed builder tests."""

import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, width):
        super(Model, self).__init__()
        self.linear = nn.Linear(width, width)

    def forward(self, x):
        return self.linear(x)


def get_inputs():
    return [torch.rand(4, 8)]


def get_init_inputs():
    return [8]
'''


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_official_parser(kb_root: Path):
    path = (Path(kb_root) / "src" / "kernelbench" / "candidate.py").resolve()
    if not path.is_file():
        raise AssertionError(f"official parser file is missing: {path}")
    module = types.ModuleType(_OFFICIAL_PARSER_NAME)
    module.__file__ = str(path)
    module.__package__ = ""
    # dataclasses resolves cls.__module__ through sys.modules during class creation.
    sys.modules[_OFFICIAL_PARSER_NAME] = module
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), module.__dict__)
    if Path(module.__file__).resolve() != path:
        raise AssertionError(f"official parser was not loaded from the pinned path: {module.__file__}")
    if module.parse_candidate_source.__code__.co_filename != str(path):
        raise AssertionError("official parser code object does not come from the pinned file")
    return module


def _assigned_name(node: ast.stmt) -> str | None:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        return node.targets[0].id
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return node.target.id
    return None


def _model_class(tree: ast.Module, name: str) -> ast.ClassDef:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"class {name} not found")


def _method(model: ast.ClassDef, name: str) -> ast.FunctionDef:
    for node in model.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"method {name} not found")


def _is_super_init(statement: ast.stmt) -> bool:
    if not isinstance(statement, ast.Expr):
        return False
    call = statement.value
    if not isinstance(call, ast.Call):
        return False
    func = call.func
    return (
        isinstance(func, ast.Attribute)
        and func.attr == "__init__"
        and isinstance(func.value, ast.Call)
        and isinstance(func.value.func, ast.Name)
        and func.value.func.id == "super"
    )


def _declaration_values(source: str) -> dict[str, object]:
    values: dict[str, object] = {}
    for statement in ast.parse(source).body:
        name = _assigned_name(statement)
        if name in _DECLARATIONS:
            values[name] = ast.literal_eval(statement.value)
    return values


def _anchor_comment_lines(source: str) -> set[int]:
    lines: set[int] = set()
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT and (
            "<<<IMPROVE:" in token.string or "<<<END_IMPROVE>>>" in token.string
        ):
            lines.add(token.start[0])
    return lines


def _absolute_span(source: str, node: ast.AST) -> tuple[int, int]:
    lines = source.splitlines(keepends=True)
    start = sum(len(line) for line in lines[: node.lineno - 1]) + node.col_offset
    end = sum(len(line) for line in lines[: node.end_lineno - 1]) + node.end_col_offset
    return start, end


class _OfficialCheckoutCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        kb_root = os.environ.get("KB_MUSA_ROOT")
        audit_manifest = os.environ.get("KB_MUSA_AUDIT_MANIFEST")
        if not kb_root or not audit_manifest:
            raise RuntimeError(
                "KB_MUSA_ROOT and KB_MUSA_AUDIT_MANIFEST must be set: the real L1/P19, "
                "L2/P12 and L3/P1 tasks must be exercised, skipping is not allowed."
            )
        cls.kb_root = Path(kb_root).resolve()
        cls.audit_manifest = Path(audit_manifest).resolve()
        cls.inventory = load_kb_musa_source_inventory(
            cls.kb_root,
            cls.audit_manifest,
            expected_kb_commit=_REAL_KB_COMMIT,
            expected_audit_sha256=_REAL_AUDIT_SHA256,
        )
        cls.official = _load_official_parser(cls.kb_root)
        cls.candidates = {
            key: build_kb_musa_candidate_task(cls.inventory, *key) for key in _REAL_TASKS
        }


class RealKbMusaCandidateTests(_OfficialCheckoutCase):
    def test_official_parser_is_loaded_from_the_pinned_checkout(self) -> None:
        path = Path(self.official.__file__).resolve()
        self.assertEqual(path, self.kb_root / "src" / "kernelbench" / "candidate.py")
        self.assertEqual(self.official.parse_candidate_source.__code__.co_filename, str(path))
        self.assertEqual(self.official.__name__, _OFFICIAL_PARSER_NAME)
        self.assertNotIn("kernelbench", sys.modules)
        with self.assertRaises(self.official.CandidateValidationError):
            self.official.parse_candidate_source("")

    def test_real_tasks_build_accepted_static_candidates(self) -> None:
        for level, problem_id in _REAL_TASKS:
            with self.subTest(level=level, problem_id=problem_id):
                task = self.candidates[(level, problem_id)]
                eligible = [
                    item
                    for item in self.inventory.eligible_tasks
                    if item.level == level and item.problem_id == problem_id
                ]
                self.assertEqual(len(eligible), 1)
                self.assertTrue(eligible[0].eligible)
                self.assertEqual(eligible[0].audit_status, "supported")

                self.assertEqual(task.benchmark_family, "kb_musa")
                self.assertEqual(task.backend, "musa")
                self.assertEqual(task.level, level)
                self.assertEqual(task.problem_id, problem_id)
                self.assertEqual(Path(task.source_origin).resolve(), eligible[0].source_path.resolve())
                self.assertEqual(task.source_root, str(self.kb_root))
                self.assertIsNone(task.musa_contract)
                self.assertIn("kb_musa", task.tags)
                self.assertNotIn("musa_eval", task.tags)
                self.assertNotIn("b_library", task.tags)
                self.assertEqual(
                    task.reference_code,
                    Path(task.source_origin).read_text(encoding="utf-8"),
                )

                ast.parse(task.source_code)
                submission = self.official.parse_candidate_source(task.source_code)
                function = f"kb_musa_l{level}_p{problem_id}_forward"
                self.assertEqual(submission.functions, (function,))
                self.assertRegex(submission.source_sha256, r"^[0-9a-f]{64}$")
                self.assertTrue(submission.cpp_source.strip())
                self.assertTrue(submission.device_source.strip())
                for token in ("CUDA", "cuda", "load_inline", "cpp_extension", "MUSA_CU_SRC", "musa_cu", "_stark"):
                    self.assertNotIn(token, task.source_code)

    def test_real_candidates_preserve_the_official_model_contract(self) -> None:
        for level, problem_id in _REAL_TASKS:
            with self.subTest(level=level, problem_id=problem_id):
                task = self.candidates[(level, problem_id)]
                reference_tree = ast.parse(task.reference_code)
                reference_model = _model_class(reference_tree, "Model")
                reference_init = _method(reference_model, "__init__")
                reference_forward = _method(reference_model, "forward")

                candidate_tree = ast.parse(task.source_code)
                candidate_model = _model_class(candidate_tree, "ModelNew")
                candidate_init = _method(candidate_model, "__init__")
                candidate_forward = _method(candidate_model, "forward")
                function = f"kb_musa_l{level}_p{problem_id}_forward"

                self.assertEqual(ast.unparse(candidate_init.args), ast.unparse(reference_init.args))
                self.assertEqual(ast.unparse(candidate_forward.args), ast.unparse(reference_forward.args))
                self.assertEqual(
                    ast.unparse(candidate_forward.returns) if candidate_forward.returns else None,
                    ast.unparse(reference_forward.returns) if reference_forward.returns else None,
                )
                reference_statements = [
                    statement for statement in reference_init.body if not _is_super_init(statement)
                ]
                candidate_statements = [
                    statement for statement in candidate_init.body if not _is_super_init(statement)
                ]
                self.assertEqual(
                    [ast.unparse(statement) for statement in candidate_statements],
                    [ast.unparse(statement) for statement in reference_statements],
                )
                self.assertEqual(len(candidate_forward.body), 1)
                returned = candidate_forward.body[0]
                self.assertIsInstance(returned, ast.Return)
                call = returned.value
                self.assertIsInstance(call, ast.Call)
                self.assertIsInstance(call.func, ast.Attribute)
                self.assertIsInstance(call.func.value, ast.Name)
                self.assertEqual(call.func.value.id, "MUSA_EXTENSION")
                self.assertEqual(call.func.attr, function)
                forward_body_text = "\n".join(
                    ast.unparse(statement) for statement in candidate_forward.body
                )
                self.assertNotIn("torch.", forward_body_text)
                self.assertNotIn("Model.forward", forward_body_text)

    def test_real_grounded_regions_match_the_new_scaffold(self) -> None:
        for level, problem_id in _REAL_TASKS:
            with self.subTest(level=level, problem_id=problem_id):
                task = self.candidates[(level, problem_id)]
                scan = scan_anchor_regions(task.source_code)
                self.assertEqual(scan.errors, [])
                self.assertEqual([region.name for region in scan.regions], list(_EXPECTED_ANCHORS))
                self.assertEqual(
                    [region.anchor_name for region in task.grounded_regions],
                    list(_EXPECTED_ANCHORS),
                )
                self.assertEqual(len(task.grounded_regions), len(scan.regions))
                for grounded, scanned in zip(task.grounded_regions, scan.regions):
                    self.assertEqual(
                        grounded.start_line,
                        task.source_code.count("\n", 0, scanned.begin_start) + 1,
                    )
                    self.assertEqual(
                        grounded.end_line,
                        task.source_code.count("\n", 0, scanned.end) + 1,
                    )
                    excerpt = textwrap.dedent(
                        task.source_code[scanned.body_start : scanned.body_end]
                    ).strip("\n")
                    self.assertEqual(grounded.source_excerpt, excerpt)
                    self.assertEqual(
                        grounded.source_hash,
                        hashlib.sha1(excerpt.encode("utf-8")).hexdigest()[:12],
                    )
                    self.assertIn(grounded.region_role, {"helper", "init", "forward"})

    def test_real_anchor_markers_are_comments_outside_extension_literals(self) -> None:
        for level, problem_id in _REAL_TASKS:
            with self.subTest(level=level, problem_id=problem_id):
                task = self.candidates[(level, problem_id)]
                values = _declaration_values(task.source_code)
                self.assertEqual(tuple(values), _DECLARATIONS)
                for value in values.values():
                    self.assertNotIn("IMPROVE", str(value))
                self.assertEqual(task.source_code.count("# <<<IMPROVE:"), len(_EXPECTED_ANCHORS))
                self.assertEqual(task.source_code.count("# <<<END_IMPROVE>>>"), len(_EXPECTED_ANCHORS))
                comment_lines = _anchor_comment_lines(task.source_code)
                self.assertEqual(len(comment_lines), 2 * len(_EXPECTED_ANCHORS))
                lines = task.source_code.splitlines()
                for line_number in comment_lines:
                    self.assertRegex(lines[line_number - 1], r"^\s*#\s*<<<")

    def test_real_candidate_builds_do_not_mutate_the_kb_checkout(self) -> None:
        before = {
            key: _sha256_file(Path(self.candidates[key].source_origin)) for key in _REAL_TASKS
        }
        for key in _REAL_TASKS:
            rebuilt = build_kb_musa_candidate_task(self.inventory, *key)
            self.assertEqual(rebuilt.source_code, self.candidates[key].source_code)
        after = {
            key: _sha256_file(Path(self.candidates[key].source_origin)) for key in _REAL_TASKS
        }
        self.assertEqual(before, after)
        for item in self.inventory.eligible_tasks:
            if (item.level, item.problem_id) in _REAL_TASKS:
                self.assertEqual(_sha256_file(item.source_path), item.source_sha256)


class OfficialParserNegativeTests(_OfficialCheckoutCase):
    def setUp(self) -> None:
        self.base_source = self.candidates[(1, 19)].source_code
        submission = self.official.parse_candidate_source(self.base_source)
        self.function = submission.functions[0]

    def assert_rejected(self, source: str, pattern: str) -> None:
        with self.assertRaisesRegex(self.official.CandidateValidationError, pattern):
            self.official.parse_candidate_source(source)

    def _drop_declaration(self, name: str) -> str:
        tree = ast.parse(self.base_source)
        for statement in tree.body:
            if _assigned_name(statement) == name and isinstance(statement, (ast.Assign, ast.AnnAssign)):
                start, end = _absolute_span(self.base_source, statement)
                return self.base_source[:start] + self.base_source[end:]
        raise AssertionError(f"declaration {name} not found")

    def _replace_declaration_value(self, name: str, expression: str) -> str:
        tree = ast.parse(self.base_source)
        for statement in tree.body:
            if _assigned_name(statement) == name and isinstance(statement, (ast.Assign, ast.AnnAssign)):
                start, end = _absolute_span(self.base_source, statement.value)
                return self.base_source[:start] + expression + self.base_source[end:]
        raise AssertionError(f"declaration {name} not found")

    def _replace_forward_return(self, expression: str) -> str:
        tree = ast.parse(self.base_source)
        forward = _method(_model_class(tree, "ModelNew"), "forward")
        returned = next(statement for statement in forward.body if isinstance(statement, ast.Return))
        start, end = _absolute_span(self.base_source, returned)
        return self.base_source[:start] + expression + self.base_source[end:]

    def test_missing_declarations_are_rejected(self) -> None:
        for name in _DECLARATIONS:
            with self.subTest(declaration=name):
                self.assert_rejected(self._drop_declaration(name), "Missing candidate declarations")

    def test_non_literal_declarations_are_rejected(self) -> None:
        self.assert_rejected(
            self._replace_declaration_value("MUSA_CPP_SRC", "_build_cpp()"),
            "must be a literal",
        )
        self.assert_rejected(
            self._replace_declaration_value("MUSA_FUNCTIONS", "function_names"),
            "must be a literal",
        )

    def test_empty_or_duplicate_declarations_are_rejected(self) -> None:
        self.assert_rejected(
            self._replace_declaration_value("MUSA_DEVICE_SRC", '""'),
            "must not be empty",
        )
        self.assert_rejected(
            self.base_source + '\nMUSA_DEVICE_SRC = "duplicate"\n',
            "Duplicate candidate declaration",
        )
        self.assert_rejected(
            self.base_source.replace(
                f'MUSA_FUNCTIONS = ["{self.function}"]', "MUSA_FUNCTIONS = []"
            ),
            "non-empty list of names",
        )

    def test_forbidden_imports_are_rejected(self) -> None:
        for module in ("os", "sys", "pathlib", "subprocess"):
            with self.subTest(module=module):
                self.assert_rejected(
                    f"import {module}\n" + self.base_source,
                    "import is not allowed",
                )

    def test_forbidden_calls_are_rejected(self) -> None:
        for call in ("open('/tmp/kw_kbm02_probe', 'w')", "exec('pass')", "eval('1')"):
            with self.subTest(call=call):
                self.assert_rejected(
                    self.base_source.replace(
                        "        return MUSA_EXTENSION.",
                        f"        {call}\n        return MUSA_EXTENSION.",
                        1,
                    ),
                    "call is not allowed",
                )

    def test_missing_extension_call_and_pytorch_fallback_are_rejected(self) -> None:
        self.assert_rejected(
            self._replace_forward_return("return torch.relu(x)"),
            "must call an exported function on MUSA_EXTENSION",
        )
        self.assert_rejected(
            self._replace_forward_return("return x"),
            "must call an exported function on MUSA_EXTENSION",
        )

    def test_pybind_export_mismatch_is_rejected(self) -> None:
        mutated = self.base_source.replace(
            f'module.def("{self.function}"', 'module.def("wrong_name"', 1
        )
        self.assert_rejected(mutated, "does not export function")

    def test_function_list_mismatch_is_rejected(self) -> None:
        self.assert_rejected(
            self.base_source.replace(
                f'MUSA_FUNCTIONS = ["{self.function}"]',
                f'MUSA_FUNCTIONS = ["{self.function}", "extra_name"]',
                1,
            ),
            "does not export function 'extra_name'",
        )
        exported = self.base_source.replace(
            f'MUSA_FUNCTIONS = ["{self.function}"]',
            f'MUSA_FUNCTIONS = ["{self.function}", "extra_name"]',
            1,
        ).replace(
            f'    module.def("{self.function}", &{self.function},\n',
            f'    module.def("{self.function}", &{self.function},\n'
            f'               "x");\n'
            f'    module.def("extra_name", &{self.function},\n',
            1,
        )
        self.assert_rejected(exported, "unused by forward")
        self.assert_rejected(
            self.base_source.replace(
                f"MUSA_EXTENSION.{self.function}(", "MUSA_EXTENSION.undeclared_name(", 1
            ),
            "calls undeclared functions",
        )

    def test_module_level_expression_is_rejected(self) -> None:
        self.assert_rejected('print("module-level")\n' + self.base_source, "Module-level expressions are not allowed")


class BuilderFailClosedTests(unittest.TestCase):
    def _make_fixture(self, source: str = _SYNTHETIC_REFERENCE) -> tuple[Path, Path]:
        directory = tempfile.TemporaryDirectory(prefix="kw_kbm02_synthetic_")
        self.addCleanup(directory.cleanup)
        root = Path(directory.name) / "kb"
        path = root / "KernelBench" / "level1" / "19_Synthetic.py"
        path.parent.mkdir(parents=True)
        path.write_text(source, encoding="utf-8")
        return root, path

    def _inventory(
        self,
        root: Path,
        path: Path,
        *,
        eligible: bool = True,
        audit_status: str = "supported",
        sha256: str | None = None,
        duplicate: bool = False,
    ) -> KbMusaSourceInventory:
        task = KbMusaSourceTask(
            level=1,
            problem_id=19,
            source_path=path.resolve(),
            source_sha256=sha256 or _sha256_file(path),
            audit_status=audit_status,
            eligible=eligible,
            exclusion_reason=None if eligible else f"audit status is {audit_status}",
        )
        tasks = (task, task) if duplicate else (task,)
        return KbMusaSourceInventory(
            kb_root=root.resolve(),
            kb_commit="0" * 40,
            task_manifest_path=root / "docs" / "task_manifest.json",
            task_manifest_sha256="0" * 64,
            audit_manifest_path=root / "audit" / "manifest.json",
            audit_manifest_sha256="0" * 64,
            tasks=tasks,
            eligible_tasks=tasks if eligible else (),
            excluded_tasks=() if eligible else (task,),
        )

    def test_synthetic_eligible_task_builds_static_candidate(self) -> None:
        root, path = self._make_fixture()
        inventory = self._inventory(root, path)
        with mock.patch.dict(
            os.environ,
            {"KB_MUSA_ROOT": "/nonexistent", "KB_MUSA_AUDIT_MANIFEST": "/nonexistent"},
        ):
            task = build_kb_musa_candidate_task(inventory, 1, 19)
        self.assertEqual(task.benchmark_family, "kb_musa")
        self.assertEqual(task.backend, "musa")
        self.assertEqual(task.level, 1)
        self.assertEqual(task.problem_id, 19)
        self.assertEqual(Path(task.source_origin).resolve(), path.resolve())
        self.assertEqual(task.source_root, str(root.resolve()))
        self.assertIsNone(task.musa_contract)
        self.assertIn("kb_musa", task.tags)
        self.assertNotIn("b_library", task.tags)
        ast.parse(task.source_code)
        values = _declaration_values(task.source_code)
        self.assertEqual(tuple(values), _DECLARATIONS)
        self.assertEqual(values["MUSA_FUNCTIONS"], ["kb_musa_l1_p19_forward"])
        self.assertIn("self.linear = nn.Linear(width, width)", task.source_code)
        self.assertIn("return MUSA_EXTENSION.kb_musa_l1_p19_forward(x)", task.source_code)
        self.assertNotIn("super(Model, self)", task.source_code)

    def test_excluded_or_unknown_tasks_are_rejected(self) -> None:
        root, path = self._make_fixture()
        excluded = self._inventory(root, path, eligible=False, audit_status="unsupported")
        with self.assertRaisesRegex(KbMusaCandidateError, "not eligible"):
            build_kb_musa_candidate_task(excluded, 1, 19)
        eligible = self._inventory(root, path)
        with self.assertRaisesRegex(KbMusaCandidateError, "not present"):
            build_kb_musa_candidate_task(eligible, 2, 12)

    def test_unsupported_status_is_rejected_even_if_flagged_eligible(self) -> None:
        root, path = self._make_fixture()
        inventory = self._inventory(root, path, audit_status="unsupported")
        with self.assertRaisesRegex(KbMusaCandidateError, "audit status is 'unsupported'"):
            build_kb_musa_candidate_task(inventory, 1, 19)

    def test_ambiguous_duplicate_entries_are_rejected(self) -> None:
        root, path = self._make_fixture()
        inventory = self._inventory(root, path, duplicate=True)
        with self.assertRaisesRegex(KbMusaCandidateError, "ambiguous"):
            build_kb_musa_candidate_task(inventory, 1, 19)

    def test_invalid_query_identity_is_rejected(self) -> None:
        root, path = self._make_fixture()
        inventory = self._inventory(root, path)
        for level in ("1", 4, 0, True, None):
            with self.subTest(level=level):
                with self.assertRaisesRegex(KbMusaCandidateError, "level must be"):
                    build_kb_musa_candidate_task(inventory, level, 19)
        for problem_id in (0, -1, "19", True, None):
            with self.subTest(problem_id=problem_id):
                with self.assertRaisesRegex(KbMusaCandidateError, "problem_id must be"):
                    build_kb_musa_candidate_task(inventory, 1, problem_id)

    def test_stale_source_hash_is_rejected(self) -> None:
        root, path = self._make_fixture()
        inventory = self._inventory(root, path)
        path.write_text(path.read_text(encoding="utf-8") + "\nEXTRA_CONSTANT = 1\n", encoding="utf-8")
        with self.assertRaisesRegex(KbMusaCandidateError, "SHA-256 mismatch"):
            build_kb_musa_candidate_task(inventory, 1, 19)

    def test_source_outside_bound_root_is_rejected(self) -> None:
        root, _ = self._make_fixture()
        outside_directory = tempfile.TemporaryDirectory(prefix="kw_kbm02_outside_")
        self.addCleanup(outside_directory.cleanup)
        outside = Path(outside_directory.name) / "19_Outside.py"
        outside.write_text(_SYNTHETIC_REFERENCE, encoding="utf-8")
        task = KbMusaSourceTask(
            level=1,
            problem_id=19,
            source_path=outside.resolve(),
            source_sha256=_sha256_file(outside),
            audit_status="supported",
            eligible=True,
        )
        inventory = KbMusaSourceInventory(
            kb_root=root.resolve(),
            kb_commit="0" * 40,
            task_manifest_path=root / "docs" / "task_manifest.json",
            task_manifest_sha256="0" * 64,
            audit_manifest_path=root / "audit" / "manifest.json",
            audit_manifest_sha256="0" * 64,
            tasks=(task,),
            eligible_tasks=(task,),
            excluded_tasks=(),
        )
        with self.assertRaisesRegex(KbMusaCandidateError, "outside the bound KB-MUSA root"):
            build_kb_musa_candidate_task(inventory, 1, 19)

    def test_builder_does_not_consult_environment_or_other_checkouts(self) -> None:
        module_path = Path(inspect.getfile(build_kb_musa_candidate_task)).resolve()
        text = module_path.read_text(encoding="utf-8")
        for token in (
            "os.environ",
            "getenv",
            "getcwd",
            "expanduser",
            "Path.home",
            "chdir",
            "import os",
            "import kernelbench",
            "from kernelbench",
            "MusaTaskLoader",
            "load_task_package",
            "musa_eval",
        ):
            self.assertNotIn(token, text)


class PromptRoutingTests(unittest.TestCase):
    _ANCHOR_SOURCE = "\n".join(
        [
            "# <<<IMPROVE:imports>>>",
            "import torch",
            "# <<<END_IMPROVE>>>",
            "# <<<IMPROVE:musa_cpp>>>",
            "MUSA_CPP_SRC = 'placeholder'",
            "# <<<END_IMPROVE>>>",
            "# <<<IMPROVE:musa_device>>>",
            "MUSA_DEVICE_SRC = 'placeholder'",
            "# <<<END_IMPROVE>>>",
            "# <<<IMPROVE:musa_functions>>>",
            "MUSA_FUNCTIONS = ['kernel']",
            "# <<<END_IMPROVE>>>",
            "class ModelNew(nn.Module):",
            "    def __init__(self):",
            "        # <<<IMPROVE:init_body>>>",
            "        # <<<END_IMPROVE>>>",
            "    def forward(self, x):",
            "        # <<<IMPROVE:forward_body>>>",
            "        return MUSA_EXTENSION.kernel(x)",
            "        # <<<END_IMPROVE>>>",
        ]
    )

    def _kb_musa_task(self) -> TaskSpec:
        return TaskSpec(
            name="kb_musa_demo",
            description="demo",
            source_code=self._ANCHOR_SOURCE,
            reference_code="return x",
            function_name="ModelNew",
            reference_function_name="Model",
            test_cases=[],
            benchmark_cases=[],
            tags=["kernelbench", "official", "a_kernel", "kb_musa"],
            benchmark_family="kb_musa",
            backend="musa",
        )

    @staticmethod
    def _kernelbench_task() -> TaskSpec:
        return TaskSpec(
            name="kernelbench_demo",
            description="demo",
            source_code="# <<<IMPROVE:forward_stmt_1>>>\nreturn x\n# <<<END_IMPROVE>>>",
            reference_code="return x",
            function_name="ModelNew",
            reference_function_name="Model",
            test_cases=[],
            benchmark_cases=[],
            benchmark_family="kernelbench",
            backend="cuda",
        )

    @staticmethod
    def _musa_eval_task() -> TaskSpec:
        return TaskSpec(
            name="musa_eval_demo",
            description="demo",
            source_code=(
                "# <<<IMPROVE:helpers>>>\n# <<<END_IMPROVE>>>\n"
                "# <<<IMPROVE:init_body>>>\n# <<<END_IMPROVE>>>\n"
                "# <<<IMPROVE:forward_body>>>\n# <<<END_IMPROVE>>>\n"
            ),
            reference_code="return x",
            function_name="ModelNew",
            reference_function_name="Model",
            test_cases=[],
            benchmark_cases=[],
            tags=["musa", "a_kernel"],
            benchmark_family="musa_eval",
            backend="musa",
        )

    def test_kb_musa_four_roles_carry_the_new_abi(self) -> None:
        task = self._kb_musa_task()
        for role in ("search", "plan", "code", "debug"):
            with self.subTest(role=role):
                suffix = _task_prompt_suffix(task, role)
                for token in (
                    "MUSA_CPP_SRC",
                    "MUSA_DEVICE_SRC",
                    "MUSA_FUNCTIONS",
                    "PYBIND11_MODULE(TORCH_EXTENSION_NAME",
                    "MUSA_EXTENSION",
                    "__init__",
                    "forward",
                    "IMPROVE",
                    "torch_musa/csrc/core/MUSAStream.h",
                ):
                    self.assertIn(token, suffix)

    def test_kb_musa_four_roles_exclude_the_old_platform_abi(self) -> None:
        task = self._kb_musa_task()
        for role in ("search", "plan", "code", "debug"):
            with self.subTest(role=role):
                suffix = _task_prompt_suffix(task, role)
                for token in _OLD_PLATFORM_TOKENS:
                    self.assertNotIn(token, suffix)
                self.assertNotIn("evaluated on CUDA", suffix)

    def test_debug_role_has_the_static_repair_order(self) -> None:
        suffix = _task_prompt_suffix(self._kb_musa_task(), "debug")
        for token in (
            "Repair order",
            "missing or non-literal",
            "pybind exports",
            "MUSA_EXTENSION.<name>",
            "PyTorch fallback",
            "anchors",
        ):
            self.assertIn(token, suffix)

    def test_other_profiles_keep_their_contracts(self) -> None:
        kernelbench = _task_prompt_suffix(self._kernelbench_task(), "code")
        self.assertIn(
            "This task comes from the real KernelBench benchmark and is evaluated on CUDA.",
            kernelbench,
        )
        self.assertIn("Return executable Python code only", kernelbench)
        musa_eval = _task_prompt_suffix(self._musa_eval_task(), "code")
        self.assertIn("MUSA operator-evaluation package", musa_eval)
        self.assertIn("A-tier contract", musa_eval)
        self.assertIn("load_inline", musa_eval)
        self.assertNotIn("KernelBench-MUSA single-file candidate", musa_eval)

    def test_guidance_conflicts_are_shielded_only_for_kb_musa(self) -> None:
        set_prompt_guidance(
            "Prefer vectorized loads.\nKeep the old CUDA_CPP_SRC scaffold with load_inline.\n",
            "kw-kbm02-test",
        )
        try:
            kb_musa = _task_prompt_suffix(self._kb_musa_task(), "code")
            kernelbench = _task_prompt_suffix(self._kernelbench_task(), "code")
        finally:
            clear_prompt_guidance()
        self.assertIn("Prefer vectorized loads", kb_musa)
        self.assertNotIn("CUDA_CPP_SRC", kb_musa)
        self.assertNotIn("load_inline", kb_musa)
        self.assertIn("Keep the old CUDA_CPP_SRC", kernelbench)
        self.assertIn("load_inline", kernelbench)

    def test_debug_provider_prompt_uses_the_kb_musa_focus(self) -> None:
        provider = OpenAICompatibleProvider(OpenAICompatibleConfig(api_key="test"))
        provider._chat = mock.Mock(return_value="candidate")
        task = self._kb_musa_task()
        node = SearchNode("root", None, 0, task.source_code, "root")
        snapshot = NodeSnapshot(
            "root", None, 0, None, "runtime_fail", None, None, 0, "root", 0, None, None
        )
        provider.debug_code(task, node, AgentContext("debug", snapshot, snapshot))
        prompt = provider._chat.call_args.kwargs["system_prompt"]
        self.assertIn("KB-MUSA candidate contract first", prompt)
        for token in ("cuda", "load_inline", "_musa_cpp", "B-tier", "dispatch"):
            self.assertNotIn(token, prompt)


if __name__ == "__main__":
    unittest.main()
