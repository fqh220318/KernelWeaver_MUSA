"""Fail-closed builder for the KB-MUSA single-file candidate profile.

One eligible task from the KW-KBM-01 KbMusaSourceInventory becomes a TaskSpec
whose ``source_code`` is a *static* candidate skeleton for the colleague
KernelBench-MUSA candidate contract v1.  The skeleton keeps the official
``ModelNew`` state initialization and public ``__init__``/``forward``
signatures, declares the three contract literals, exports every declared
function through pybind11, and calls those functions directly through the
evaluator-injected ``MUSA_EXTENSION``.

The generated scaffold is an explicit fail-closed placeholder: the host
wrapper raises until a real MUSA kernel replaces it.  This module never
compiles or executes device code, never imports ``torch``, ``torch_musa`` or
the colleague ``kernelbench`` package, and never presents a static parse as
correctness or device evidence.
"""

from __future__ import annotations

import ast
import builtins
import hashlib
import re
import textwrap
from pathlib import Path

from ..core.loader import KernelBenchLoader
from ..models import GroundedRegion, TaskSpec
from ..utils import scan_anchor_regions
from .kb_musa_source import KbMusaSourceInventory, KbMusaSourceTask

__all__ = ["KbMusaCandidateError", "build_kb_musa_candidate_task"]

_FORBIDDEN_IMPORT_ROOTS = frozenset(
    {
        "ctypes",
        "multiprocessing",
        "os",
        "pathlib",
        "pty",
        "requests",
        "shutil",
        "socket",
        "subprocess",
        "sys",
        "urllib",
    }
)
_FORBIDDEN_CALLS = frozenset({"__import__", "compile", "eval", "exec", "open"})
_REJECTED_IMPORT_PREFIXES = (
    "kernelbench",
    "torch.utils.cpp_extension",
    "torch.cuda",
)
_DECLARATIONS = ("MUSA_CPP_SRC", "MUSA_DEVICE_SRC", "MUSA_FUNCTIONS")
_ANCHOR_NAMES = (
    "imports",
    "musa_cpp",
    "musa_device",
    "musa_functions",
    "init_body",
    "forward_body",
)
_LEVELS = (1, 2, 3)
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_BUILTIN_NAMES = frozenset(dir(builtins))


class KbMusaCandidateError(RuntimeError):
    """Raised when a KB-MUSA candidate task cannot be built fail-closed."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assigned_name(node: ast.stmt) -> str | None:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        return node.targets[0].id
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return node.target.id
    return None


def _find_model(tree: ast.Module, level: int, problem_id: int) -> ast.ClassDef:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Model":
            return node
    raise KbMusaCandidateError(
        f"L{level}/P{problem_id} reference source does not define the official class Model"
    )


def _find_method(
    model: ast.ClassDef, name: str, level: int, problem_id: int
) -> ast.FunctionDef | ast.AsyncFunctionDef:
    for node in model.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise KbMusaCandidateError(
        f"L{level}/P{problem_id} reference class Model has no {name!r} method"
    )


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


def _validate_import_module(module: str, level: int, problem_id: int) -> None:
    root = module.split(".", 1)[0]
    if root in _FORBIDDEN_IMPORT_ROOTS:
        raise KbMusaCandidateError(
            f"L{level}/P{problem_id}: import of {root!r} is not allowed by the KB-MUSA "
            "candidate contract."
        )
    for prefix in _REJECTED_IMPORT_PREFIXES:
        if module == prefix or module.startswith(prefix + "."):
            raise KbMusaCandidateError(
                f"L{level}/P{problem_id}: import of {module!r} is rejected for the KB-MUSA "
                "candidate profile (no JIT extension loader, non-MUSA device module or old "
                "kernelbench package)."
            )


def _extract_imports(
    tree: ast.Module, level: int, problem_id: int
) -> tuple[list[str], set[str]]:
    lines: list[str] = []
    bound: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                _validate_import_module(alias.name, level, problem_id)
                bound.add(alias.asname or alias.name.split(".", 1)[0])
            lines.append(ast.unparse(node))
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                raise KbMusaCandidateError(
                    f"L{level}/P{problem_id}: relative imports cannot be carried into a "
                    "standalone candidate module."
                )
            module = node.module or ""
            _validate_import_module(module, level, problem_id)
            for alias in node.names:
                if alias.name == "*":
                    raise KbMusaCandidateError(
                        f"L{level}/P{problem_id}: wildcard imports cannot be carried into the "
                        "candidate skeleton."
                    )
                bound.add(alias.asname or alias.name)
            lines.append(ast.unparse(node))
    return lines, bound


def _arg_names(args: ast.arguments) -> list[str]:
    names = [arg.arg for arg in args.posonlyargs]
    names.extend(arg.arg for arg in args.args)
    if args.vararg is not None:
        names.append(args.vararg.arg)
    names.extend(arg.arg for arg in args.kwonlyargs)
    if args.kwarg is not None:
        names.append(args.kwarg.arg)
    return names


def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    signature = f"{node.name}({ast.unparse(node.args)})"
    if node.returns is not None:
        signature += f" -> {ast.unparse(node.returns)}"
    return signature


def _literal_assignments(tree: ast.Module) -> list[tuple[str, str]]:
    assignments: list[tuple[str, str]] = []
    for node in tree.body:
        name = _assigned_name(node)
        if name is None:
            continue
        if not isinstance(node, (ast.Assign, ast.AnnAssign)) or node.value is None:
            continue
        try:
            ast.literal_eval(node.value)
        except (ValueError, TypeError):
            continue
        assignments.append((name, ast.unparse(node)))
    return assignments


def _required_literal_assignments(
    init_statements: list[ast.stmt],
    init_args: ast.arguments,
    bound: set[str],
    assignments: list[tuple[str, str]],
    level: int,
    problem_id: int,
) -> list[str]:
    available = set(bound) | set(_BUILTIN_NAMES) | {"self", "__class__"}
    available.update(_arg_names(init_args))
    loaded: set[str] = set()
    stored: set[str] = set()
    for statement in init_statements:
        for node in ast.walk(statement):
            if isinstance(node, ast.Name):
                if isinstance(node.ctx, ast.Load):
                    loaded.add(node.id)
                else:
                    stored.add(node.id)
    available |= stored
    literal_names = {name for name, _ in assignments}
    needed = loaded - available
    missing = sorted(name for name in needed if name not in literal_names)
    if missing:
        raise KbMusaCandidateError(
            f"L{level}/P{problem_id}: __init__ depends on module-level name(s) that are not "
            f"literal constants and cannot be carried safely: {', '.join(missing)}."
        )
    return [text for name, text in assignments if name in needed]


def _forward_call_arguments(args: ast.arguments) -> str:
    parts: list[str] = []
    for arg in list(args.posonlyargs) + list(args.args):
        if arg.arg == "self":
            continue
        parts.append(arg.arg)
    if args.vararg is not None:
        parts.append("*" + args.vararg.arg)
    for arg in args.kwonlyargs:
        parts.append(f"{arg.arg}={arg.arg}")
    if args.kwarg is not None:
        parts.append("**" + args.kwarg.arg)
    return ", ".join(parts)


def _cpp_wrapper_parameters(args: ast.arguments) -> str:
    if args.vararg is not None or args.kwarg is not None or args.kwonlyargs:
        return "pybind11::args, pybind11::kwargs"
    positional = [arg for arg in list(args.posonlyargs) + list(args.args) if arg.arg != "self"]
    return ", ".join(f"torch::Tensor arg{index}" for index in range(len(positional)))


def _cpp_sources(
    function: str, wrapper_parameters: str, level: int, problem_id: int
) -> tuple[list[str], list[str]]:
    cpp = [
        "#include <torch/extension.h>",
        "",
        f"torch::Tensor {function}({wrapper_parameters});",
        "",
        "PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {",
        f'    module.def("{function}", &{function},',
        f'               "KB-MUSA scaffold L{level}/P{problem_id} placeholder; fails closed until implemented");',
        "}",
    ]
    device = [
        f"// KB-MUSA scaffold placeholder for Level {level} / Problem {problem_id}.",
        "// No MUSA kernel is implemented yet.  The host wrapper below fails closed",
        "// by design; replace both extension sources and forward_body with the real",
        "// custom operator before any runtime evaluation.  A static parse proves only",
        "// the submission contract, never correctness or device execution.",
        "",
        "#include <torch/extension.h>",
        "",
        f"torch::Tensor {function}({wrapper_parameters}) {{",
        f'    TORCH_CHECK(false, "KB-MUSA scaffold L{level}/P{problem_id}: MUSA kernel is not implemented yet");',
        "    return torch::Tensor();",
        "}",
    ]
    return cpp, device


def _check_candidate_policy(tree: ast.Module, level: int, problem_id: int) -> None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                _validate_import_module(alias.name, level, problem_id)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                raise KbMusaCandidateError(
                    f"L{level}/P{problem_id}: candidate contains a relative import."
                )
            _validate_import_module(node.module or "", level, problem_id)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _FORBIDDEN_CALLS
        ):
            raise KbMusaCandidateError(
                f"L{level}/P{problem_id}: candidate calls forbidden function "
                f"{node.func.id!r}."
            )
    for statement in tree.body:
        if isinstance(statement, ast.Expr) and not (
            isinstance(statement.value, ast.Constant)
            and isinstance(statement.value.value, str)
        ):
            raise KbMusaCandidateError(
                f"L{level}/P{problem_id}: candidate has a module-level expression."
            )


def _validate_generated_source(source: str, function: str, level: int, problem_id: int) -> None:
    try:
        tree = ast.parse(source, filename=f"<kb-musa-l{level}-p{problem_id}-candidate>")
    except SyntaxError as exc:
        raise KbMusaCandidateError(
            f"L{level}/P{problem_id}: generated candidate is not valid Python: {exc}"
        ) from exc
    values: dict[str, object] = {}
    for statement in tree.body:
        name = _assigned_name(statement)
        if name not in _DECLARATIONS:
            continue
        if name in values:
            raise KbMusaCandidateError(
                f"L{level}/P{problem_id}: duplicate candidate declaration {name}."
            )
        if not isinstance(statement, (ast.Assign, ast.AnnAssign)) or statement.value is None:
            raise KbMusaCandidateError(
                f"L{level}/P{problem_id}: {name} is not a literal assignment."
            )
        try:
            values[name] = ast.literal_eval(statement.value)
        except (ValueError, TypeError) as exc:
            raise KbMusaCandidateError(
                f"L{level}/P{problem_id}: {name} must be a literal value."
            ) from exc
    missing = [name for name in _DECLARATIONS if name not in values]
    if missing:
        raise KbMusaCandidateError(
            f"L{level}/P{problem_id}: generated candidate misses declarations "
            + ", ".join(missing)
            + "."
        )
    cpp_source, device_source, functions = (values[name] for name in _DECLARATIONS)
    if not isinstance(cpp_source, str) or not isinstance(device_source, str):
        raise KbMusaCandidateError(
            f"L{level}/P{problem_id}: extension sources must be strings."
        )
    if not cpp_source.strip() or not device_source.strip():
        raise KbMusaCandidateError(
            f"L{level}/P{problem_id}: extension sources must not be empty."
        )
    if not isinstance(functions, (tuple, list)) or not functions:
        raise KbMusaCandidateError(
            f"L{level}/P{problem_id}: MUSA_FUNCTIONS must be a non-empty list of names."
        )
    if any(not isinstance(name, str) or not _IDENTIFIER.fullmatch(name) for name in functions):
        raise KbMusaCandidateError(
            f"L{level}/P{problem_id}: MUSA_FUNCTIONS entries must be valid identifiers."
        )
    if len(set(functions)) != len(functions):
        raise KbMusaCandidateError(
            f"L{level}/P{problem_id}: MUSA_FUNCTIONS must not contain duplicates."
        )
    if "PYBIND11_MODULE(TORCH_EXTENSION_NAME" not in cpp_source:
        raise KbMusaCandidateError(
            f"L{level}/P{problem_id}: MUSA_CPP_SRC does not register the pybind module."
        )
    for name in functions:
        if not re.search(rf"\.def\s*\(\s*['\"]{re.escape(name)}['\"]", cpp_source):
            raise KbMusaCandidateError(
                f"L{level}/P{problem_id}: MUSA_CPP_SRC does not export function {name!r}."
            )
    if function not in functions:
        raise KbMusaCandidateError(
            f"L{level}/P{problem_id}: generated function {function!r} is not declared."
        )
    model = next(
        (node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ModelNew"),
        None,
    )
    if model is None:
        raise KbMusaCandidateError(
            f"L{level}/P{problem_id}: generated candidate has no ModelNew class."
        )
    forward = next(
        (
            node
            for node in model.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "forward"
        ),
        None,
    )
    if forward is None:
        raise KbMusaCandidateError(
            f"L{level}/P{problem_id}: generated ModelNew has no forward method."
        )
    called: set[str] = set()
    for node in ast.walk(forward):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "MUSA_EXTENSION"
        ):
            called.add(node.func.attr)
    if called != set(functions):
        raise KbMusaCandidateError(
            f"L{level}/P{problem_id}: forward calls {sorted(called)} but declared functions "
            f"are {sorted(functions)}."
        )
    for statement in tree.body:
        if _assigned_name(statement) == "MUSA_EXTENSION":
            raise KbMusaCandidateError(
                f"L{level}/P{problem_id}: MUSA_EXTENSION must be injected by the evaluator, "
                "not assigned by the candidate."
            )
    _check_candidate_policy(tree, level, problem_id)
    scan = scan_anchor_regions(source)
    if scan.errors:
        raise KbMusaCandidateError(
            f"L{level}/P{problem_id}: malformed IMPROVE anchors: " + "; ".join(scan.errors)
        )
    names = [region.name for region in scan.regions]
    if names != list(_ANCHOR_NAMES):
        raise KbMusaCandidateError(
            f"L{level}/P{problem_id}: unexpected anchor layout {names}."
        )


def _region_role(anchor_name: str) -> str:
    if anchor_name in {"imports", "helpers"} or anchor_name.startswith(("cuda_", "musa_")):
        return "helper"
    if anchor_name == "init_body":
        return "init"
    if anchor_name == "forward_body" or anchor_name.startswith("forward_stmt_"):
        return "forward"
    return "unknown"


def _grounded_regions(source: str, level: int, problem_id: int) -> list[GroundedRegion]:
    scan = scan_anchor_regions(source)
    if scan.errors:
        raise KbMusaCandidateError(
            f"L{level}/P{problem_id}: malformed IMPROVE anchors: " + "; ".join(scan.errors)
        )
    regions: list[GroundedRegion] = []
    for region in scan.regions:
        start_line = source.count("\n", 0, region.begin_start) + 1
        end_line = source.count("\n", 0, region.end) + 1
        excerpt = textwrap.dedent(source[region.body_start : region.body_end]).strip("\n")
        regions.append(
            GroundedRegion(
                anchor_name=region.name,
                region_role=_region_role(region.name),
                start_line=start_line,
                end_line=end_line,
                source_excerpt=excerpt,
                source_hash=hashlib.sha1(excerpt.encode("utf-8")).hexdigest()[:12],
            )
        )
    return regions


def _build_candidate_source(reference: str, level: int, problem_id: int) -> str:
    try:
        tree = ast.parse(reference, filename=f"<kb-musa-l{level}-p{problem_id}-reference>")
    except SyntaxError as exc:
        raise KbMusaCandidateError(
            f"L{level}/P{problem_id}: reference source is not valid Python: {exc}"
        ) from exc
    model = _find_model(tree, level, problem_id)
    imports, bound = _extract_imports(tree, level, problem_id)
    init = _find_method(model, "__init__", level, problem_id)
    forward = _find_method(model, "forward", level, problem_id)
    init_statements = [statement for statement in init.body if not _is_super_init(statement)]
    assignments = _literal_assignments(tree)
    required_assignments = _required_literal_assignments(
        init_statements, init.args, bound, assignments, level, problem_id
    )
    if "nn" not in bound:
        imports.append("import torch.nn as nn")
        bound.add("nn")
    helpers = [
        node
        for node in model.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name not in {"__init__", "forward"}
    ]
    function = f"kb_musa_l{level}_p{problem_id}_forward"
    call_arguments = _forward_call_arguments(forward.args)
    wrapper_parameters = _cpp_wrapper_parameters(forward.args)
    cpp_lines, device_lines = _cpp_sources(function, wrapper_parameters, level, problem_id)

    lines: list[str] = [
        '"""',
        f"KB-MUSA candidate scaffold (static contract v1) for Level {level} / Problem {problem_id}.",
        "",
        "Generated by KW-KBM-02 from the pinned KernelBench-MUSA reference source.",
        "The official evaluator compiles MUSA_CPP_SRC and MUSA_DEVICE_SRC, injects",
        "MUSA_EXTENSION, and calls ModelNew.forward.  The declared host wrapper is an",
        "explicit fail-closed placeholder, not a correct kernel.",
        "Evidence scope: static/cpu only; no compilation, device execution or correctness.",
        '"""',
        "",
        "# <<<IMPROVE:imports>>>",
    ]
    lines.extend(imports)
    lines.extend(["# <<<END_IMPROVE>>>", ""])
    for assignment in required_assignments:
        lines.extend([assignment, ""])
    lines.extend(["# <<<IMPROVE:musa_cpp>>>", 'MUSA_CPP_SRC = r"""'])
    lines.extend(cpp_lines)
    lines.extend(['"""', "# <<<END_IMPROVE>>>", ""])
    lines.extend(["# <<<IMPROVE:musa_device>>>", 'MUSA_DEVICE_SRC = r"""'])
    lines.extend(device_lines)
    lines.extend(['"""', "# <<<END_IMPROVE>>>", ""])
    lines.extend(
        [
            "# <<<IMPROVE:musa_functions>>>",
            f'MUSA_FUNCTIONS = ["{function}"]',
            "# <<<END_IMPROVE>>>",
            "",
            "class ModelNew(nn.Module):",
            f"    def {_signature(init)}:",
            "        super().__init__()",
            "        # <<<IMPROVE:init_body>>>",
        ]
    )
    for statement in init_statements:
        for line in ast.unparse(statement).splitlines():
            lines.append("        " + line if line else "")
    lines.extend(["        # <<<END_IMPROVE>>>", "", f"    def {_signature(forward)}:"])
    lines.extend(
        [
            "        # <<<IMPROVE:forward_body>>>",
            f"        return MUSA_EXTENSION.{function}({call_arguments})",
            "        # <<<END_IMPROVE>>>",
        ]
    )
    for helper in helpers:
        lines.append("")
        for line in ast.unparse(helper).splitlines():
            lines.append("    " + line)
    source = "\n".join(lines).rstrip() + "\n"
    _validate_generated_source(source, function, level, problem_id)
    return source


def _validate_query(level: int, problem_id: int) -> None:
    if type(level) is not int or level not in _LEVELS:
        raise KbMusaCandidateError(f"level must be an int in {_LEVELS}, got {level!r}.")
    if type(problem_id) is not int or problem_id <= 0:
        raise KbMusaCandidateError(
            f"problem_id must be a positive int, got {problem_id!r}."
        )


def _select_task(
    inventory: KbMusaSourceInventory, level: int, problem_id: int
) -> KbMusaSourceTask:
    eligible = [
        task
        for task in inventory.eligible_tasks
        if task.level == level and task.problem_id == problem_id
    ]
    if len(eligible) > 1:
        raise KbMusaCandidateError(
            f"L{level}/P{problem_id} is ambiguous in the bound inventory "
            f"({len(eligible)} eligible entries)."
        )
    if not eligible:
        excluded = [
            task
            for task in inventory.excluded_tasks
            if task.level == level and task.problem_id == problem_id
        ]
        if excluded:
            reason = (
                excluded[0].exclusion_reason
                or f"audit status is {excluded[0].audit_status!r}"
            )
            raise KbMusaCandidateError(
                f"L{level}/P{problem_id} is not eligible in the bound inventory: {reason}."
            )
        raise KbMusaCandidateError(
            f"L{level}/P{problem_id} is not present in the bound KB-MUSA inventory."
        )
    task = eligible[0]
    if not task.eligible:
        raise KbMusaCandidateError(
            f"L{level}/P{problem_id} inventory entry is marked ineligible."
        )
    if task.audit_status != "supported":
        raise KbMusaCandidateError(
            f"L{level}/P{problem_id} audit status is {task.audit_status!r}, expected 'supported'."
        )
    if task.level != level or task.problem_id != problem_id:
        raise KbMusaCandidateError(
            f"L{level}/P{problem_id} inventory entry has mismatched identity."
        )
    return task


def _verify_bound_source(
    inventory: KbMusaSourceInventory, task: KbMusaSourceTask
) -> Path:
    try:
        root = Path(inventory.kb_root).resolve(strict=True)
    except OSError as exc:
        raise KbMusaCandidateError(
            f"bound KB-MUSA root is not accessible: {inventory.kb_root}"
        ) from exc
    if not root.is_dir():
        raise KbMusaCandidateError(f"bound KB-MUSA root is not a directory: {root}.")
    try:
        path = Path(task.source_path).resolve(strict=True)
    except OSError as exc:
        raise KbMusaCandidateError(
            f"L{task.level}/P{task.problem_id} source file is missing: {task.source_path}"
        ) from exc
    if not path.is_file():
        raise KbMusaCandidateError(
            f"L{task.level}/P{task.problem_id} source path is not a file: {path}."
        )
    if not path.is_relative_to(root):
        raise KbMusaCandidateError(
            f"L{task.level}/P{task.problem_id} source {path} is outside the bound "
            f"KB-MUSA root {root}."
        )
    if not path.name.startswith(f"{task.problem_id}_") or path.suffix != ".py":
        raise KbMusaCandidateError(
            f"L{task.level}/P{task.problem_id} source file name does not match the task identity: "
            f"{path.name}."
        )
    actual = _sha256_file(path)
    if actual != task.source_sha256:
        raise KbMusaCandidateError(
            f"L{task.level}/P{task.problem_id} source SHA-256 mismatch: inventory="
            f"{task.source_sha256}, actual={actual}; the bound inventory is stale."
        )
    return path


def _load_reference_spec(
    inventory: KbMusaSourceInventory, level: int, problem_id: int, bound_path: Path
) -> TaskSpec:
    loader = KernelBenchLoader()
    try:
        spec = loader.load_official_problem(
            inventory.kb_root,
            level,
            problem_id,
            backend="musa",
            tier="A_kernel",
            semantics_enabled=False,
        )
    except Exception as exc:
        raise KbMusaCandidateError(
            f"could not load L{level}/P{problem_id} from the bound KB-MUSA checkout: {exc}"
        ) from exc
    if spec.level != level or spec.problem_id != problem_id:
        raise KbMusaCandidateError(
            f"KernelBenchLoader returned mismatched identity for L{level}/P{problem_id}: "
            f"L{spec.level}/P{spec.problem_id}."
        )
    if spec.backend != "musa":
        raise KbMusaCandidateError(
            f"KernelBenchLoader returned backend {spec.backend!r} for L{level}/P{problem_id}, "
            "expected 'musa'."
        )
    if spec.benchmark_family != "kernelbench":
        raise KbMusaCandidateError(
            f"KernelBenchLoader returned family {spec.benchmark_family!r} for "
            f"L{level}/P{problem_id}, expected 'kernelbench'."
        )
    if spec.source_origin is None:
        raise KbMusaCandidateError(
            f"KernelBenchLoader returned no source_origin for L{level}/P{problem_id}."
        )
    origin = Path(spec.source_origin).resolve()
    if origin != bound_path:
        raise KbMusaCandidateError(
            f"KernelBenchLoader selected a different source for L{level}/P{problem_id}: "
            f"bound={bound_path}, parsed={origin}."
        )
    return spec


def build_kb_musa_candidate_task(
    inventory: KbMusaSourceInventory, level: int, problem_id: int
) -> TaskSpec:
    """Return the static KB-MUSA candidate TaskSpec for one eligible task.

    The inventory must come from
    :func:`src.evaluation.kb_musa_source.load_kb_musa_source_inventory`; this
    function never consults the environment, the current directory or another
    checkout.  The emitted ``source_code`` is parseable by the colleague
    checkout's ``parse_candidate_source`` but is not a correct or executed
    kernel, and is never evidence of device behaviour.
    """

    if not isinstance(inventory, KbMusaSourceInventory):
        raise KbMusaCandidateError(
            "inventory must be a KbMusaSourceInventory produced by KW-KBM-01."
        )
    _validate_query(level, problem_id)
    task = _select_task(inventory, level, problem_id)
    bound_path = _verify_bound_source(inventory, task)
    spec = _load_reference_spec(inventory, level, problem_id, bound_path)
    try:
        reference = bound_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise KbMusaCandidateError(
            f"could not read L{level}/P{problem_id} reference source: {bound_path}"
        ) from exc
    if spec.reference_code != reference:
        raise KbMusaCandidateError(
            f"L{level}/P{problem_id} reference text changed between the hash check and the "
            "KernelBenchLoader parse."
        )
    source = _build_candidate_source(reference, level, problem_id)
    regions = _grounded_regions(source, level, problem_id)
    tags = list(dict.fromkeys([*spec.tags, "kb_musa"]))
    return TaskSpec(
        name=spec.name,
        description=spec.description,
        source_code=source,
        reference_code=reference,
        function_name=spec.function_name,
        reference_function_name=spec.reference_function_name,
        test_cases=spec.test_cases,
        benchmark_cases=spec.benchmark_cases,
        tags=tags,
        strategy_catalog=spec.strategy_catalog,
        source_origin=spec.source_origin,
        benchmark_family="kb_musa",
        entry_kind=spec.entry_kind,
        level=level,
        problem_id=problem_id,
        backend="musa",
        source_root=spec.source_root,
        grounded_regions=regions,
        semantic_profile=spec.semantic_profile,
        musa_contract=None,
    )
