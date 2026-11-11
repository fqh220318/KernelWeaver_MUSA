"""Thin KernelBench loader used by the STARK workflow.

This module deliberately avoids per-problem adapter specs. It only reads an
official KernelBench problem, builds a generic ModelNew scaffold, and leaves
optimization target selection to the Plan Agent.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..backends import (
    is_cute_backend,
    is_musa_backend,
    is_native_cuda_backend,
    is_supported_kernelbench_backend,
    is_tilelang_backend,
    supported_kernelbench_backends_text,
)
from ..models import GroundedRegion, TaskSpec, TestCase
from ..musa_contract import (
    MusaContractError,
    MusaTaskContract,
    filter_allowed_imports,
)
from ..semantics import SemanticAnalyzer, SemanticProfile
from ..utils import scan_anchor_regions


class KernelBenchLoadError(ValueError):
    pass


MUSA_TASK_REQUIRED_FILES = ("task.json", "problem.py")
MUSA_TASK_TIERS = ("A_kernel", "B_library")
_MUSA_PRIVATE_PATH_PARTS = {"private", "hidden", "cases.private.json"}


@dataclass(slots=True)
class ProblemInfo:
    path: Path
    source_code: str
    description: str
    imports_block: str
    class_preamble: str
    helper_methods: str
    init_signature: str
    init_body: str
    forward_signature: str
    forward_body: str
    forward_steps: list[str]


class KernelBenchLoader:
    """Load official KernelBench problems without handwritten task adapters."""

    def load_official_problem(
        self,
        kernelbench_root: str | Path,
        level: int,
        problem_id: int,
        backend: str = "triton",
        semantics_enabled: bool = True,
        semantics_mode: str = "rule",
        semantics_max_anchor_hints: int = 6,
        tier: str | None = None,
    ) -> TaskSpec:
        if not is_supported_kernelbench_backend(backend):
            raise KernelBenchLoadError(
                f"Unsupported KernelBench backend: {backend}. Supported backends: {supported_kernelbench_backends_text()}."
            )
        root = Path(kernelbench_root)
        problem_path = self._resolve_problem_path(root, level, problem_id, backend=backend)
        info = self._inspect_problem(problem_path)
        scaffold = self._build_scaffold(
            info, level=level, problem_id=problem_id, backend=backend, tier=tier
        )
        grounded_regions = self._extract_grounded_regions(scaffold)
        semantic_profile = self._build_semantic_profile(
            info,
            grounded_regions,
            backend=backend,
            enabled=semantics_enabled,
            mode=semantics_mode,
            max_anchor_hints=semantics_max_anchor_hints,
        )
        tags = self._tags(level, backend, problem_path)
        if tier:
            tags.append(str(tier).strip().lower())
        return TaskSpec(
            name=self._task_name(level, problem_id, problem_path),
            description=f"KernelBench Level {level} / Problem {problem_id}: {info.description}",
            source_code=scaffold,
            reference_code=info.source_code,
            function_name="ModelNew",
            reference_function_name="Model",
            test_cases=[],
            benchmark_cases=[],
            tags=tags,
            strategy_catalog=[],
            source_origin=str(problem_path),
            benchmark_family="kernelbench",
            entry_kind="model_class",
            level=level,
            problem_id=problem_id,
            backend=backend,
            source_root=str(root),
            grounded_regions=grounded_regions,
            semantic_profile=semantic_profile,
        )


    @staticmethod
    def _build_semantic_profile(
        info: ProblemInfo,
        grounded_regions: list[GroundedRegion],
        backend: str,
        enabled: bool,
        mode: str,
        max_anchor_hints: int,
    ) -> SemanticProfile | None:
        if not enabled:
            return SemanticProfile(enabled=False, mode=mode, op_type="disabled", summary="Semantic analysis is disabled.")
        return SemanticAnalyzer().analyze(
            info,
            grounded_regions,
            backend=backend,
            mode=mode,
            max_anchor_hints=max_anchor_hints,
        )

    def _resolve_problem_path(
        self,
        kernelbench_root: Path,
        level: int,
        problem_id: int,
        backend: str = "triton",
    ) -> Path:
        candidate_dirs = [
            kernelbench_root / "KernelBench" / f"level{level}",
            kernelbench_root / f"level{level}",
        ]
        if is_musa_backend(backend):
            # Some MUSA checkouts mirror the official levels under level<N>_musa.
            # Prefer the plain level when both exist (it carries official problems).
            candidate_dirs.extend(
                [
                    kernelbench_root / "KernelBench" / f"level{level}_musa",
                    kernelbench_root / f"level{level}_musa",
                ]
            )
        existing_dirs = [path for path in candidate_dirs if path.exists()]
        if not existing_dirs:
            locations = ", ".join(str(path) for path in candidate_dirs)
            raise KernelBenchLoadError(f"KernelBench level directory does not exist. Checked: {locations}")
        for level_dir in existing_dirs:
            matches = sorted(level_dir.glob(f"{problem_id}_*.py"))
            if matches:
                return matches[0]
        searched = ", ".join(str(path) for path in existing_dirs)
        raise KernelBenchLoadError(f"KernelBench problem L{level}/P{problem_id} was not found under: {searched}")

    def _inspect_problem(self, path: Path) -> ProblemInfo:
        source = path.read_text(encoding="utf-8")
        try:
            module = ast.parse(source, filename=str(path))
        except SyntaxError as exc:
            location = f"{path}:{exc.lineno}:{exc.offset}"
            raise KernelBenchLoadError(f"Official KernelBench source has invalid syntax at {location}: {exc.msg}") from exc
        model_class = self._find_class(module, "Model", path)
        self._find_function(module, "get_inputs", path)
        self._find_function(module, "get_init_inputs", path)
        init_node = self._find_method(model_class, "__init__", path)
        forward_node = self._find_method(model_class, "forward", path)
        return ProblemInfo(
            path=path,
            source_code=source,
            description=ast.get_docstring(model_class) or path.stem.replace("_", " "),
            imports_block=self._extract_imports(source, module),
            class_preamble=self._extract_class_preamble(source, model_class),
            helper_methods=self._extract_helper_methods(source, model_class),
            init_signature=self._extract_signature(source, init_node),
            init_body=self._extract_body(source, init_node, drop_super_init=True),
            forward_signature=self._extract_signature(source, forward_node),
            forward_body=self._extract_body(source, forward_node, drop_super_init=False),
            forward_steps=self._extract_forward_steps(source, forward_node),
        )

    def _build_scaffold(
        self,
        info: ProblemInfo,
        level: int | None,
        problem_id: int | None,
        backend: str,
        tier: str | None = None,
    ) -> str:
        if is_native_cuda_backend(backend):
            return self._build_cuda_scaffold(info, level or 1, problem_id or 1)
        if is_musa_backend(backend):
            return self._build_musa_scaffold(
                info,
                level=level,
                problem_id=problem_id,
                tier=tier,
            )
        if is_tilelang_backend(backend):
            return self._build_dsl_scaffold(
                info,
                level=level,
                helper_lines=[
                    "_STARK_TILELANG_KERNEL = None",
                    "",
                    "def _stark_import_tilelang():",
                    "    import tilelang",
                    "    import tilelang.language as T",
                    "    return tilelang, T",
                ],
                kernel_anchor="tilelang_kernel",
                kernel_comment="Define or cache TileLang kernels/helpers here.",
            )
        if is_cute_backend(backend):
            return self._build_dsl_scaffold(
                info,
                level=level,
                helper_lines=[
                    "_STARK_CUTE_KERNEL = None",
                    "",
                    "def _stark_import_cute():",
                    "    import cutlass",
                    "    import cutlass.cute as cute",
                    "    return cutlass, cute",
                ],
                kernel_anchor="cute_kernel",
                kernel_comment="Define or cache CuTe DSL kernels/helpers here.",
            )
        return self._build_python_scaffold(info, level=level)

    def _build_python_scaffold(self, info: ProblemInfo, level: int) -> str:
        parts = self._imports_and_helpers(info.imports_block, helper_lines=[])
        parts.append("class ModelNew(nn.Module):")
        self._append_class_body(parts, info, level=level, forward_intro=[])
        return "\n".join(parts).rstrip() + "\n"

    def _build_dsl_scaffold(
        self,
        info: ProblemInfo,
        level: int,
        helper_lines: list[str],
        kernel_anchor: str,
        kernel_comment: str,
    ) -> str:
        parts = self._imports_and_helpers(info.imports_block, helper_lines=helper_lines)
        parts.extend([
            f"# <<<IMPROVE:{kernel_anchor}>>>",
            f"# {kernel_comment}",
            "# Keep the public ModelNew interface unchanged.",
            "# <<<END_IMPROVE>>>",
            "",
            "class ModelNew(nn.Module):",
        ])
        self._append_class_body(
            parts,
            info,
            level=level,
            forward_intro=["# Baseline fallback keeps the official PyTorch forward path."],
        )
        return "\n".join(parts).rstrip() + "\n"

    def _build_cuda_scaffold(self, info: ProblemInfo, level: int, problem_id: int) -> str:
        imports = self._ensure_cuda_imports(info.imports_block)
        helper_lines = [
            "_STARK_EXTENSION = None",
            "",
            "def _stark_strip_anchor_markers(source: str) -> str:",
            "    cleaned_lines = []",
            "    for line in source.splitlines():",
            "        stripped = line.lstrip()",
            "        if stripped.startswith('# <<<IMPROVE:') or stripped.startswith('# <<<END_IMPROVE>>>'):",
            "            continue",
            "        cleaned_lines.append(line)",
            "    return '\\n'.join(cleaned_lines)",
            "",
            "def _stark_extension_name() -> str:",
            "    digest = hashlib.sha1((_stark_strip_anchor_markers(CUDA_CPP_SRC) + _stark_strip_anchor_markers(CUDA_CU_SRC)).encode('utf-8')).hexdigest()[:12]",
            f"    return f'stark_cuda_l{level}_p{problem_id}_{{digest}}'",
            "",
            "def _stark_get_extension():",
            "    global _STARK_EXTENSION",
            "    if _STARK_EXTENSION is None:",
            "        _STARK_EXTENSION = load_inline(",
            "            name=_stark_extension_name(),",
            "            cpp_sources=_stark_strip_anchor_markers(CUDA_CPP_SRC),",
            "            cuda_sources=_stark_strip_anchor_markers(CUDA_CU_SRC),",
            "            functions=None,",
            "            extra_cflags=['-O3'],",
            "            extra_cuda_cflags=['-O3', '--use_fast_math'],",
            "            with_cuda=True,",
            "            verbose=False,",
            "        )",
            "    return _STARK_EXTENSION",
        ]
        parts = self._imports_and_helpers(imports, helper_lines=helper_lines)
        parts.extend([
            'CUDA_CPP_SRC = r"""',
            "# <<<IMPROVE:cuda_cpp>>>",
            "#include <torch/extension.h>",
            "",
            "// Add pybind exports for custom CUDA entrypoints here.",
            "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}",
            "# <<<END_IMPROVE>>>",
            '"""',
            "",
            'CUDA_CU_SRC = r"""',
            "# <<<IMPROVE:cuda_cu>>>",
            "#include <torch/extension.h>",
            "#include <cuda.h>",
            "#include <cuda_runtime.h>",
            "",
            "// Add CUDA kernels and exported wrapper functions here.",
            "# <<<END_IMPROVE>>>",
            '"""',
            "",
            "class ModelNew(nn.Module):",
        ])
        self._append_class_body(
            parts,
            info,
            level=level,
            forward_intro=[
                "# Baseline fallback keeps the official PyTorch forward path.",
                "# After implementing CUDA_CPP_SRC / CUDA_CU_SRC, call _stark_get_extension().your_entrypoint(...).",
            ],
        )
        return "\n".join(parts).rstrip() + "\n"

    def _build_musa_scaffold(
        self,
        info: ProblemInfo,
        level: int | None,
        problem_id: int | None,
        tier: str | None = None,
        contract: MusaTaskContract | None = None,
    ) -> str:
        """Build a MUSA scaffold, preserving the A-tier/B-tier contract split.

        A-tier (``A_kernel``) tasks get the neutral JIT-extension scaffold: it
        is the only supported compile path on torch_musa because
        ``torch.utils.cpp_extension.load_inline`` is CUDA-only.  B-tier
        (``B_library``) tasks must remain a library composition and therefore
        must **not** import the evaluator's extension loader.

        ``contract`` is the task package's own declaration; its library policy
        decides which reference imports may be inherited.  A scaffold is
        generated source that the model must compile, so it is parsed here:
        a template bug has to fail at load time, not inside every attempt.
        """
        normalized_tier = str(tier or "A_kernel").strip()
        if normalized_tier not in MUSA_TASK_TIERS:
            raise KernelBenchLoadError(
                f"Unsupported MUSA task tier: {tier!r}. Supported tiers: {', '.join(MUSA_TASK_TIERS)}."
            )
        if normalized_tier == "B_library":
            # No declared policy means no allowed library: the scaffold keeps
            # only stdlib plumbing, which is the strictest reading of the tier.
            scaffold = self._build_musa_library_scaffold(
                info,
                level=level,
                problem_id=problem_id,
                library_policy=contract.library_policy if contract else {},
            )
        else:
            scaffold = self._build_musa_extension_scaffold(
                info, level=level, problem_id=problem_id
            )
        self._validate_scaffold(scaffold, info.path)
        return scaffold

    def _build_musa_extension_scaffold(
        self, info: ProblemInfo, level: int | None, problem_id: int | None
    ) -> str:
        imports = self._ensure_musa_imports(info.imports_block, tier="A_kernel")
        extension_suffix = f"l{level or 0}_p{problem_id or 0}"
        helper_lines = textwrap.dedent(
            f"""\
            MUSA_TIER = 'A_kernel'

            _STARK_EXTENSION = None

            def _stark_strip_anchor_markers(source: str) -> str:
                cleaned_lines = []
                for line in source.splitlines():
                    stripped = line.lstrip()
                    if stripped.startswith('# <<<IMPROVE:') or stripped.startswith('# <<<END_IMPROVE>>>'):
                        continue
                    cleaned_lines.append(line)
                return '\\n'.join(cleaned_lines)

            def _stark_exported_functions(source: str) -> list:
                # One m.def("name", &name, ...) call per line keeps this parser
                # exact without depending on Python regex escaping in the prompt.
                names = []
                marker = 'm.def('
                for line in source.splitlines():
                    if marker not in line:
                        continue
                    rest = line.split(marker, 1)[1].lstrip()
                    if not rest or rest[0] not in ('"', "'"):
                        continue
                    quote = rest[0]
                    end = rest.find(quote, 1)
                    if end > 1:
                        names.append(rest[1:end])
                return list(dict.fromkeys(names))

            def _stark_extension_name() -> str:
                digest = hashlib.sha1((_stark_strip_anchor_markers(MUSA_CPP_SRC) + _stark_strip_anchor_markers(MUSA_CU_SRC)).encode('utf-8')).hexdigest()[:12]
                return f'stark_musa_{extension_suffix}_{{digest}}'

            def _stark_get_extension():
                global _STARK_EXTENSION
                if _STARK_EXTENSION is None:
                    cpp_source = _stark_strip_anchor_markers(MUSA_CPP_SRC)
                    cuda_source = _stark_strip_anchor_markers(MUSA_CU_SRC)
                    functions = _stark_exported_functions(cpp_source + '\\n' + cuda_source)
                    if not functions:
                        raise RuntimeError(
                            'MUSA_CPP_SRC exports no function; add an m.def("<name>", &<name>) '
                            'entry to the musa_cpp region before calling _stark_get_extension().'
                        )
                    _STARK_EXTENSION = load_inline(
                        name=_stark_extension_name(),
                        cpp_sources=cpp_source,
                        cuda_sources=cuda_source,
                        functions=functions,
                        extra_cflags=['-O3'],
                        verbose=False,
                    )
                return _STARK_EXTENSION
            """
        ).strip("\n").splitlines()
        parts = self._imports_and_helpers(imports, helper_lines=helper_lines)
        parts.extend(
            [
                'MUSA_CPP_SRC = r"""',
                "# <<<IMPROVE:musa_cpp>>>",
                "#include <torch/extension.h>",
                "",
                "// Declare every host wrapper that the device source defines below.",
                "// Add the matching m.def(\"<name>\", &<name>, \"<name>\"); entries here.",
                "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}",
                "# <<<END_IMPROVE>>>",
                '"""',
                "",
                'MUSA_CU_SRC = r"""',
                "# <<<IMPROVE:musa_cu>>>",
                "#include <torch/extension.h>",
                "#include <musa_runtime.h>",
                "",
                "// Verified on this device (built and run through kernelbench.musa_extension):",
                "//   stream:  #include <torch_musa/csrc/core/MUSAStream.h>",
                "//            auto stream = c10::musa::getCurrentMUSAStream(tensor.get_device());",
                "//            kernel<<<grid, block, 0, stream.stream()>>>(...);",
                "//   guard:   #include <torch_musa/csrc/core/MUSAGuard.h>",
                "//            c10::musa::MUSAGuard device_guard(tensor.device());",
                "// The MUSA headers live under torch_musa/csrc/core/.  c10/musa/*, ATen/musa/*",
                "// and c10/cuda/* do not exist here; including them fails the mcc build.",
                "",
                "// Add MUSA kernels and exported host wrapper functions here.",
                "# <<<END_IMPROVE>>>",
                '"""',
                "",
                "class ModelNew(nn.Module):",
            ]
        )
        self._append_class_body(
            parts,
            info,
            level=level or 1,
            forward_intro=[
                "# Baseline fallback keeps the official PyTorch forward path.",
                "# After implementing MUSA_CPP_SRC / MUSA_CU_SRC, call _stark_get_extension().your_entrypoint(...).",
                "# MUSA compilation goes through kernelbench.musa_extension.load_inline (mcc); the CUDA-only loader must not be used.",
            ],
            include_reference_helpers=True,
        )
        return "\n".join(parts).rstrip() + "\n"

    def _build_musa_library_scaffold(
        self,
        info: ProblemInfo,
        level: int | None,
        problem_id: int | None,
        library_policy: dict[str, Any] | None = None,
    ) -> str:
        del level, problem_id
        imports = self._ensure_musa_imports(
            info.imports_block, tier="B_library", library_policy=library_policy
        )
        parts = self._imports_and_helpers(
            imports,
            helper_lines=[
                "MUSA_TIER = 'B_library'",
                "",
                "# B-tier submissions stay inside the task's library policy: use",
                "# torch_musa / whitelisted MUSA libraries, no custom device kernel",
                "# and no JIT extension loader.",
            ],
        )
        parts.extend(
            [
                "",
                "def _stark_dispatch_trace(selected_path: str, probe_status: str = 'pass') -> None:",
                '    """Append one B-tier dispatch-trace record (contract: KB_DISPATCH_TRACE)."""',
                '    trace_path = os.environ.get("KB_DISPATCH_TRACE")',
                '    case_id = os.environ.get("KB_DISPATCH_CASE_ID")',
                "    if not trace_path or not case_id:",
                "        return",
                '    with open(trace_path, "a", encoding="utf-8") as handle:',
                "        json.dump(",
                '            {"case_id": case_id, "selected_path": selected_path, "probe_status": probe_status},',
                "            handle,",
                "        )",
                "        handle.write(\"\\n\")",
                "",
                "# <<<IMPROVE:musa_library>>>",
                "# Replace the eager fallback with whitelisted torch_musa library calls.",
                "# Keep the ModelNew interface and tensor shapes/dtypes unchanged.",
                "# <<<END_IMPROVE>>>",
                "",
                "class ModelNew(nn.Module):",
            ]
        )
        self._append_class_body(
            parts,
            info,
            level=1,
            forward_intro=[
                "# Baseline fallback keeps the official PyTorch forward path.",
                "# REQUIRED B-tier submission: replace this baseline fallback with ONE fused library call",
                "# (for example torch.nn.functional.scaled_dot_product_attention for attention tasks), then",
                "# replace the next placeholder comment with the real trace call:",
                "# PLACEHOLDER (replace this comment line): _stark_dispatch_trace('<selected_path>')",
            ],
            include_reference_helpers=True,
        )
        return "\n".join(parts).rstrip() + "\n"

    @staticmethod
    def _ensure_musa_imports(
        imports: str,
        tier: str | None = None,
        library_policy: dict[str, Any] | None = None,
    ) -> str:
        """Return the scaffold import block for one MUSA tier.

        An A-tier scaffold is the only supported device-compile path, so it
        gets ``hashlib`` (extension name) and the evaluator's neutral
        ``load_inline``; ``math`` is guaranteed for both tiers because the
        reference fallback and the guided SDPA scale use ``math.sqrt``.

        A B-tier scaffold may only import what the task's library policy
        allows.  Inheriting the reference's own imports left a
        non-whitelisted import (``hashlib`` on ``paged_kv_attention_b``)
        outside every editable anchor, which the judge's
        ``check_library_whitelist`` rejects before the submission is even
        compiled.  Stdlib plumbing such as ``argparse`` stays because the
        judge's whitelist accepts it.
        """
        lines = [line for line in imports.splitlines() if line.strip()]
        dropped = {"from torch.utils.cpp_extension import load_inline"}
        lines = [line for line in lines if line.strip() not in dropped]
        required = ["import torch_musa", "import math"]
        if str(tier or "").strip().startswith("B"):
            lines = filter_allowed_imports("\n".join(lines), library_policy).splitlines()
            # The B-tier dispatch trace needs JSON serialization and
            # environment access; both are stdlib plumbing in the judge's
            # import whitelist.
            required.extend(["import json", "import os"])
        else:
            required.extend(
                [
                    "import hashlib",
                    "from kernelbench.musa_extension import load_inline",
                ]
            )
        existing = {line.strip() for line in lines}
        for line in required:
            if line not in existing:
                lines.append(line)
        return "\n".join(lines).strip()

    def _imports_and_helpers(self, imports: str, helper_lines: list[str]) -> list[str]:
        parts: list[str] = []
        imports = imports.strip()
        if imports:
            parts.append(imports)
            parts.append("")
        parts.append("# <<<IMPROVE:helpers>>>")
        parts.extend(helper_lines)
        parts.append("# <<<END_IMPROVE>>>")
        parts.append("")
        return parts

    def _append_class_body(
        self,
        parts: list[str],
        info: ProblemInfo,
        level: int,
        forward_intro: list[str],
        include_reference_helpers: bool = False,
    ) -> None:
        if info.class_preamble:
            for line in info.class_preamble.splitlines():
                parts.append(f"    {line}" if line else "")
        if include_reference_helpers and info.helper_methods:
            # Frozen helper methods belong to the class body, outside every
            # IMPROVE region: anchored edits may not delete them.
            for line in info.helper_methods.splitlines():
                parts.append(f"    {line}" if line else "")
            parts.append("")
        parts.extend([
            f"    def {info.init_signature}:",
            "        super().__init__()",
            "        # <<<IMPROVE:init_body>>>",
        ])
        if info.init_body:
            for line in info.init_body.splitlines():
                parts.append(f"        {line}" if line else "")
        parts.extend(["        # <<<END_IMPROVE>>>", "", f"    def {info.forward_signature}:"])
        if info.forward_steps:
            for index, step in enumerate(info.forward_steps, start=1):
                parts.append(f"        # <<<IMPROVE:forward_stmt_{index}>>>")
                if index == 1:
                    for intro in forward_intro:
                        parts.append(f"        {intro}")
                if step:
                    for line in step.splitlines():
                        parts.append(f"        {line}" if line else "")
                parts.append("        # <<<END_IMPROVE>>>")
        else:
            parts.append("        # <<<IMPROVE:forward_body>>>")
            for intro in forward_intro:
                parts.append(f"        {intro}")
            if info.forward_body:
                for line in info.forward_body.splitlines():
                    parts.append(f"        {line}" if line else "")
            parts.append("        # <<<END_IMPROVE>>>")
        parts.append("")

    @staticmethod
    def _ensure_cuda_imports(imports: str) -> str:
        lines = [line for line in imports.splitlines() if line.strip()]
        required = ["import hashlib", "from torch.utils.cpp_extension import load_inline"]
        existing = {line.strip() for line in lines}
        for line in required:
            if line not in existing:
                lines.append(line)
        return "\n".join(lines)

    @staticmethod
    def _find_class(module: ast.Module, class_name: str, path: Path) -> ast.ClassDef:
        for node in module.body:
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                return node
        raise KernelBenchLoadError(f"Class '{class_name}' was not found in {path}")

    @staticmethod
    def _find_function(module: ast.Module, function_name: str, path: Path) -> ast.FunctionDef | ast.AsyncFunctionDef:
        for node in module.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function_name:
                return node
        raise KernelBenchLoadError(f"Function '{function_name}' was not found in {path}")

    @staticmethod
    def _find_method(class_node: ast.ClassDef, method_name: str, path: Path) -> ast.FunctionDef | ast.AsyncFunctionDef:
        for node in class_node.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == method_name:
                return node
        raise KernelBenchLoadError(f"Method 'Model.{method_name}' was not found in {path}")

    @staticmethod
    def _extract_imports(source: str, module: ast.Module) -> str:
        segments = []
        for node in module.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                segments.append(ast.get_source_segment(source, node) or "")
        return "\n".join(segment for segment in segments if segment)

    @staticmethod
    def _extract_class_preamble(source: str, class_node: ast.ClassDef) -> str:
        segments = []
        for node in class_node.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            # padded=True keeps a multi-line statement's first line at its real
            # column; otherwise the first line loses its indent while continuation
            # lines keep theirs and dedent() can no longer repair the block.
            segment = ast.get_source_segment(source, node, padded=True)
            if segment:
                segments.append(textwrap.dedent(segment))
        return "\n".join(segments).strip("\n")

    @staticmethod
    def _extract_helper_methods(source: str, class_node: ast.ClassDef) -> str:
        """Reference ``Model`` methods other than ``__init__``/``forward``.

        A task package's reference class may call a private helper (the SDPA
        reference's ``_attention_mask``); dropping it would make the scaffold's
        fallback forward fail at runtime before the model can add its library
        path.  Helpers stay in the frozen class body, outside every IMPROVE
        region, so anchored edits cannot delete them.
        """
        segments: list[str] = []
        for node in class_node.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if node.name in {"__init__", "forward"}:
                continue
            segment = ast.get_source_segment(source, node, padded=True)
            if segment:
                segments.append(textwrap.dedent(segment).rstrip("\n"))
        return "\n\n".join(segments).strip("\n")

    @staticmethod
    def _extract_signature(source: str, node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
        """Regenerate ``name(params)`` from the AST, never from the first line.

        Reading only the first source line of ``def`` truncated every multi-line
        signature, so ``_append_class_body`` wrote ``def __init__(...,:`` into
        the scaffold and no candidate could ever compile.  ``ast.unparse`` keeps
        defaults, annotations, ``*args``, ``**kwargs`` and keyword-only markers.
        """
        del source
        return f"{node.name}({ast.unparse(node.args)})"

    @staticmethod
    def _extract_body(source: str, node: ast.FunctionDef | ast.AsyncFunctionDef, drop_super_init: bool) -> str:
        lines = []
        for statement in node.body:
            if drop_super_init and KernelBenchLoader._is_super_init(statement):
                continue
            segment = ast.get_source_segment(source, statement, padded=True)
            if segment:
                lines.append(textwrap.dedent(segment))
        return "\n".join(lines).strip("\n")

    @staticmethod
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

    @staticmethod
    def _extract_forward_steps(source: str, forward_node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
        steps = []
        for statement in forward_node.body:
            # padded=True is required for multi-line statements (if/elif, for,
            # with): it pads the first line to its real column so dedent() can
            # strip the common indent.  Without it the first line starts at
            # column 0 while continuation lines keep theirs, and the scaffold's
            # fixed +8 space prefix produces an invalid block.
            segment = ast.get_source_segment(source, statement, padded=True)
            if segment:
                steps.append(textwrap.dedent(segment).strip("\n"))
        return steps

    @staticmethod
    def _extract_grounded_regions(source_code: str) -> list[GroundedRegion]:
        """Describe the scaffold's editable regions from the shared anchor scan."""
        scan = scan_anchor_regions(source_code)
        if scan.errors:
            raise KernelBenchLoadError(
                "Generated scaffold has malformed IMPROVE anchors: " + "; ".join(scan.errors)
            )
        regions: list[GroundedRegion] = []
        for region in scan.regions:
            start_line = source_code.count("\n", 0, region.begin_start) + 1
            end_line = source_code.count("\n", 0, region.end) + 1
            excerpt = textwrap.dedent(source_code[region.body_start:region.body_end]).strip("\n")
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

    @staticmethod
    def _validate_scaffold(source_code: str, problem_path: Path) -> None:
        try:
            compile(source_code, "<musa-scaffold>", "exec")
        except SyntaxError as exc:
            raise KernelBenchLoadError(
                f"Generated MUSA scaffold for {problem_path} is not valid Python at "
                f"line {exc.lineno}: {exc.msg}; the loader template must be fixed, "
                "not the model output."
            ) from exc

    @staticmethod
    def _task_name(level: int, problem_id: int, path: Path) -> str:
        slug = re.sub(r"[^a-z0-9]+", "_", path.stem.lower()).strip("_")
        return f"kernelbench_l{level}_{problem_id}_{slug}"

    @staticmethod
    def _tags(level: int, backend: str, path: Path) -> list[str]:
        stem = path.stem.lower()
        tags = ["kernelbench", "official", "gpu", backend, f"level{level}"]
        for token in ("matmul", "conv", "pool", "norm", "reduction", "attention", "loss", "activation"):
            if token in stem:
                tags.append(token)
        return tags


@dataclass(slots=True)
class MusaTaskPackage:
    """Public, already-inspected MUSA operator task package."""

    task_dir: Path
    task_id: str
    tier: str
    family: str | None
    task_json: dict[str, Any]
    public_cases: list[dict[str, Any]]
    problem_path: Path
    problem_source: str
    precision: str | None
    contract: MusaTaskContract


class MusaTaskLoadError(KernelBenchLoadError):
    """Raised when a MUSA task package is missing, malformed, or private."""


class MusaTaskLoader(KernelBenchLoader):
    """Load a MUSA operator task package without importing the reference repo.

    The package layout is the MUSA project's KernelBench-shaped contract::

        <task_dir>/task.json
        <task_dir>/problem.py
        <task_dir>/public_cases.json   (optional for the loader)

    ``task.json`` declares the tier (``A_kernel`` or ``B_library``); the
    scaffold therefore keeps the same A/B split as the evaluation contract.
    Private/hidden paths are rejected so the generation loop can never read
    maintainer-only assets.
    """

    def load_task_package(
        self,
        task_dir: str | Path,
        backend: str = "musa",
        semantics_enabled: bool = True,
        semantics_mode: str = "rule",
        semantics_max_anchor_hints: int = 6,
    ) -> TaskSpec:
        if not is_musa_backend(backend):
            raise MusaTaskLoadError(
                f"MusaTaskLoader only supports backend='musa', got backend={backend!r}."
            )
        package = self.inspect_task_package(task_dir)
        info = self._inspect_problem(package.problem_path)
        scaffold = self._build_musa_scaffold(
            info,
            level=None,
            problem_id=None,
            tier=package.tier,
            contract=package.contract,
        )
        grounded_regions = self._extract_grounded_regions(scaffold)
        semantic_profile = self._build_semantic_profile(
            info,
            grounded_regions,
            backend=backend,
            enabled=semantics_enabled,
            mode=semantics_mode,
            max_anchor_hints=semantics_max_anchor_hints,
        )
        tags = ["musa", "musa_eval", package.tier.lower(), backend]
        if package.family:
            tags.append(re.sub(r"[^a-z0-9_]+", "_", package.family.lower()).strip("_"))
        return TaskSpec(
            name=package.task_id,
            description=(
                f"MUSA operator task {package.task_id} ({package.tier}, "
                f"family={package.family or 'unknown'}): {package.task_json.get('name') or package.task_id}"
            ),
            source_code=scaffold,
            reference_code=package.problem_source,
            function_name="ModelNew",
            reference_function_name="Model",
            test_cases=[],
            benchmark_cases=[],
            tags=[tag for tag in tags if tag],
            strategy_catalog=[],
            source_origin=str(package.problem_path),
            benchmark_family="musa_eval",
            entry_kind="model_class",
            level=None,
            problem_id=None,
            backend=backend,
            source_root=str(package.task_dir),
            grounded_regions=grounded_regions,
            semantic_profile=semantic_profile,
            musa_contract=package.contract,
        )

    def inspect_task_package(self, task_dir: str | Path) -> MusaTaskPackage:
        root = Path(task_dir).expanduser().resolve()
        lowered_parts = {part.lower() for part in root.parts}
        if lowered_parts & _MUSA_PRIVATE_PATH_PARTS:
            raise MusaTaskLoadError(
                f"Refusing to load a private MUSA asset into the generation loop: {root}"
            )
        if not root.is_dir():
            raise MusaTaskLoadError(f"MUSA task package does not exist: {root}")
        missing = [name for name in MUSA_TASK_REQUIRED_FILES if not (root / name).is_file()]
        if missing:
            raise MusaTaskLoadError(
                f"MUSA task package {root} is missing required file(s): {', '.join(missing)}"
            )
        task_json = self._read_json(root / "task.json")
        if not isinstance(task_json, dict):
            raise MusaTaskLoadError(f"{root / 'task.json'} must contain a JSON object")
        tier = str(task_json.get("tier") or "")
        if tier not in MUSA_TASK_TIERS:
            raise MusaTaskLoadError(
                f"MUSA task package {root} has unsupported tier {tier!r}; "
                f"expected one of {', '.join(MUSA_TASK_TIERS)}"
            )
        problem_path = (root / str(task_json.get("problem_file") or "problem.py")).resolve()
        if not problem_path.is_relative_to(root) or not problem_path.is_file():
            raise MusaTaskLoadError(
                f"MUSA task package {root} points at an invalid problem_file: {problem_path}"
            )
        public_cases_payload = self._read_json(root / "public_cases.json") if (root / "public_cases.json").is_file() else {}
        cases = public_cases_payload.get("cases") if isinstance(public_cases_payload, dict) else []
        public_cases = [case for case in cases or [] if isinstance(case, dict)]
        try:
            contract = MusaTaskContract.from_task_package(root, task_json, public_cases)
        except MusaContractError as exc:
            raise MusaTaskLoadError(str(exc)) from exc
        return MusaTaskPackage(
            task_dir=root,
            task_id=str(task_json.get("id") or root.name),
            tier=tier,
            family=(str(task_json["family"]) if task_json.get("family") else None),
            task_json=task_json,
            public_cases=public_cases,
            problem_path=problem_path,
            problem_source=problem_path.read_text(encoding="utf-8"),
            precision=contract.precision,
            contract=contract,
        )

    @staticmethod
    def _read_json(path: Path) -> Any:
        try:
            # utf-8-sig keeps manifests readable after Windows editing.
            return json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            raise MusaTaskLoadError(f"Could not read {path}: {exc}") from exc


def _region_role(anchor_name: str) -> str:
    if (
        anchor_name == "helpers"
        or anchor_name == "musa_library"
        or anchor_name.endswith("_kernel")
        or anchor_name.startswith(("cuda_", "musa_"))
    ):
        return "helper"
    if anchor_name == "init_body":
        return "init"
    if anchor_name == "forward_body" or anchor_name.startswith("forward_stmt_"):
        return "forward"
    return "unknown"
