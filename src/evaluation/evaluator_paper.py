from __future__ import annotations

"""KernelBench evaluator aligned with the official open-source helpers."""

import ast
import inspect
import multiprocessing
import os
import sys
from pathlib import Path
from typing import Any, Callable

from ..backends import (
    is_musa_backend,
    is_supported_kernelbench_backend,
    normalize_backend,
    supported_kernelbench_backends_text,
)
from ..models import EvaluationResult, StarkConfig, TaskSpec
from . import musa_runtime
from .base import PRIMARY_REFERENCE, REFERENCE_MODES, Evaluator, _build_speedups, _failure_result, _require_torch, _success_result


def _load_official_kernelbench_symbols(task: TaskSpec | None = None) -> tuple[Callable[..., Any], Callable[..., Any]]:
    expected_root = musa_runtime.configured_evaluation_repo_root()
    if expected_root is None:
        try:
            return _import_official_symbols()
        except ModuleNotFoundError:
            _ensure_kernelbench_on_sys_path(task)
            return _import_official_symbols()
    # ``run-musa`` resolved one evaluation repo and exported it: the symbols
    # must come from that checkout, not from an installed CPU/CUDA package.
    _ensure_kernelbench_on_sys_path(task)
    import kernelbench

    musa_runtime.require_import_from_root(kernelbench, expected_root)
    return _import_official_symbols()


def _import_official_symbols() -> tuple[Callable[..., Any], Callable[..., Any]]:
    from kernelbench.eval import eval_kernel_against_ref
    from kernelbench.timing import measure_ref_program_time

    return eval_kernel_against_ref, measure_ref_program_time


def _ensure_kernelbench_on_sys_path(task: TaskSpec | None = None) -> None:
    # ``sys.path.insert(0, ...)`` in reverse keeps the first candidate first,
    # so the exported evaluation repo wins over task-local directories.
    for candidate in reversed(musa_runtime.source_root_candidates(task)):
        candidate_str = str(candidate)
        if candidate.exists() and candidate_str not in sys.path:
            sys.path.insert(0, candidate_str)


_B_TIER_TRACE_NAME = "_stark_dispatch_trace"
_B_TIER_TRACE_PATH_KEYS = ("selected_path", "path")


def _trace_path_choices(node: ast.AST) -> set[str] | None:
    """Literal path values an argument may take, or None when unknown.

    A conditional expression with a constant test only reaches one branch
    (``'custom_fallback' if False else 'fused_library'`` records
    ``'fused_library'``): the dead branch must not contribute literals.  With an
    unknown test both branches remain possible, so their literals are merged
    and an unexpected literal is still a valid early rejection.  Anything else
    (a variable, a call, an attribute) is ``None``: the value cannot be proven
    statically and must not be guessed.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return {node.value}
    if isinstance(node, ast.IfExp):
        truth = _constant_truth(node.test)
        if truth is True:
            return _trace_path_choices(node.body)
        if truth is False:
            return _trace_path_choices(node.orelse)
        choices: set[str] = set()
        for branch in (node.body, node.orelse):
            found = _trace_path_choices(branch)
            if found:
                choices |= found
        return choices or None
    return None


def _trace_call_argument(call: ast.Call) -> ast.AST | None:
    if call.args:
        return call.args[0]
    for keyword in call.keywords:
        if keyword.arg in _B_TIER_TRACE_PATH_KEYS:
            return keyword.value
    return None


def _is_trace_call(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return node.id == _B_TIER_TRACE_NAME
    if isinstance(node, ast.Attribute):
        return node.attr == _B_TIER_TRACE_NAME
    return False


def _constant_truth(node: ast.AST) -> bool | None:
    if isinstance(node, ast.Constant):
        try:
            return bool(node.value)
        except Exception:  # noqa: BLE001 - an exotic constant is simply unknown
            return None
    return None


class _ForwardTraceCollector(ast.NodeVisitor):
    """Collect direct ``_stark_dispatch_trace`` calls inside one ``forward`` body.

    Comments and strings are not statements; nested functions, classes and
    lambdas do not run at the call site; and constant-false branches
    (``if False:``, ``while False:``) are dead code.  Calls whose path value the
    AST cannot resolve are kept as "unknown" and never turned into a rejection.
    """

    def __init__(self) -> None:
        self.calls: list[set[str] | None] = []

    def collect(self, body: list[ast.stmt]) -> list[set[str] | None]:
        self._visit_body(body)
        return self.calls

    def _visit_body(self, body: list[ast.stmt]) -> None:
        for statement in body:
            self.visit(statement)

    def visit_Call(self, node: ast.Call) -> None:
        if not _is_trace_call(node.func):
            self.generic_visit(node)
            return
        argument = _trace_call_argument(node)
        if argument is None:
            return
        self.calls.append(_trace_path_choices(argument))

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        return

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        return

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        return

    def visit_Lambda(self, node: ast.Lambda) -> None:
        return

    def visit_If(self, node: ast.If) -> None:
        truth = _constant_truth(node.test)
        if truth is True:
            self._visit_body(node.body)
        elif truth is False:
            self._visit_body(node.orelse)
        else:
            self._visit_body(node.body)
            self._visit_body(node.orelse)

    def visit_While(self, node: ast.While) -> None:
        truth = _constant_truth(node.test)
        if truth is False:
            self._visit_body(node.orelse)
        else:
            self.generic_visit(node)


def _model_new_forward(tree: ast.AST) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "ModelNew":
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == "forward":
                    return item
    return None


def _musa_b_tier_trace_error(task: TaskSpec, code: str, backend: str) -> str | None:
    """Reject B-tier MUSA candidates that never record a real dispatch-trace path.

    The official judge grades B-tier candidates on the dispatch-trace record, but
    the search-time evaluator used to accept a candidate that compiled and was
    numerically correct.  The model therefore never saw the missing-trace error
    and never entered the debug loop.  This static gate makes the contract
    fail-fast so the debug agent can repair the candidate inside the same run.

    The check is an AST walk, not a text scan: only a direct
    ``_stark_dispatch_trace(...)`` call inside ``ModelNew.forward`` that is not
    in a constant-false branch counts.  Literal paths outside the task's
    ``public_cases.json`` expectations are rejected early; a variable path
    cannot be proven statically and is deferred to the official judge.  This is
    a search-time fail-fast hint, never B-tier pass evidence.
    """
    if not is_musa_backend(backend):
        return None
    tags = {str(tag).lower() for tag in (getattr(task, "tags", []) or [])}
    if "b_library" not in tags:
        return None
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        # The compile stage owns syntax errors; an unparsable candidate cannot
        # be judged by this gate and must not be rejected on a guess.
        return None
    forward = _model_new_forward(tree)
    if forward is None:
        return None
    calls = _ForwardTraceCollector().collect(forward.body)
    contract = getattr(task, "musa_contract", None)
    expected = tuple(getattr(contract, "expected_paths", ()) or ())
    if not calls:
        expected_hint = (
            f" The public cases of this task expect selected_path {sorted(expected)}." if expected else ""
        )
        return (
            "static_audit_errors: b_tier_dispatch_trace_missing: forward must contain a real "
            "(not commented) call _stark_dispatch_trace('<path>') with one of fused_library / "
            "library_composition / custom_fallback; the public B-tier cases here expect fused_library. "
            "Replace the scaffold PLACEHOLDER comment with that call inside forward." + expected_hint
        )
    recorded: set[str] = set()
    for choices in calls:
        if choices:
            recorded |= choices
    if expected and recorded:
        unexpected = sorted(recorded - set(expected))
        if unexpected:
            return (
                "static_audit_errors: b_tier_dispatch_trace_path_mismatch: candidate records "
                f"selected_path {unexpected} but the task package's public cases expect "
                f"{sorted(expected)}. Each forward must record exactly the expected path for these "
                "cases; the official judge compares the recorded path per case. Do not record a "
                "fallback path the judge will reject: a single whitelisted library call (torch.bmm, "
                "torch.nn.functional.scaled_dot_product_attention, ...) is fused_library, and do not "
                "probe private torch APIs (e.g. torch._grouped_mm does not exist on this stack) when "
                "deciding the label."
            )
    return None


def _selected_reference_modes(config: StarkConfig) -> list[str]:
    raw_modes = list(getattr(config, "reference_modes", []) or [PRIMARY_REFERENCE])
    filtered = [mode for mode in REFERENCE_MODES if mode in raw_modes]
    return filtered or [PRIMARY_REFERENCE]


class KernelBenchPaperEvaluator(Evaluator):
    """Evaluate one candidate with the official KernelBench correctness and timing path."""

    def evaluate(self, task: TaskSpec, code: str, config: StarkConfig) -> EvaluationResult:
        # A bad generated kernel can leave CUDA's context in a sticky illegal-access
        # state.  Evaluate every root/candidate in a fresh spawned process so one
        # candidate cannot invalidate the remaining search or later benchmark tasks.
        if os.environ.get("STARK_PAPER_EVAL_ISOLATION", "1").strip().lower() not in {"0", "false", "no"}:
            return _evaluate_isolated(task, code, config)
        return self._evaluate_in_process(task, code, config)

    def _evaluate_in_process(self, task: TaskSpec, code: str, config: StarkConfig) -> EvaluationResult:
        if task.entry_kind != "model_class":
            return _failure_result(
                "compile",
                "compile_error",
                f"KernelBenchPaperEvaluator only supports model_class tasks, got entry_kind={task.entry_kind}",
            )
        backend = normalize_backend(task.backend or "triton")
        if not is_supported_kernelbench_backend(backend):
            return _failure_result(
                "compile",
                "compile_error",
                f"KernelBenchPaperEvaluator only supports {supported_kernelbench_backends_text()} backends, got backend={backend}",
            )

        trace_error = _musa_b_tier_trace_error(task, code, backend)
        if trace_error:
            return _failure_result("compile", "static_audit_error", trace_error)

        torch = _require_torch()
        environment_logs: list[str] = []
        if is_musa_backend(backend):
            # Never use torch.cuda.is_available() here: on torch_musa + torchada
            # it is deliberately not patched and returns False on a healthy
            # MUSA device (see the evaluation repo's src/kernelbench/gpu.py).
            _ensure_kernelbench_on_sys_path(task)
            try:
                environment = musa_runtime.probe_musa_environment(config.device)
            except musa_runtime.MusaEnvironmentError as exc:
                result = _failure_result(
                    "runtime",
                    "musa_environment_error",
                    f"musa_environment_error: {exc}",
                    "musa_environment=unresolved",
                )
                # No code was compiled and no device was proven to be MUSA:
                # do not let a downstream consumer read this as "compiled".
                result.compile_ok = False
                return result
            environment_logs = musa_runtime.snapshot_logs(environment)
            device = environment.device
        else:
            if not torch.cuda.is_available():
                return _failure_result("runtime", "runtime_error", "runtime_error[cuda]: CUDA is not available")
            requested_device = config.device or f"cuda:{torch.cuda.current_device()}"
            device = torch.device(requested_device)

        try:
            eval_kernel_against_ref, measure_ref_program_time = _load_official_kernelbench_symbols(task)
        except Exception as exc:
            return _failure_result(
                "compile",
                "paper_evaluator_import_error",
                f"paper_evaluator_import_error: {exc}",
                *environment_logs,
            )

        static_audit = _static_audit_enabled(config, backend)
        eval_precision, audit_precision = _precision_settings(torch, backend, task, config)
        eval_kwargs: dict[str, Any] = {
            "original_model_src": task.reference_code,
            "custom_model_src": code,
            "seed_num": config.seed,
            "num_correct_trials": config.num_correct_trials,
            "num_perf_trials": config.num_perf_trials,
            "measure_performance": True,
            "timing_method": config.timing_method,
            "verbose": config.verbose,
            "device": device,
            "backend": backend,
            "precision": eval_precision,
            "check_for_excessive_speedup": False,
        }
        tolerance = _tolerance_settings(task, config)
        if tolerance is not None:
            eval_kwargs["tolerance"] = tolerance
        if static_audit and task.musa_contract is not None:
            audit_ok, audit_errors, audit_warnings = _musa_static_audit(task, code)
            if audit_warnings:
                environment_logs.append(f"static_audit_warnings={audit_warnings}")
            if not audit_ok:
                return _failure_result(
                    "compile",
                    "static_audit_error",
                    f"static_audit_errors={audit_errors}",
                    *environment_logs,
                )
            environment_logs.append(f"static_audit=passed({audit_precision})")
        elif static_audit:
            # A plain KernelBench level task has no task package contract; only
            # the evaluator's own flag is available for it.
            if _accepts_keyword(eval_kernel_against_ref, "static_check"):
                eval_kwargs["static_check"] = True
                environment_logs.append("static_audit=requested")
            else:
                environment_logs.append("static_audit=unsupported_by_kernelbench")
        try:
            official_result = eval_kernel_against_ref(**eval_kwargs)
        except Exception as exc:
            failure_stage, failure_type = _paper_exception_stage(torch, exc, backend=backend)
            return _failure_result(
                failure_stage,
                failure_type,
                f"paper_eval_error: {exc}",
                *environment_logs,
            )

        if official_result is None:
            return _failure_result(
                "compile",
                "paper_eval_retryable_compile_error",
                "paper_eval returned None; official KernelBench treats this as a retryable compile/load failure.",
                *environment_logs,
            )

        metadata = dict(getattr(official_result, "metadata", {}) or {})
        if not bool(getattr(official_result, "compiled", False)):
            if metadata.get("static_audit_errors"):
                return _failure_result(
                    "compile", "static_audit_error", *environment_logs, *_metadata_logs(metadata)
                )
            failure_type = str(metadata.get("compilation_error_name") or "compile_error")
            return _failure_result(
                "compile", failure_type, *environment_logs, *_metadata_logs(metadata)
            )

        if not bool(getattr(official_result, "correctness", False)):
            failure_stage, failure_type = _paper_failure_from_metadata(metadata, backend=backend)
            return _failure_result(
                failure_stage, failure_type, *environment_logs, *_metadata_logs(metadata)
            )

        candidate_runtime = _seconds_from_milliseconds(getattr(official_result, "runtime", None))
        if candidate_runtime is None:
            logs = [*environment_logs, *_metadata_logs(metadata)]
            logs.append("paper_eval_missing_runtime=true")
            return _failure_result("runtime", "runtime_error", *logs)

        eager_fallback = _seconds_from_milliseconds(getattr(official_result, "ref_runtime", None))
        reference_runtimes = self._measure_reference_runtimes(
            task=task,
            config=config,
            measure_ref_program_time=measure_ref_program_time,
            device=device,
            eager_fallback=eager_fallback,
            ref_precision=audit_precision,
        )
        speedups = _build_speedups(candidate_runtime, reference_runtimes)
        primary_reference = PRIMARY_REFERENCE if PRIMARY_REFERENCE in reference_runtimes else next(iter(reference_runtimes.keys()), PRIMARY_REFERENCE)
        result = _success_result(
            candidate_runtime,
            reference_runtime=reference_runtimes.get(primary_reference),
            speedup=speedups.get(primary_reference),
            reference_runtimes=reference_runtimes,
            speedups=speedups,
            primary_reference=primary_reference,
        )
        result.logs.extend(environment_logs)
        result.logs.extend(_metadata_logs(metadata))
        return result

    def _measure_reference_runtimes(
        self,
        task: TaskSpec,
        config: StarkConfig,
        measure_ref_program_time: Callable[..., Any],
        device,
        eager_fallback: float | None,
        ref_precision: str,
    ) -> dict[str, float | None]:
        reference_runtimes: dict[str, float | None] = {}
        for mode in _selected_reference_modes(config):
            if mode == PRIMARY_REFERENCE:
                reference_runtimes[mode] = self._measure_reference_mode(
                    task,
                    config,
                    measure_ref_program_time,
                    device=device,
                    use_torch_compile=False,
                    compile_mode=None,
                    ref_precision=ref_precision,
                )
            elif mode == "torch_compile_default":
                reference_runtimes[mode] = self._measure_reference_mode(
                    task,
                    config,
                    measure_ref_program_time,
                    device=device,
                    use_torch_compile=True,
                    compile_mode="default",
                    ref_precision=ref_precision,
                )
            elif mode == "torch_compile_max_autotune":
                reference_runtimes[mode] = self._measure_reference_mode(
                    task,
                    config,
                    measure_ref_program_time,
                    device=device,
                    use_torch_compile=True,
                    compile_mode="max-autotune",
                    ref_precision=ref_precision,
                )
        if PRIMARY_REFERENCE in reference_runtimes and reference_runtimes[PRIMARY_REFERENCE] is None:
            reference_runtimes[PRIMARY_REFERENCE] = eager_fallback
        return reference_runtimes

    @staticmethod
    def _measure_reference_mode(
        task: TaskSpec,
        config: StarkConfig,
        measure_ref_program_time: Callable[..., Any],
        device,
        use_torch_compile: bool,
        compile_mode: str | None,
        ref_precision: str,
    ) -> float | None:
        try:
            stats = measure_ref_program_time(
                ref_arch_name=task.name,
                ref_arch_src=task.reference_code,
                num_warmup=config.paper_num_warmup,
                num_trials=config.num_perf_trials,
                discard_first=config.paper_discard_first,
                timing_method=config.timing_method,
                use_torch_compile=use_torch_compile,
                torch_compile_options=compile_mode or "default",
                device=device,
                verbose=config.verbose,
                precision=ref_precision,
            )
        except Exception:
            return None
        if not isinstance(stats, dict):
            return None
        return _seconds_from_milliseconds(stats.get("mean"))


def _static_audit_enabled(config: StarkConfig, backend: str) -> bool:
    configured = getattr(config, "kernelbench_static_check", None)
    if configured is not None:
        return bool(configured)
    # Backend default: MUSA runs the tier-aware static audit before compiling;
    # every other backend keeps the historical behavior.
    return is_musa_backend(backend)


def _accepts_keyword(function: Callable[..., Any], keyword: str) -> bool:
    try:
        return keyword in inspect.signature(function).parameters
    except (TypeError, ValueError):
        return False


_PRECISION_DTYPES = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}


def _precision_settings(torch, backend: str, task: TaskSpec, config: StarkConfig) -> tuple[Any, str]:
    """Grade at the dtype the task package declares.

    ``eval_kernel_against_ref`` casts both models to one ``precision``; the
    judge instead runs every public case at that case's dtype.  A bf16 task
    graded at fp32 against a 1e-4 tolerance fails on output that is numerically
    correct for bf16 (observed: max_difference 7.67e-4 on
    ``attn_sdpa_backward_dynamic_b``), so the dtype comes from
    ``tensor_contract.input_dtypes`` and only an explicit config value overrides
    it.
    """
    name = str(getattr(config, "paper_precision", None) or "").strip().lower()
    if not name and task.musa_contract is not None:
        name = task.musa_contract.precision
    if not name:
        # A plain KernelBench level task carries no task package contract.
        return (torch.bfloat16, "bf16") if backend in {"tilelang", "cute"} else (torch.float32, "fp32")
    dtype_name = _PRECISION_DTYPES.get(name)
    if dtype_name is None:
        raise ValueError(
            f"Unsupported paper_precision={name!r}; expected one of {sorted(_PRECISION_DTYPES)}"
        )
    return getattr(torch, dtype_name), name


def _tolerance_settings(task: TaskSpec, config: StarkConfig) -> dict[str, float] | float | None:
    """The declared tolerance for the graded dtype; config overrides it."""
    override = getattr(config, "paper_tolerance", None)
    if override is not None:
        return override
    return task.musa_contract.tolerance() if task.musa_contract is not None else None


def _load_static_checker():
    """The evaluation repo's tier-aware source audit (standard library only)."""
    from kernelbench import kernel_static_checker

    return kernel_static_checker


def _musa_static_audit(task: TaskSpec, code: str) -> tuple[bool, list[str], list[str]]:
    """Run the audit the judge runs, with the judge's own parameters.

    The official evaluator calls ``static_audit_kernel`` with the task's tier,
    library policy, backend, precision, frozen list and ``kernel_scope``
    (``run_task.py`` ``run_static_audit``).  ``eval_kernel_against_ref``'s
    ``static_check`` flag has none of those parameters: it infers the tier from
    the reference source and leaves the whole-problem entry-point checks at
    their permissive default.  That mismatch is why the internal audit called a
    ``torch.tanh`` epilogue candidate correct while the judge rejected it.
    """
    contract = task.musa_contract
    if contract is None:
        raise ValueError(
            "MUSA static audit needs the task package contract; "
            f"task {task.name!r} has none"
        )
    return _load_static_checker().static_audit_kernel(
        code,
        tier=contract.tier,
        library_policy=contract.library_policy,
        backend=task.backend or "musa",
        precision=contract.precision,
        frozen_paths=list(contract.frozen_paths),
        kernel_scope=contract.kernel_scope,
    )


def _is_out_of_memory(torch, exc: Exception, backend: str) -> bool:
    oom_type = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
    if oom_type is not None and isinstance(exc, oom_type):
        return True
    if is_musa_backend(backend):
        musa_type = getattr(getattr(torch, "musa", None), "OutOfMemoryError", None)
        if musa_type is not None and isinstance(exc, musa_type):
            return True
    return "out of memory" in str(exc).lower()


def _paper_exception_stage(torch, exc: Exception, backend: str = "cuda") -> tuple[str, str]:
    message = str(exc).lower()
    error_name = exc.__class__.__name__.lower()
    if _is_out_of_memory(torch, exc, backend):
        return "runtime", ("musa_out_of_memory" if is_musa_backend(backend) else "cuda_out_of_memory")
    if _looks_like_compile_failure(message):
        return "compile", ("musa_compile_error" if is_musa_backend(backend) else "cuda_compile_error")
    runtime_markers = (
        "cuda error:",
        "cuda kernel launch",
        "musa error:",
        "musa kernel launch",
        "device-side",
        "illegal memory access",
        "misaligned address",
        "invalid configuration argument",
    )
    if any(marker in message for marker in runtime_markers):
        return "runtime", error_name or "runtime_error"
    if isinstance(exc, (SyntaxError, ImportError, ModuleNotFoundError)):
        return "compile", error_name or "compile_error"
    return "compile", error_name or "paper_eval_error"


def _paper_failure_from_metadata(metadata: dict[str, Any], backend: str = "cuda") -> tuple[str, str]:
    if metadata.get("static_audit_errors"):
        return "compile", "static_audit_error"
    # KernelBench imports ModelNew before its load_inline extension is built.
    # A lazy nvcc/ninja failure therefore arrives under runtime_error metadata
    # even though the candidate never produced an executable CUDA kernel.
    diagnostic = "\n".join(
        str(metadata.get(key) or "")
        for key in (
            "compilation_error_name",
            "compilation_error",
            "runtime_error_name",
            "runtime_error",
            "runtime_error_traceback",
        )
    ).lower()
    if _looks_like_compile_failure(diagnostic):
        return "compile", ("musa_compile_error" if is_musa_backend(backend) else "cuda_compile_error")
    if metadata.get("runtime_error") is not None or metadata.get("runtime_error_name") is not None:
        return "runtime", str(metadata.get("runtime_error_name") or "runtime_error")
    if metadata.get("correctness_issue") is not None or metadata.get("correctness_issue_name") is not None:
        return "correctness", str(metadata.get("correctness_issue_name") or "correctness_error")
    if metadata.get("compilation_error") is not None or metadata.get("compilation_error_name") is not None:
        return "compile", str(metadata.get("compilation_error_name") or "compile_error")
    return "correctness", "correctness_error"


def _looks_like_compile_failure(message: str) -> bool:
    compile_markers = (
        "error building extension",
        "ninja: build stopped",
        "nvcc fatal",
        "ptxas error",
        "compilation error",
        "failed: cuda.cuda.o",
        "musa extension build failed",
        "mcc fatal",
        "musa_extension",
        "fatal error: musa",
    )
    return any(marker in message for marker in compile_markers)


def _metadata_logs(metadata: dict[str, Any]) -> list[str]:
    ordered_keys = [
        "tier",
        "hardware",
        "device",
        "static_audit_errors",
        "static_audit_warnings",
        "compilation_error_name",
        "compilation_error",
        "runtime_error_name",
        "runtime_error",
        "correctness_issue_name",
        "correctness_issue",
        "max_difference",
        "avg_difference",
        "excessive_speedup",
        "error_during_performance",
    ]
    logs: list[str] = []
    for key in ordered_keys:
        if key in metadata and metadata[key] is not None:
            logs.append(f"{key}={metadata[key]}")
    traceback_value = metadata.get("runtime_error_traceback")
    if traceback_value:
        last_line = str(traceback_value).strip().splitlines()[-1]
        logs.append(f"runtime_error_traceback={last_line}")
    return logs


def _seconds_from_milliseconds(value: Any) -> float | None:
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if value <= 0:
        return None
    return value / 1000.0


def _paper_eval_worker(connection, task: TaskSpec, code: str, config: StarkConfig) -> None:
    try:
        result = KernelBenchPaperEvaluator()._evaluate_in_process(task, code, config)
        connection.send(("ok", result))
    except BaseException as exc:
        connection.send(("error", f"{exc.__class__.__name__}: {exc}"))
    finally:
        connection.close()


def _paper_eval_timeout_seconds(config: StarkConfig) -> int:
    configured = int(getattr(config, "paper_eval_timeout_seconds", 900))
    override = os.environ.get("STARK_PAPER_EVAL_TIMEOUT_SECONDS")
    return max(60, int(override) if override is not None else configured)


def _evaluate_isolated(task: TaskSpec, code: str, config: StarkConfig) -> EvaluationResult:
    context = multiprocessing.get_context("spawn")
    receive_connection, send_connection = context.Pipe(duplex=False)
    process = context.Process(
        target=_paper_eval_worker,
        args=(send_connection, task, code, config),
        daemon=False,
    )
    process.start()
    send_connection.close()
    timeout_seconds = _paper_eval_timeout_seconds(config)
    try:
        if receive_connection.poll(timeout_seconds):
            status, payload = receive_connection.recv()
            process.join(timeout=10)
            if status == "ok" and isinstance(payload, EvaluationResult):
                return payload
            return _failure_result("runtime", "isolated_evaluator_error", f"isolated_evaluator_error: {payload}")
        process.terminate()
        process.join(timeout=10)
        return _failure_result(
            "runtime",
            "isolated_evaluator_timeout",
            f"isolated_evaluator_timeout: exceeded {timeout_seconds}s",
        )
    except (EOFError, OSError) as exc:
        process.join(timeout=10)
        return _failure_result(
            "runtime",
            "isolated_evaluator_crash",
            f"isolated_evaluator_crash: exitcode={process.exitcode}; {exc}",
        )
    finally:
        receive_connection.close()
        if process.is_alive():
            process.terminate()
            process.join(timeout=10)
