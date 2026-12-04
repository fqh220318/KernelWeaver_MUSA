"""Fail-closed adapter for the colleague KB-MUSA official judge.

KW-KBM-01 binds one explicit KernelBench-MUSA checkout to its external
reference-audit manifest; KW-KBM-02 builds a candidate ``TaskSpec`` from that
inventory.  This module runs the colleague checkout's official candidate
evaluator (``scripts/evaluate_musa_candidate.py``) as an isolated subprocess,
accepts only a fresh, strictly bound ``result.json`` from that one invocation,
and maps the verdict onto KernelWeaver's :class:`~src.models.EvaluationResult`.

Contract notes:

* the adapter never imports the colleague ``kernelbench`` package, ``torch``,
  ``torch_musa`` or any device runtime;
* every invocation gets a new ``invocation-*`` output path that does not exist
  yet.  The official runner creates it, so a report left by an earlier
  invocation can never be read as this invocation's result;
* the child process runs with ``cwd=<kb_root>`` and an explicit
  ``PYTHONPATH=<kb_root>/src``; no installed legacy ``kernelbench`` package is
  allowed to win the import race;
* the official ``result.json`` identity hashes, task identity, custom-op call
  count and MUSA Event timings are re-validated against this invocation's
  inputs.  A success claim is accepted only when every field is consistent.

Evidence scope: static/cpu software contract only.  A passing fake process in
tests is not MUSA hardware evidence and says nothing about candidate
correctness or speed.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..models import EvaluationResult, TaskSpec
from .kb_musa_source import KbMusaSourceInventory, KbMusaSourceTask

__all__ = [
    "KbMusaJudgeConfig",
    "KbMusaJudgeError",
    "KbMusaJudgeResult",
    "PRIMARY_REFERENCE",
    "kb_musa_judge_to_evaluation_result",
    "run_kb_musa_judge",
]

PRIMARY_REFERENCE = "kb_musa_official_musa_event"
_RUNNER_RELATIVE = Path("scripts") / "evaluate_musa_candidate.py"
_IMPLEMENTATION_RELATIVE = Path("src") / "kernelbench" / "candidate_eval.py"
_TASK_MANIFEST_RELATIVE = Path("docs") / "task_manifest.json"
_LEVELS = (1, 2, 3)
_COMMIT_RE = re.compile(r"[0-9a-f]{40}\Z")
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_STDOUT_TAIL_CHARS = 4000
_STDERR_TAIL_CHARS = 4000
_MESSAGE_TAIL_CHARS = 2000
_GIT_TIMEOUT_SECONDS = 30.0
_INVOCATION_ATTEMPTS = 16


class KbMusaJudgeError(RuntimeError):
    """Raised when one judge invocation cannot be proven or launched."""


@dataclass(frozen=True, slots=True)
class KbMusaJudgeConfig:
    """Everything one KB-MUSA judge invocation must bind explicitly.

    ``inventory`` is the KW-KBM-01 source inventory.  The task is selected by
    either a KW-KBM-02 ``TaskSpec`` (``task``) or the exact ``level`` /
    ``problem_id`` pair; when both are given they must agree.  All paths must
    be absolute; the adapter never consults the current directory, an
    environment variable or the old 77-package configuration for them.

    ``timeout_seconds`` is the outer subprocess guard and must be at least
    ``compile_timeout_seconds + worker_timeout_seconds``; the adapter never
    silently shortens the official compile/worker limits.  The eight bounded
    trial settings are passed to the official CLI by their official names and
    are also the values a successful ``result.json.settings`` must echo back.
    Their defaults mirror the official CLI defaults so existing callers keep
    the exact official semantics.
    """

    inventory: KbMusaSourceInventory
    candidate_path: str | Path
    output_root: str | Path
    cache_root: str | Path
    python_executable: str | Path
    timeout_seconds: float
    expected_runner_sha256: str
    expected_candidate_eval_sha256: str
    task: TaskSpec | None = None
    level: int | None = None
    problem_id: int | None = None
    compile_timeout_seconds: float = 900.0
    worker_timeout_seconds: float = 300.0
    input_trials: int = 2
    warmup: int = 2
    repeats: int = 5
    max_jobs: int = 2
    seed: int = 0
    atol: float = 1e-3
    rtol: float = 1e-3
    boundary_cases: bool = False


@dataclass(frozen=True, slots=True)
class KbMusaJudgeResult:
    """Auditable outcome of exactly one official-judge invocation."""

    passed: bool
    compile_ok: bool
    failure_stage: str
    failure_type: str | None
    contract_errors: tuple[str, ...]
    official_status: str | None
    official_failure_stage: str | None
    official_failure_type: str | None
    official_failure_message: str | None

    level: int
    problem_id: int
    kb_root: Path
    kb_commit: str
    task_manifest_path: Path
    task_manifest_sha256: str
    audit_manifest_path: Path
    audit_manifest_sha256: str
    runner_path: Path
    runner_sha256: str
    candidate_eval_path: Path
    candidate_eval_sha256: str
    source_path: Path
    source_sha256: str
    candidate_path: Path
    candidate_sha256: str
    output_root: Path
    cache_root: Path
    invocation_dir: Path
    result_path: Path
    command: tuple[str, ...]
    cwd: Path
    child_pythonpath: str
    timeout_seconds: float
    compile_timeout_seconds: float
    worker_timeout_seconds: float
    requested_settings: dict[str, Any]
    official_settings: dict[str, Any] | None
    settings_verified: bool
    boundary_cases_reported: bool | None
    returncode: int | None
    timed_out: bool
    duration_seconds: float
    report_sha256: str | None
    stdout_tail: str
    stderr_tail: str
    official_result: dict[str, Any] | None
    official_runtime: dict[str, Any] | None
    reference_median_event_ms: float | None
    candidate_median_event_ms: float | None
    speedup: float | None
    custom_op_call_count: dict[str, int] | None


@dataclass(frozen=True, slots=True)
class _PreparedInvocation:
    inventory: KbMusaSourceInventory
    level: int
    problem_id: int
    task: KbMusaSourceTask
    source_path: Path
    source_sha256: str
    candidate_path: Path
    candidate_sha256: str
    output_root: Path
    cache_root: Path
    python_executable: Path
    kb_root: Path
    kb_commit: str
    task_manifest_path: Path
    task_manifest_sha256: str
    audit_manifest_path: Path
    audit_manifest_sha256: str
    runner_path: Path
    runner_sha256: str
    candidate_eval_path: Path
    candidate_eval_sha256: str
    timeout_seconds: float
    compile_timeout_seconds: float
    worker_timeout_seconds: float
    input_trials: int
    warmup: int
    repeats: int
    max_jobs: int
    seed: int
    atol: float
    rtol: float
    boundary_cases: bool


@dataclass(frozen=True, slots=True)
class _SuccessValues:
    reference_median_event_ms: float
    candidate_median_event_ms: float
    speedup: float
    custom_op_call_count: dict[str, int]


def _tail(value: str, limit: int) -> str:
    text = str(value or "")
    return text if len(text) <= limit else text[-limit:]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _candidate_sha256(path: Path) -> str:
    """Hash a candidate exactly as the official ``load_candidate`` does.

    The official loader reads UTF-8 text (universal-newline normalisation) and
    encodes it again for the static hash.  A raw-byte hash would reject a
    legitimate CRLF candidate whose official hash is computed from normalised
    text.  A candidate that is not valid UTF-8 is left for the official
    static-failure path; the raw bytes are then the only stable binding.
    """
    try:
        source = path.read_text(encoding="utf-8")
    except UnicodeError:
        return _sha256_file(path)
    except OSError as exc:
        raise KbMusaJudgeError(
            f"could not read candidate source as UTF-8: {path}: {exc}"
        ) from exc
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def _normalise_commit(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise KbMusaJudgeError(f"{label} must be a 40-character hexadecimal commit.")
    commit = value.strip().lower()
    if not _COMMIT_RE.fullmatch(commit):
        raise KbMusaJudgeError(f"{label} must be a 40-character hexadecimal commit, got {value!r}.")
    return commit


def _normalise_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise KbMusaJudgeError(f"{label} must be a 64-character hexadecimal SHA-256.")
    digest = value.strip().lower()
    if not _SHA256_RE.fullmatch(digest):
        raise KbMusaJudgeError(
            f"{label} must be a 64-character hexadecimal SHA-256, got {value!r}."
        )
    return digest


def _positive_seconds(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise KbMusaJudgeError(f"{label} must be a finite positive number of seconds.")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise KbMusaJudgeError(
            f"{label} must be a finite positive number of seconds, got {value!r}."
        )
    return number


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or type(value) is not int or value < 1:
        raise KbMusaJudgeError(f"{label} must be a positive integer, got {value!r}.")
    return value


def _nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or type(value) is not int or value < 0:
        raise KbMusaJudgeError(
            f"{label} must be a non-negative integer, got {value!r}."
        )
    return value


def _positive_finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise KbMusaJudgeError(
            f"{label} must be a finite positive number, got {value!r}."
        )
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise KbMusaJudgeError(
            f"{label} must be a finite positive number, got {value!r}."
        )
    return number


def _boolean(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise KbMusaJudgeError(f"{label} must be a JSON boolean, got {value!r}.")
    return value


def _requested_settings(
    *,
    input_trials: int,
    warmup: int,
    repeats: int,
    max_jobs: int,
    seed: int,
    atol: float,
    rtol: float,
    boundary_cases: bool,
    compile_timeout_seconds: float,
    worker_timeout_seconds: float,
) -> dict[str, Any]:
    """Return the exact settings this invocation asks the official CLI for."""
    return {
        "input_trials": input_trials,
        "warmup": warmup,
        "repeats": repeats,
        "max_jobs": max_jobs,
        "seed": seed,
        "atol": atol,
        "rtol": rtol,
        "boundary_cases": boundary_cases,
        "compile_timeout": compile_timeout_seconds,
        "worker_timeout": worker_timeout_seconds,
    }


def _absolute_file(value: Any, label: str) -> Path:
    if not isinstance(value, (str, os.PathLike)):
        raise KbMusaJudgeError(f"{label} must be an absolute filesystem path.")
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise KbMusaJudgeError(f"{label} must be absolute, got {str(value)!r}.")
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise KbMusaJudgeError(f"{label} does not exist: {path}") from exc
    if not resolved.is_file():
        raise KbMusaJudgeError(f"{label} is not a regular file: {resolved}")
    return resolved


def _absolute_directory_target(value: Any, label: str) -> Path:
    if not isinstance(value, (str, os.PathLike)):
        raise KbMusaJudgeError(f"{label} must be an absolute filesystem path.")
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise KbMusaJudgeError(f"{label} must be absolute, got {str(value)!r}.")
    try:
        resolved = path.resolve(strict=False)
    except OSError as exc:
        raise KbMusaJudgeError(f"could not resolve {label}: {path}: {exc}") from exc
    if resolved.exists() and not resolved.is_dir():
        raise KbMusaJudgeError(f"{label} exists but is not a directory: {resolved}")
    return resolved


def _git_head(root: Path) -> str:
    command = ["git", "-C", str(root), "rev-parse", "HEAD"]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except FileNotFoundError as exc:
        raise KbMusaJudgeError(
            "git executable is required to verify the KB-MUSA checkout HEAD."
        ) from exc
    except (OSError, subprocess.SubprocessError) as exc:
        raise KbMusaJudgeError(f"could not verify the KB-MUSA checkout HEAD: {exc}") from exc
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise KbMusaJudgeError(
            f"git rev-parse HEAD failed for {root}: {detail or 'no output'}"
        )
    head = completed.stdout.strip().lower()
    if not _COMMIT_RE.fullmatch(head):
        raise KbMusaJudgeError(
            f"git rev-parse HEAD returned an invalid commit for {root}: {head!r}"
        )
    return head


def _resolve_task(
    config: KbMusaJudgeConfig,
    inventory: KbMusaSourceInventory,
    kb_root: Path,
) -> tuple[int, int, KbMusaSourceTask, Path, str]:
    task_spec = config.task
    if task_spec is not None:
        if not isinstance(task_spec, TaskSpec):
            raise KbMusaJudgeError("task must be a KernelWeaver TaskSpec or omitted.")
        if task_spec.benchmark_family != "kb_musa":
            raise KbMusaJudgeError(
                f"task.benchmark_family must be 'kb_musa', got {task_spec.benchmark_family!r}."
            )
        if task_spec.backend != "musa":
            raise KbMusaJudgeError(
                f"task.backend must be 'musa', got {task_spec.backend!r}."
            )
        level = task_spec.level
        problem_id = task_spec.problem_id
        if type(level) is not int or level not in _LEVELS:
            raise KbMusaJudgeError(f"task.level must be one of {_LEVELS}, got {level!r}.")
        if type(problem_id) is not int or problem_id <= 0:
            raise KbMusaJudgeError(
                f"task.problem_id must be a positive int, got {problem_id!r}."
            )
        if config.level is not None and config.level != level:
            raise KbMusaJudgeError(
                f"config.level={config.level!r} contradicts task.level={level!r}."
            )
        if config.problem_id is not None and config.problem_id != problem_id:
            raise KbMusaJudgeError(
                f"config.problem_id={config.problem_id!r} contradicts "
                f"task.problem_id={problem_id!r}."
            )
    else:
        level = config.level
        problem_id = config.problem_id
        if type(level) is not int or level not in _LEVELS:
            raise KbMusaJudgeError(
                f"level must be one of {_LEVELS}, got {level!r}; pass a TaskSpec or level/problem_id."
            )
        if type(problem_id) is not int or problem_id <= 0:
            raise KbMusaJudgeError(
                f"problem_id must be a positive int, got {problem_id!r}."
            )

    matches = [
        entry
        for entry in inventory.tasks
        if entry.level == level and entry.problem_id == problem_id
    ]
    if len(matches) != 1:
        raise KbMusaJudgeError(
            f"L{level}/P{problem_id} must appear exactly once in the bound inventory, "
            f"found {len(matches)} entries."
        )
    entry = matches[0]
    if not entry.eligible:
        reason = entry.exclusion_reason or f"audit status is {entry.audit_status!r}"
        raise KbMusaJudgeError(
            f"L{level}/P{problem_id} is not eligible in the bound inventory: {reason}."
        )
    if entry.audit_status != "supported":
        raise KbMusaJudgeError(
            f"L{level}/P{problem_id} audit status is {entry.audit_status!r}, "
            "expected 'supported'."
        )
    eligible_matches = [
        item
        for item in inventory.eligible_tasks
        if item.level == level and item.problem_id == problem_id
    ]
    if len(eligible_matches) != 1:
        raise KbMusaJudgeError(
            f"bound inventory is inconsistent: L{level}/P{problem_id} appears "
            f"{len(eligible_matches)} times in eligible_tasks."
        )
    source_sha256 = _normalise_sha256(
        entry.source_sha256, f"inventory L{level}/P{problem_id} source_sha256"
    )
    source_path = _absolute_file(
        entry.source_path, f"L{level}/P{problem_id} source_path"
    )
    if not source_path.is_relative_to(kb_root):
        raise KbMusaJudgeError(
            f"L{level}/P{problem_id} source is outside the bound KB-MUSA root: {source_path}"
        )
    actual_source_sha256 = _sha256_file(source_path)
    if actual_source_sha256 != source_sha256:
        raise KbMusaJudgeError(
            f"L{level}/P{problem_id} source SHA-256 mismatch: inventory={source_sha256}, "
            f"actual={actual_source_sha256}; the inventory is stale."
        )

    if task_spec is not None:
        if task_spec.source_origin is None:
            raise KbMusaJudgeError(
                f"L{level}/P{problem_id} TaskSpec has no source_origin."
            )
        raw_origin = task_spec.source_origin
        if not isinstance(raw_origin, (str, os.PathLike)):
            raise KbMusaJudgeError(
                f"L{level}/P{problem_id} TaskSpec.source_origin must be a path."
            )
        origin = Path(raw_origin).expanduser()
        if not origin.is_absolute():
            raise KbMusaJudgeError(
                f"L{level}/P{problem_id} TaskSpec.source_origin must be absolute, "
                f"got {raw_origin!r}."
            )
        try:
            origin = origin.resolve(strict=True)
        except OSError as exc:
            raise KbMusaJudgeError(
                f"L{level}/P{problem_id} TaskSpec.source_origin does not exist: {origin}"
            ) from exc
        if origin != source_path:
            raise KbMusaJudgeError(
                f"L{level}/P{problem_id} TaskSpec.source_origin does not match the "
                f"inventory source: task={origin}, inventory={source_path}."
            )
    return level, problem_id, entry, source_path, source_sha256


def _prepare(config: KbMusaJudgeConfig) -> _PreparedInvocation:
    if not isinstance(config, KbMusaJudgeConfig):
        raise KbMusaJudgeError("config must be a KbMusaJudgeConfig.")
    inventory = config.inventory
    if not isinstance(inventory, KbMusaSourceInventory):
        raise KbMusaJudgeError(
            "config.inventory must be a KW-KBM-01 KbMusaSourceInventory."
        )
    if config.task is not None and not isinstance(config.task, TaskSpec):
        raise KbMusaJudgeError("config.task must be a TaskSpec or None.")

    timeout_seconds = _positive_seconds(config.timeout_seconds, "timeout_seconds")
    compile_timeout_seconds = _positive_seconds(
        config.compile_timeout_seconds, "compile_timeout_seconds"
    )
    worker_timeout_seconds = _positive_seconds(
        config.worker_timeout_seconds, "worker_timeout_seconds"
    )
    input_trials = _positive_int(config.input_trials, "input_trials")
    warmup = _positive_int(config.warmup, "warmup")
    repeats = _positive_int(config.repeats, "repeats")
    max_jobs = _positive_int(config.max_jobs, "max_jobs")
    seed = _nonnegative_int(config.seed, "seed")
    atol = _positive_finite(config.atol, "atol")
    rtol = _positive_finite(config.rtol, "rtol")
    boundary_cases = _boolean(config.boundary_cases, "boundary_cases")
    if timeout_seconds < compile_timeout_seconds + worker_timeout_seconds:
        raise KbMusaJudgeError(
            "timeout_seconds must be at least compile_timeout_seconds + "
            f"worker_timeout_seconds ({compile_timeout_seconds + worker_timeout_seconds:g}s), "
            f"got {timeout_seconds:g}s; the adapter will not silently shorten the "
            "official compile/worker timeouts."
        )
    expected_runner_sha256 = _normalise_sha256(
        config.expected_runner_sha256, "expected_runner_sha256"
    )
    expected_candidate_eval_sha256 = _normalise_sha256(
        config.expected_candidate_eval_sha256, "expected_candidate_eval_sha256"
    )

    raw_kb_root = inventory.kb_root
    if not isinstance(raw_kb_root, (str, os.PathLike)):
        raise KbMusaJudgeError("inventory.kb_root must be a filesystem path.")
    kb_path = Path(raw_kb_root).expanduser()
    if not kb_path.is_absolute():
        raise KbMusaJudgeError("inventory.kb_root must be absolute.")
    try:
        kb_root = kb_path.resolve(strict=True)
    except OSError as exc:
        raise KbMusaJudgeError(f"KB-MUSA checkout does not exist: {kb_path}") from exc
    if not kb_root.is_dir():
        raise KbMusaJudgeError(f"KB-MUSA checkout is not a directory: {kb_root}")
    kb_commit = _normalise_commit(inventory.kb_commit, "inventory.kb_commit")
    actual_head = _git_head(kb_root)
    if actual_head != kb_commit:
        raise KbMusaJudgeError(
            f"KB-MUSA checkout HEAD drifted: inventory={kb_commit}, actual={actual_head}."
        )

    task_manifest_path = _absolute_file(
        inventory.task_manifest_path, "inventory.task_manifest_path"
    )
    expected_task_manifest_path = _absolute_file(
        kb_root / _TASK_MANIFEST_RELATIVE, "docs/task_manifest.json"
    )
    if task_manifest_path != expected_task_manifest_path:
        raise KbMusaJudgeError(
            "inventory.task_manifest_path is not the bound checkout's "
            f"docs/task_manifest.json: {task_manifest_path}"
        )
    task_manifest_sha256 = _normalise_sha256(
        inventory.task_manifest_sha256, "inventory.task_manifest_sha256"
    )
    actual_task_manifest_sha256 = _sha256_file(task_manifest_path)
    if actual_task_manifest_sha256 != task_manifest_sha256:
        raise KbMusaJudgeError(
            "docs/task_manifest.json SHA-256 mismatch: "
            f"inventory={task_manifest_sha256}, actual={actual_task_manifest_sha256}."
        )

    audit_manifest_path = _absolute_file(
        inventory.audit_manifest_path, "inventory.audit_manifest_path"
    )
    audit_manifest_sha256 = _normalise_sha256(
        inventory.audit_manifest_sha256, "inventory.audit_manifest_sha256"
    )
    actual_audit_sha256 = _sha256_file(audit_manifest_path)
    if actual_audit_sha256 != audit_manifest_sha256:
        raise KbMusaJudgeError(
            "reference audit manifest SHA-256 mismatch: "
            f"inventory={audit_manifest_sha256}, actual={actual_audit_sha256}."
        )

    runner_path = _absolute_file(kb_root / _RUNNER_RELATIVE, "official runner")
    if not runner_path.is_relative_to(kb_root):
        raise KbMusaJudgeError(
            f"official runner resolves outside the bound KB-MUSA root: {runner_path}"
        )
    actual_runner_sha256 = _sha256_file(runner_path)
    if actual_runner_sha256 != expected_runner_sha256:
        raise KbMusaJudgeError(
            "official runner SHA-256 mismatch: "
            f"expected={expected_runner_sha256}, actual={actual_runner_sha256}."
        )
    candidate_eval_path = _absolute_file(
        kb_root / _IMPLEMENTATION_RELATIVE, "candidate_eval implementation"
    )
    if not candidate_eval_path.is_relative_to(kb_root):
        raise KbMusaJudgeError(
            "candidate_eval implementation resolves outside the bound KB-MUSA root: "
            f"{candidate_eval_path}"
        )
    actual_candidate_eval_sha256 = _sha256_file(candidate_eval_path)
    if actual_candidate_eval_sha256 != expected_candidate_eval_sha256:
        raise KbMusaJudgeError(
            "candidate_eval implementation SHA-256 mismatch: "
            f"expected={expected_candidate_eval_sha256}, "
            f"actual={actual_candidate_eval_sha256}."
        )

    level, problem_id, task_entry, source_path, source_sha256 = _resolve_task(
        config, inventory, kb_root
    )
    candidate_path = _absolute_file(config.candidate_path, "candidate_path")
    candidate_sha256 = _candidate_sha256(candidate_path)
    python_executable = _absolute_file(config.python_executable, "python_executable")
    if not os.access(python_executable, os.X_OK):
        raise KbMusaJudgeError(
            f"python_executable is not executable: {python_executable}"
        )

    output_root = _absolute_directory_target(config.output_root, "output_root")
    cache_root = _absolute_directory_target(config.cache_root, "cache_root")
    if output_root.is_relative_to(kb_root):
        raise KbMusaJudgeError(
            f"output_root must not be inside the KB-MUSA checkout: {output_root}"
        )
    if cache_root.is_relative_to(kb_root):
        raise KbMusaJudgeError(
            f"cache_root must not be inside the KB-MUSA checkout: {cache_root}"
        )
    if output_root == cache_root:
        raise KbMusaJudgeError("output_root and cache_root must be distinct.")
    try:
        output_root.mkdir(parents=True, exist_ok=True)
        cache_root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise KbMusaJudgeError(
            f"could not create the judge output/cache roots: {exc}"
        ) from exc

    return _PreparedInvocation(
        inventory=inventory,
        level=level,
        problem_id=problem_id,
        task=task_entry,
        source_path=source_path,
        source_sha256=source_sha256,
        candidate_path=candidate_path,
        candidate_sha256=candidate_sha256,
        output_root=output_root,
        cache_root=cache_root,
        python_executable=python_executable,
        kb_root=kb_root,
        kb_commit=kb_commit,
        task_manifest_path=task_manifest_path,
        task_manifest_sha256=task_manifest_sha256,
        audit_manifest_path=audit_manifest_path,
        audit_manifest_sha256=audit_manifest_sha256,
        runner_path=runner_path,
        runner_sha256=actual_runner_sha256,
        candidate_eval_path=candidate_eval_path,
        candidate_eval_sha256=actual_candidate_eval_sha256,
        timeout_seconds=timeout_seconds,
        compile_timeout_seconds=compile_timeout_seconds,
        worker_timeout_seconds=worker_timeout_seconds,
        input_trials=input_trials,
        warmup=warmup,
        repeats=repeats,
        max_jobs=max_jobs,
        seed=seed,
        atol=atol,
        rtol=rtol,
        boundary_cases=boundary_cases,
    )


def _new_invocation_dir(output_root: Path) -> Path:
    for _ in range(_INVOCATION_ATTEMPTS):
        candidate = output_root / f"invocation-{uuid.uuid4().hex}"
        if not os.path.lexists(candidate):
            return candidate
    raise KbMusaJudgeError(
        f"could not allocate a fresh invocation directory under {output_root} "
        f"after {_INVOCATION_ATTEMPTS} attempts."
    )


def _build_command(prepared: _PreparedInvocation, invocation_dir: Path) -> list[str]:
    return [
        str(prepared.python_executable),
        "-B",
        str(prepared.runner_path),
        "--root",
        str(prepared.kb_root),
        "--task",
        f"{prepared.level}:{prepared.problem_id}",
        "--candidate",
        str(prepared.candidate_path),
        "--reference-audit-manifest",
        str(prepared.audit_manifest_path),
        "--output-dir",
        str(invocation_dir),
        "--cache-root",
        str(prepared.cache_root),
        "--compile-timeout",
        str(prepared.compile_timeout_seconds),
        "--worker-timeout",
        str(prepared.worker_timeout_seconds),
        "--max-jobs",
        str(prepared.max_jobs),
        "--input-trials",
        str(prepared.input_trials),
        "--warmup",
        str(prepared.warmup),
        "--repeats",
        str(prepared.repeats),
        "--seed",
        str(prepared.seed),
        "--atol",
        str(prepared.atol),
        "--rtol",
        str(prepared.rtol),
    ] + (["--boundary-cases"] if prepared.boundary_cases else [])


def _child_environment(kb_root: Path) -> dict[str, str]:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str((kb_root / "src").resolve())
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    return environment


def _timeout_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value or "")


def _positive_number(value: Any, label: str, errors: list[str]) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        errors.append(f"{label} must be a finite positive number, got {value!r}.")
        return None
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        errors.append(f"{label} must be a finite positive number, got {value!r}.")
        return None
    return number


def _check_sha256_field(
    value: Any, expected: str, label: str, errors: list[str]
) -> None:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        errors.append(
            f"{label} must be a 64-character lowercase SHA-256, got {value!r}."
        )
    elif value != expected:
        errors.append(
            f"{label} does not match this invocation: result={value}, expected={expected}."
        )


def _parse_custom_op_count(
    value: Any, errors: list[str]
) -> dict[str, int] | None:
    if not isinstance(value, dict):
        errors.append(
            "custom_op_call_count must be a JSON object mapping function names "
            f"to call counts, got {value!r}."
        )
        return None
    counts: dict[str, int] = {}
    total = 0
    for name, count in value.items():
        if not isinstance(name, str) or not name:
            errors.append("custom_op_call_count contains an invalid function name.")
            continue
        if isinstance(count, bool) or type(count) is not int or count < 0:
            errors.append(
                f"custom_op_call_count[{name!r}] must be a non-negative integer, "
                f"got {count!r}."
            )
            continue
        counts[name] = count
        total += count
    if total < 1:
        errors.append(
            "custom_op_call_count must record at least one real custom-op call."
        )
        return None
    return counts


def _validate_official_settings(
    value: Any,
    expected: dict[str, Any],
    errors: list[str],
) -> tuple[dict[str, Any] | None, bool | None]:
    """Verify a successful result echoes exactly this invocation's settings.

    ``boundary_cases`` is optional in older official reports: when the field is
    absent the adapter reports ``None`` and does not claim the boundary cases
    ran.  Every other setting is mandatory in a success report.  Missing,
    non-numeric, NaN/Inf, bool-as-int or contradictory values fail closed.
    """
    if not isinstance(value, dict):
        errors.append(
            "settings must be a JSON object in a successful result, got "
            f"{type(value).__name__}."
        )
        return None, None

    integer_fields = ("input_trials", "warmup", "repeats", "max_jobs", "seed")
    for key in integer_fields:
        if key not in value:
            errors.append(f"settings.{key} is missing from a successful result.")
            continue
        item = value[key]
        if isinstance(item, bool) or type(item) is not int:
            errors.append(
                f"settings.{key} must be a JSON integer, got {item!r}."
            )
            continue
        expected_item = expected[key]
        if item != expected_item:
            errors.append(
                f"settings.{key} does not match this invocation: "
                f"result={item!r}, expected={expected_item!r}."
            )

    for key in ("atol", "rtol", "compile_timeout", "worker_timeout"):
        if key not in value:
            errors.append(f"settings.{key} is missing from a successful result.")
            continue
        item = value[key]
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            errors.append(
                f"settings.{key} must be a finite JSON number, got {item!r}."
            )
            continue
        number = float(item)
        expected_item = float(expected[key])
        if not math.isfinite(number):
            errors.append(
                f"settings.{key} must be a finite number, got {item!r}."
            )
        elif number != expected_item:
            errors.append(
                f"settings.{key} does not match this invocation: "
                f"result={number!r}, expected={expected_item!r}."
            )

    reported_boundary_cases: bool | None = None
    if "boundary_cases" in value:
        item = value["boundary_cases"]
        if not isinstance(item, bool):
            errors.append(
                "settings.boundary_cases must be a JSON boolean, got "
                f"{item!r}."
            )
        elif item != expected["boundary_cases"]:
            errors.append(
                "settings.boundary_cases does not match this invocation: "
                f"result={item!r}, expected={expected['boundary_cases']!r}."
            )
        else:
            reported_boundary_cases = item
    return value, reported_boundary_cases


def _validate_success(
    payload: dict[str, Any],
    *,
    level: int,
    problem_id: int,
    source_sha256: str,
    candidate_sha256: str,
    audit_sha256: str,
    settings: dict[str, Any],
) -> tuple[list[str], _SuccessValues | None]:
    errors: list[str] = []
    schema_version = payload.get("schema_version")
    if type(schema_version) is not int or schema_version != 1:
        errors.append(
            f"schema_version must be the integer 1, got {schema_version!r}."
        )
    if payload.get("status") != "correct":
        errors.append(f"status must be 'correct', got {payload.get('status')!r}.")
    for field in ("correct", "compiled", "loaded", "candidate_static_valid"):
        if payload.get(field) is not True:
            errors.append(f"{field} must be literal JSON true, got {payload.get(field)!r}.")
    if payload.get("timing_method") != "musa_event":
        errors.append(
            f"timing_method must be 'musa_event', got {payload.get('timing_method')!r}."
        )
    if type(payload.get("level")) is not int or payload.get("level") != level:
        errors.append(f"level must be the integer {level}, got {payload.get('level')!r}.")
    if type(payload.get("problem_id")) is not int or payload.get("problem_id") != problem_id:
        errors.append(
            f"problem_id must be the integer {problem_id}, "
            f"got {payload.get('problem_id')!r}."
        )
    _check_sha256_field(payload.get("source_sha256"), source_sha256, "source_sha256", errors)
    _check_sha256_field(
        payload.get("candidate_sha256"), candidate_sha256, "candidate_sha256", errors
    )
    _check_sha256_field(
        payload.get("reference_audit_sha256"),
        audit_sha256,
        "reference_audit_sha256",
        errors,
    )
    if payload.get("reference_audit_status") != "supported":
        errors.append(
            "reference_audit_status must be 'supported', got "
            f"{payload.get('reference_audit_status')!r}."
        )
    _validate_official_settings(payload.get("settings"), settings, errors)

    reference_median = _positive_number(
        payload.get("reference_median_event_ms"), "reference_median_event_ms", errors
    )
    candidate_median = _positive_number(
        payload.get("candidate_median_event_ms"), "candidate_median_event_ms", errors
    )
    speedup = _positive_number(payload.get("speedup"), "speedup", errors)
    custom_op_call_count = _parse_custom_op_count(
        payload.get("custom_op_call_count"), errors
    )
    if (
        reference_median is not None
        and candidate_median is not None
        and speedup is not None
    ):
        expected_speedup = reference_median / candidate_median
        if not math.isclose(speedup, expected_speedup, rel_tol=1e-6, abs_tol=0.0):
            errors.append(
                "speedup is inconsistent with the two Event medians: "
                f"speedup={speedup!r}, reference/candidate={expected_speedup!r}."
            )
    if errors:
        return errors, None
    assert reference_median is not None
    assert candidate_median is not None
    assert speedup is not None
    assert custom_op_call_count is not None
    return errors, _SuccessValues(
        reference_median_event_ms=reference_median,
        candidate_median_event_ms=candidate_median,
        speedup=speedup,
        custom_op_call_count=custom_op_call_count,
    )


def _kw_failure_stage(official_stage: str | None) -> str:
    if official_stage in {"static", "compile"}:
        return "compile"
    if isinstance(official_stage, str) and "correctness" in official_stage:
        return "correctness"
    return "runtime"


def _adapter_failure_type(
    *,
    timed_out: bool,
    candidate_changed: bool,
    result_problem: str | None,
) -> str:
    if timed_out:
        return "kb_musa_judge_timeout"
    if candidate_changed:
        return "kb_musa_judge_candidate_changed"
    if result_problem == "missing_result":
        return "kb_musa_judge_missing_result"
    if result_problem is not None:
        return "kb_musa_judge_invalid_result"
    return "kb_musa_judge_contract_error"


def run_kb_musa_judge(config: KbMusaJudgeConfig) -> KbMusaJudgeResult:
    """Run the official KB-MUSA judge once and return an auditable verdict.

    Configuration and source/audit/runner drift are preflight errors and raise
    :class:`KbMusaJudgeError` without launching anything.  Everything that
    happened during the invocation (non-zero return code, timeout, missing or
    corrupt report, contradictory success fields) is returned as
    ``passed=False`` with the raw provenance preserved.
    """
    prepared = _prepare(config)
    requested_settings = _requested_settings(
        input_trials=prepared.input_trials,
        warmup=prepared.warmup,
        repeats=prepared.repeats,
        max_jobs=prepared.max_jobs,
        seed=prepared.seed,
        atol=prepared.atol,
        rtol=prepared.rtol,
        boundary_cases=prepared.boundary_cases,
        compile_timeout_seconds=prepared.compile_timeout_seconds,
        worker_timeout_seconds=prepared.worker_timeout_seconds,
    )
    invocation_dir = _new_invocation_dir(prepared.output_root)
    command = _build_command(prepared, invocation_dir)
    child_pythonpath = str((prepared.kb_root / "src").resolve())
    environment = _child_environment(prepared.kb_root)

    started = time.monotonic()
    timed_out = False
    returncode: int | None = None
    stdout = ""
    stderr = ""
    try:
        completed = subprocess.run(
            command,
            cwd=str(prepared.kb_root),
            env=environment,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=prepared.timeout_seconds,
            check=False,
        )
        returncode = int(completed.returncode)
        stdout = completed.stdout or ""
        stderr = completed.stderr or ""
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        stdout = _timeout_text(exc.stdout)
        stderr = _timeout_text(exc.stderr)
    except OSError as exc:
        raise KbMusaJudgeError(
            f"could not launch the official KB-MUSA runner: {exc}"
        ) from exc
    duration_seconds = time.monotonic() - started

    try:
        candidate_post_sha256 = _candidate_sha256(prepared.candidate_path)
    except (KbMusaJudgeError, OSError):
        candidate_post_sha256 = None
    candidate_changed = candidate_post_sha256 != prepared.candidate_sha256

    result_path = invocation_dir / "result.json"
    report_sha256: str | None = None
    official_result: dict[str, Any] | None = None
    result_problem: str | None = None
    result_error_message: str | None = None
    if not os.path.lexists(result_path):
        result_problem = "missing_result"
        result_error_message = (
            "official judge did not write this invocation's result.json"
        )
    elif result_path.is_symlink() or not result_path.is_file():
        result_problem = "invalid_result"
        result_error_message = "official result path is not a regular file"
    else:
        try:
            raw_result = result_path.read_bytes()
        except OSError as exc:
            result_problem = "invalid_result"
            result_error_message = f"could not read result.json: {exc}"
        else:
            report_sha256 = hashlib.sha256(raw_result).hexdigest()
            try:
                document = json.loads(raw_result.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                result_problem = "invalid_result"
                result_error_message = f"result.json is not valid UTF-8 JSON: {exc}"
            else:
                if not isinstance(document, dict):
                    result_problem = "invalid_result"
                    result_error_message = "result.json must contain a JSON object"
                else:
                    official_result = document

    contract_errors: list[str] = []
    trusted_invocation = True
    if timed_out:
        contract_errors.append(
            f"official judge timed out after {prepared.timeout_seconds:g}s"
        )
        trusted_invocation = False
    if candidate_changed:
        contract_errors.append(
            "candidate source changed during the invocation: "
            f"before={prepared.candidate_sha256}, after={candidate_post_sha256}"
        )
        trusted_invocation = False
    if result_problem is not None:
        contract_errors.append(str(result_error_message))
        trusted_invocation = False

    passed = False
    compile_ok = False
    failure_stage = "runtime"
    failure_type: str | None = None
    success_values: _SuccessValues | None = None
    official_status: str | None = None
    official_failure_stage: str | None = None
    official_failure_type: str | None = None
    official_failure_message: str | None = None
    official_runtime: dict[str, Any] | None = None
    official_settings: dict[str, Any] | None = None
    settings_verified = False
    boundary_cases_reported: bool | None = None

    if official_result is not None:
        raw_status = official_result.get("status")
        official_status = raw_status if isinstance(raw_status, str) else None
        raw_stage = official_result.get("failure_stage")
        official_failure_stage = (
            raw_stage
            if isinstance(raw_stage, str) and raw_stage.strip()
            else None
        )
        raw_type = official_result.get("failure_type")
        official_failure_type = (
            raw_type
            if isinstance(raw_type, str) and raw_type.strip()
            else None
        )
        raw_message = official_result.get("failure_message")
        if isinstance(raw_message, str):
            official_failure_message = _tail(raw_message, _MESSAGE_TAIL_CHARS)
        raw_runtime = official_result.get("runtime")
        if isinstance(raw_runtime, dict):
            official_runtime = raw_runtime
        raw_settings = official_result.get("settings")
        if isinstance(raw_settings, dict):
            official_settings = raw_settings
            raw_boundary = raw_settings.get("boundary_cases")
            if isinstance(raw_boundary, bool):
                boundary_cases_reported = raw_boundary

        if raw_status == "correct":
            settings_errors: list[str] = []
            _, reported_boundary = _validate_official_settings(
                raw_settings, requested_settings, settings_errors
            )
            settings_verified = not settings_errors
            if reported_boundary is not None:
                boundary_cases_reported = reported_boundary
            success_errors, success_values = _validate_success(
                official_result,
                level=prepared.level,
                problem_id=prepared.problem_id,
                source_sha256=prepared.source_sha256,
                candidate_sha256=prepared.candidate_sha256,
                audit_sha256=prepared.audit_manifest_sha256,
                settings=requested_settings,
            )
            if returncode != 0:
                success_errors.append(
                    f"return code {returncode!r} contradicts status='correct'."
                )
            contract_errors.extend(success_errors)
            if not contract_errors:
                passed = True
                compile_ok = True
                failure_stage = "none"
                failure_type = None
            else:
                failure_stage = "runtime"
                failure_type = _adapter_failure_type(
                    timed_out=timed_out,
                    candidate_changed=candidate_changed,
                    result_problem=result_problem,
                )
                success_values = None
        elif raw_status == "failed":
            payload_errors: list[str] = []
            if returncode == 0:
                payload_errors.append(
                    "return code 0 contradicts status='failed'."
                )
            if official_result.get("correct") is True:
                payload_errors.append("correct=true contradicts status='failed'.")
            if official_failure_stage is None:
                payload_errors.append(
                    "failed result has no string failure_stage."
                )
            if official_failure_type is None:
                payload_errors.append(
                    "failed result has no string failure_type."
                )
            contract_errors.extend(payload_errors)
            failure_stage = _kw_failure_stage(official_failure_stage)
            if trusted_invocation and not payload_errors:
                failure_type = official_failure_type
                compile_ok = official_result.get("compiled") is True
                if failure_stage == "compile" and compile_ok:
                    contract_errors.append(
                        "compiled=true contradicts a compile/static failure_stage."
                    )
                    compile_ok = False
            else:
                failure_type = _adapter_failure_type(
                    timed_out=timed_out,
                    candidate_changed=candidate_changed,
                    result_problem=result_problem,
                )
                compile_ok = False
        else:
            contract_errors.append(
                f"official result has unknown status {raw_status!r}."
            )
            failure_stage = "runtime"
            failure_type = _adapter_failure_type(
                timed_out=timed_out,
                candidate_changed=candidate_changed,
                result_problem=result_problem,
            )
    elif timed_out or candidate_changed or result_problem is not None:
        failure_type = _adapter_failure_type(
            timed_out=timed_out,
            candidate_changed=candidate_changed,
            result_problem=result_problem,
        )
    else:  # pragma: no cover - defensive; a missing report always sets a problem
        contract_errors.append("official result was not available.")
        failure_type = "kb_musa_judge_contract_error"

    if passed:
        reference_median_event_ms = success_values.reference_median_event_ms
        candidate_median_event_ms = success_values.candidate_median_event_ms
        speedup = success_values.speedup
        custom_op_call_count = success_values.custom_op_call_count
    else:
        reference_median_event_ms = None
        candidate_median_event_ms = None
        speedup = None
        custom_op_call_count = None

    return KbMusaJudgeResult(
        passed=passed,
        compile_ok=compile_ok,
        failure_stage=failure_stage,
        failure_type=failure_type,
        contract_errors=tuple(contract_errors),
        official_status=official_status,
        official_failure_stage=official_failure_stage,
        official_failure_type=official_failure_type,
        official_failure_message=official_failure_message,
        level=prepared.level,
        problem_id=prepared.problem_id,
        kb_root=prepared.kb_root,
        kb_commit=prepared.kb_commit,
        task_manifest_path=prepared.task_manifest_path,
        task_manifest_sha256=prepared.task_manifest_sha256,
        audit_manifest_path=prepared.audit_manifest_path,
        audit_manifest_sha256=prepared.audit_manifest_sha256,
        runner_path=prepared.runner_path,
        runner_sha256=prepared.runner_sha256,
        candidate_eval_path=prepared.candidate_eval_path,
        candidate_eval_sha256=prepared.candidate_eval_sha256,
        source_path=prepared.source_path,
        source_sha256=prepared.source_sha256,
        candidate_path=prepared.candidate_path,
        candidate_sha256=prepared.candidate_sha256,
        output_root=prepared.output_root,
        cache_root=prepared.cache_root,
        invocation_dir=invocation_dir,
        result_path=result_path,
        command=tuple(command),
        cwd=prepared.kb_root,
        child_pythonpath=child_pythonpath,
        timeout_seconds=prepared.timeout_seconds,
        compile_timeout_seconds=prepared.compile_timeout_seconds,
        worker_timeout_seconds=prepared.worker_timeout_seconds,
        requested_settings=requested_settings,
        official_settings=official_settings,
        settings_verified=settings_verified,
        boundary_cases_reported=boundary_cases_reported,
        returncode=returncode,
        timed_out=timed_out,
        duration_seconds=duration_seconds,
        report_sha256=report_sha256,
        stdout_tail=_tail(stdout, _STDOUT_TAIL_CHARS),
        stderr_tail=_tail(stderr, _STDERR_TAIL_CHARS),
        official_result=official_result,
        official_runtime=official_runtime,
        reference_median_event_ms=reference_median_event_ms,
        candidate_median_event_ms=candidate_median_event_ms,
        speedup=speedup,
        custom_op_call_count=custom_op_call_count,
    )


def _success_logs(result: KbMusaJudgeResult) -> list[str]:
    logs = [
        "kb_musa_official_musa_event: "
        f"candidate_median_event_ms={result.candidate_median_event_ms!r}, "
        f"reference_median_event_ms={result.reference_median_event_ms!r}, "
        f"speedup={result.speedup!r}",
        f"kb_musa_judge_result: {result.result_path} "
        f"(sha256={result.report_sha256})",
        "kb_musa_judge_settings_verified: "
        + json.dumps(
            {
                "requested": result.requested_settings,
                "official": result.official_settings,
                "boundary_cases_reported": result.boundary_cases_reported,
                "verified": result.settings_verified,
            },
            sort_keys=True,
            ensure_ascii=False,
        ),
    ]
    if result.official_runtime is not None:
        logs.append(
            "kb_musa_official_runtime: "
            + json.dumps(result.official_runtime, sort_keys=True, ensure_ascii=False)
        )
    return logs


def _failure_logs(result: KbMusaJudgeResult) -> list[str]:
    logs = [
        f"kb_musa_official_status: {result.official_status!r}",
        f"kb_musa_official_failure_stage: {result.official_failure_stage!r}",
        f"kb_musa_official_failure_type: {result.official_failure_type!r}",
    ]
    if result.official_failure_message:
        logs.append(
            "kb_musa_official_failure_message: " + result.official_failure_message
        )
    for error in result.contract_errors:
        logs.append("kb_musa_contract_error: " + error)
    logs.append(
        f"kb_musa_judge_result: {result.result_path} "
        f"(sha256={result.report_sha256})"
    )
    logs.append(
        f"kb_musa_judge_returncode: {result.returncode!r}; "
        f"timed_out={result.timed_out}"
    )
    if result.stdout_tail:
        logs.append("kb_musa_judge_stdout_tail:\n" + result.stdout_tail)
    if result.stderr_tail:
        logs.append("kb_musa_judge_stderr_tail:\n" + result.stderr_tail)
    return logs


def kb_musa_judge_to_evaluation_result(
    result: KbMusaJudgeResult,
) -> EvaluationResult:
    """Map one judge outcome onto KernelWeaver's evaluation record.

    Successful runs use only the official MUSA Event medians and official
    speedup, tagged with :data:`PRIMARY_REFERENCE`; the old 77-package judge
    and the built-in paper evaluator scales are not mixed in.  Failed runs get
    ``score=inf``, ``correct=False`` and no synthesised zero-speedup value.

    The official runner reports both Event medians in milliseconds, while the
    KernelWeaver ``EvaluationResult`` runtime fields are seconds.  This adapter
    is the unit boundary: the two medians are divided by 1000 exactly once when
    they enter the success record.  ``KbMusaJudgeResult`` keeps the original
    ``*_median_event_ms`` provenance untouched, and the official speedup ratio
    is already unit-free, so it is copied as-is.
    """
    if not isinstance(result, KbMusaJudgeResult):
        raise KbMusaJudgeError("result must be a KbMusaJudgeResult.")
    if result.passed:
        if (
            result.reference_median_event_ms is None
            or result.candidate_median_event_ms is None
            or result.speedup is None
        ):
            raise KbMusaJudgeError(
                "a passed judge result must carry both Event medians and speedup."
            )
        # Official MUSA Event medians are milliseconds; EvaluationResult is seconds.
        candidate_runtime_seconds = result.candidate_median_event_ms / 1000.0
        reference_runtime_seconds = result.reference_median_event_ms / 1000.0
        return EvaluationResult(
            compile_ok=True,
            correct=True,
            runtime=candidate_runtime_seconds,
            score=candidate_runtime_seconds,
            logs=_success_logs(result),
            failure_type=None,
            failure_stage="none",
            reference_runtime=reference_runtime_seconds,
            speedup=result.speedup,
            reference_runtimes={
                PRIMARY_REFERENCE: reference_runtime_seconds,
            },
            speedups={PRIMARY_REFERENCE: result.speedup},
            primary_reference=PRIMARY_REFERENCE,
        )
    return EvaluationResult(
        compile_ok=result.compile_ok,
        correct=False,
        runtime=None,
        score=float("inf"),
        logs=_failure_logs(result),
        failure_type=result.failure_type,
        failure_stage=result.failure_stage,
        reference_runtime=None,
        speedup=None,
        reference_runtimes={},
        speedups={},
        primary_reference=PRIMARY_REFERENCE,
    )
