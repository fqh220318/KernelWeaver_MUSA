"""Fail-closed single-task KB-MUSA software loop for KernelWeaver.

KW-KBM-01 binds one colleague KernelBench-MUSA checkout to its external
reference-audit manifest and freezes the per-task source hashes.  KW-KBM-02
builds the static KB-MUSA candidate ``TaskSpec``.  KW-KBM-03 runs the
colleague official candidate CLI and maps exactly one fresh ``result.json``
onto KernelWeaver's :class:`~src.models.EvaluationResult`.

This module wires those three blocks into one independent single-problem run.
It deliberately does not reuse ``MusaTaskLoader``, ``KernelBenchPaperEvaluator``
or the old 77-package ``run_task.py`` judge.  Every ``evaluate`` call:

* writes the exact code it received to a fresh UTF-8 candidate file;
* invokes KW-KBM-03 once for that file and that file only;
* keeps the official invocation directory, ``result.json`` and hashes;
* appends one self-contained provenance record to ``judge_attempts.jsonl``
  before returning the mapped evaluation.

Failures keep both the candidate and the official feedback.  Preflight errors
(unsupported task, wrong commit/SHA, non-positive timeout, non-empty output
directory, unwritable output) raise explicitly and are never turned into a
fabricated success, zero-speedup or device claim.

Evidence scope: static/cpu software orchestration only.  Tests in this task use
a fake provider and a fake judge; no real KB runner, torch, torch_musa, MUSA
worker, GPU or model API is invoked.  Software tests are never hardware
evidence, so the run metadata keeps ``hardware_pending``.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import platform
import socket
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ..core.workflow import _evaluation_to_root_node, _new_stats, _record_failure
from ..models import EvaluationResult, RunResult, StarkConfig, TaskSpec
from .kb_musa_candidate import build_kb_musa_candidate_task
from .kb_musa_judge import (
    PRIMARY_REFERENCE,
    KbMusaJudgeConfig,
    KbMusaJudgeResult,
    kb_musa_judge_to_evaluation_result,
    run_kb_musa_judge,
)
from .kb_musa_source import (
    KbMusaSourceInventory,
    load_kb_musa_source_inventory,
)

__all__ = [
    "KB_MUSA_JUDGE_SETTINGS_PROFILES",
    "KbMusaBinding",
    "KbMusaEvaluator",
    "KbMusaExternalDeviceBinding",
    "KbMusaWorkflowError",
    "build_kb_musa_direct_result",
    "build_kb_musa_run_meta",
    "load_external_device_binding",
    "load_kb_musa_judge_attempts",
    "prepare_kb_musa_binding",
    "resolve_kb_musa_judge_settings",
]

JudgeRunner = Callable[[KbMusaJudgeConfig], KbMusaJudgeResult]
_DEFAULT_JUDGE_RUNNER = run_kb_musa_judge

_ATTEMPT_FILE = "judge_attempts.jsonl"
_CANDIDATE_DIR = "candidates"
_JUDGE_DIR = "judge"
_INVOCATION_ATTEMPTS = 8
_SETTINGS_PROFILE_OFFICIAL = "official_default"
_SETTINGS_PROFILE_SMOKE = "smoke"
_SETTINGS_PROFILE_EXPLICIT = "explicit"

#: Bounded official-CLI trial settings.  ``official_default`` mirrors the
#: colleague runner defaults exactly; ``smoke`` is the bounded profile intended
#: for the first real-device smoke.  Selecting a profile never upgrades the
#: evidence level and never shortens the official compile/worker limits.
KB_MUSA_JUDGE_SETTINGS_PROFILES: dict[str, dict[str, Any]] = {
    _SETTINGS_PROFILE_OFFICIAL: {
        "input_trials": 2,
        "warmup": 2,
        "repeats": 5,
        "max_jobs": 2,
        "seed": 0,
        "atol": 1e-3,
        "rtol": 1e-3,
        "boundary_cases": False,
    },
    _SETTINGS_PROFILE_SMOKE: {
        "input_trials": 1,
        "warmup": 1,
        "repeats": 3,
        "max_jobs": 1,
        "seed": 7,
        "atol": 1e-3,
        "rtol": 1e-3,
        "boundary_cases": False,
    },
}


class KbMusaWorkflowError(RuntimeError):
    """Raised when one KB-MUSA workflow step cannot be proven or persisted."""


@dataclass(frozen=True, slots=True)
class KbMusaExternalDeviceBinding:
    """Caller-supplied device identity evidence, explicitly unverified.

    The file content is only an external claim.  It is never treated as
    KernelWeaver's own observation and never upgrades ``hardware_pending``.
    Codex must independently check the device, snapshot, process and report
    SHA before any evidence-level change.
    """

    path: Path
    file_sha256: str
    source: str
    observed_at: str
    device_instance_id: str
    snapshot_id: str
    host: str

    def as_record(self) -> dict[str, Any]:
        return {
            "status": "external_claim_unverified",
            "path": str(self.path),
            "sha256": self.file_sha256,
            "schema_version": 1,
            "source": self.source,
            "observed_at": self.observed_at,
            "device_instance_id": self.device_instance_id,
            "snapshot_id": self.snapshot_id,
            "host": self.host,
        }


@dataclass(frozen=True, slots=True)
class KbMusaBinding:
    """Everything one KB-MUSA run must bind before a provider or judge starts.

    ``output_root`` and ``cache_root`` are absolute, distinct, not nested and
    outside the KB-MUSA checkout.  ``runner_path`` / ``candidate_eval_path``
    are the two official files whose hashes are re-verified before launch.
    ``settings_profile`` names the bounded trial-settings selection; the eight
    explicit values are what the official CLI receives and what a successful
    official result must echo back.  ``external_device_binding`` is an optional
    caller claim that stays ``external_claim_unverified``.
    """

    inventory: KbMusaSourceInventory
    task: TaskSpec
    level: int
    problem_id: int
    output_root: Path
    cache_root: Path
    python_executable: Path
    timeout_seconds: float
    compile_timeout_seconds: float
    worker_timeout_seconds: float
    runner_path: Path
    runner_sha256: str
    candidate_eval_path: Path
    candidate_eval_sha256: str
    input_trials: int
    warmup: int
    repeats: int
    max_jobs: int
    seed: int
    atol: float
    rtol: float
    boundary_cases: bool
    settings_profile: str
    external_device_binding: KbMusaExternalDeviceBinding | None = None


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _candidate_text_sha256(code: str) -> str:
    """Hash candidate text exactly as the official loader does.

    The official loader reads UTF-8 text with universal-newline decoding, so
    CRLF/CR candidates are hashed after newline normalisation while the file on
    disk keeps its original bytes.  Both hashes are recorded.
    """
    normalised = code.replace("\r\n", "\n").replace("\r", "\n")
    return _sha256_bytes(normalised.encode("utf-8"))


def _normalise_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise KbMusaWorkflowError(
            f"{label} must be a 64-character hexadecimal SHA-256."
        )
    digest = value.strip().lower()
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise KbMusaWorkflowError(
            f"{label} must be a 64-character hexadecimal SHA-256, got {value!r}."
        )
    return digest


def _positive_seconds(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise KbMusaWorkflowError(f"{label} must be a finite positive number of seconds.")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise KbMusaWorkflowError(
            f"{label} must be a finite positive number of seconds, got {value!r}."
        )
    return number


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or type(value) is not int or value < 1:
        raise KbMusaWorkflowError(
            f"{label} must be a positive integer, got {value!r}."
        )
    return value


def _nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or type(value) is not int or value < 0:
        raise KbMusaWorkflowError(
            f"{label} must be a non-negative integer, got {value!r}."
        )
    return value


def _positive_finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise KbMusaWorkflowError(
            f"{label} must be a finite positive number, got {value!r}."
        )
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise KbMusaWorkflowError(
            f"{label} must be a finite positive number, got {value!r}."
        )
    return number


def _boolean(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise KbMusaWorkflowError(f"{label} must be a JSON boolean, got {value!r}.")
    return value


def _validated_judge_settings(values: dict[str, Any]) -> dict[str, Any]:
    return {
        "input_trials": _positive_int(values.get("input_trials"), "input_trials"),
        "warmup": _positive_int(values.get("warmup"), "warmup"),
        "repeats": _positive_int(values.get("repeats"), "repeats"),
        "max_jobs": _positive_int(values.get("max_jobs"), "max_jobs"),
        "seed": _nonnegative_int(values.get("seed"), "seed"),
        "atol": _positive_finite(values.get("atol"), "atol"),
        "rtol": _positive_finite(values.get("rtol"), "rtol"),
        "boundary_cases": _boolean(values.get("boundary_cases"), "boundary_cases"),
    }


def _settings_profile_label(values: dict[str, Any]) -> str:
    for name, profile in KB_MUSA_JUDGE_SETTINGS_PROFILES.items():
        if values == profile:
            return name
    return _SETTINGS_PROFILE_EXPLICIT


def resolve_kb_musa_judge_settings(
    *,
    profile: str | None = None,
    input_trials: int | None = None,
    warmup: int | None = None,
    repeats: int | None = None,
    max_jobs: int | None = None,
    seed: int | None = None,
    atol: float | None = None,
    rtol: float | None = None,
    boundary_cases: bool | None = None,
) -> tuple[dict[str, Any], str]:
    """Resolve an optional named profile plus optional explicit overrides.

    Known profiles are only ``official_default`` and ``smoke``.  An unknown
    profile is rejected.  Explicit values may be combined with a profile only
    when they are exactly the profile's values; a silent override is never
    accepted.  Every value goes through the same positive/finite/boolean
    checks used by the binding.
    """
    overrides = {
        "input_trials": input_trials,
        "warmup": warmup,
        "repeats": repeats,
        "max_jobs": max_jobs,
        "seed": seed,
        "atol": atol,
        "rtol": rtol,
        "boundary_cases": boundary_cases,
    }
    if profile is not None:
        if not isinstance(profile, str) or profile not in KB_MUSA_JUDGE_SETTINGS_PROFILES:
            raise KbMusaWorkflowError(
                f"unknown judge settings profile {profile!r}; known profiles are "
                f"{sorted(KB_MUSA_JUDGE_SETTINGS_PROFILES)}."
            )
        values = dict(KB_MUSA_JUDGE_SETTINGS_PROFILES[profile])
        label: str = profile
    else:
        values = dict(KB_MUSA_JUDGE_SETTINGS_PROFILES[_SETTINGS_PROFILE_OFFICIAL])
        label = _SETTINGS_PROFILE_OFFICIAL
    provided = {key: value for key, value in overrides.items() if value is not None}
    validated = _validated_judge_settings({**values, **provided})
    if profile is not None:
        for key, value in provided.items():
            if validated[key] != values[key]:
                raise KbMusaWorkflowError(
                    f"explicit {key}={value!r} contradicts the {profile!r} "
                    f"profile value {values[key]!r}."
                )
    resolved_label = profile if profile is not None else _settings_profile_label(validated)
    return validated, resolved_label


def load_external_device_binding(
    path: str | Path,
    expected_sha256: str,
) -> KbMusaExternalDeviceBinding:
    """Read and hash one optional external device-binding claim.

    The path must be absolute and the file's SHA-256 must exactly match the
    caller-supplied expected value.  The file is read exactly once: the hash
    and the parsed JSON fields always come from the same raw bytes, so a
    concurrent rewrite cannot pair an old digest with new fields.  The JSON
    object must use ``schema_version`` 1 and carry non-empty ``source`` /
    ``observed_at`` / ``device_instance_id`` / ``snapshot_id`` / ``host``
    strings.  The returned object stays an unverified external claim; this
    function performs no device access.
    """
    if not isinstance(path, (str, os.PathLike)):
        raise KbMusaWorkflowError(
            "--device-binding-file must be an absolute filesystem path."
        )
    raw_path = Path(path).expanduser()
    if not raw_path.is_absolute():
        raise KbMusaWorkflowError(
            f"--device-binding-file must be absolute, got {str(path)!r}."
        )
    try:
        resolved = raw_path.resolve(strict=True)
    except OSError as exc:
        raise KbMusaWorkflowError(
            f"--device-binding-file does not exist: {raw_path}"
        ) from exc
    if not resolved.is_file():
        raise KbMusaWorkflowError(
            f"--device-binding-file is not a regular file: {resolved}"
        )
    expected = _normalise_sha256(
        expected_sha256, "expected_device_binding_sha256"
    )
    try:
        raw = resolved.read_bytes()
    except OSError as exc:
        raise KbMusaWorkflowError(
            f"could not read --device-binding-file {resolved}: {exc}"
        ) from exc
    actual = _sha256_bytes(raw)
    if actual != expected:
        raise KbMusaWorkflowError(
            "device-binding file SHA-256 mismatch: "
            f"expected={expected}, actual={actual}."
        )
    try:
        document = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise KbMusaWorkflowError(
            f"device-binding file is not valid UTF-8 JSON: {exc}"
        ) from exc
    if not isinstance(document, dict):
        raise KbMusaWorkflowError(
            "device-binding file must contain one JSON object."
        )
    schema_version = document.get("schema_version")
    if (
        isinstance(schema_version, bool)
        or type(schema_version) is not int
        or schema_version != 1
    ):
        raise KbMusaWorkflowError(
            "device-binding schema_version must be the integer 1, got "
            f"{schema_version!r}."
        )
    required: dict[str, str] = {}
    for key in (
        "source",
        "observed_at",
        "device_instance_id",
        "snapshot_id",
        "host",
    ):
        value = document.get(key)
        if not isinstance(value, str) or not value.strip():
            raise KbMusaWorkflowError(
                f"device-binding field {key!r} must be a non-empty string."
            )
        required[key] = value.strip()
    return KbMusaExternalDeviceBinding(
        path=resolved,
        file_sha256=actual,
        source=required["source"],
        observed_at=required["observed_at"],
        device_instance_id=required["device_instance_id"],
        snapshot_id=required["snapshot_id"],
        host=required["host"],
    )


def _absolute_path(value: Any, label: str) -> Path:
    if not isinstance(value, (str, os.PathLike)):
        raise KbMusaWorkflowError(f"{label} must be an absolute filesystem path.")
    raw = Path(value).expanduser()
    if not raw.is_absolute():
        raise KbMusaWorkflowError(f"{label} must be absolute, got {str(value)!r}.")
    try:
        return raw.resolve(strict=False)
    except OSError as exc:
        raise KbMusaWorkflowError(f"could not resolve {label}: {raw}: {exc}") from exc


def _absolute_file(value: Any, label: str) -> Path:
    path = _absolute_path(value, label)
    if not path.is_file():
        raise KbMusaWorkflowError(f"{label} is not a regular file: {path}")
    return path


def _absolute_directory(value: Any, label: str) -> Path:
    path = _absolute_path(value, label)
    if not path.is_dir():
        raise KbMusaWorkflowError(f"{label} is not a directory: {path}")
    return path


def _executable_file(value: Any, label: str) -> Path:
    path = _absolute_file(value, label)
    if not os.access(path, os.X_OK):
        raise KbMusaWorkflowError(f"{label} is not executable: {path}")
    return path


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def _json_sanitise(value: Any) -> Any:
    """Return a JSON-safe value without inventing finite numbers for inf/NaN."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_sanitise(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_sanitise(item) for item in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    return str(value)


def _entry_for(inventory: KbMusaSourceInventory, level: int, problem_id: int) -> Any:
    matches = [
        task
        for task in inventory.tasks
        if task.level == level and task.problem_id == problem_id
    ]
    if len(matches) != 1:
        raise KbMusaWorkflowError(
            f"L{level}/P{problem_id} must appear exactly once in the bound inventory, "
            f"found {len(matches)} entries."
        )
    return matches[0]


def _validate_output_and_cache(
    output_root: Path, cache_root: Path, kb_root: Path
) -> None:
    if output_root == kb_root or output_root.is_relative_to(kb_root):
        raise KbMusaWorkflowError(
            f"output_root must not be inside the KB-MUSA checkout: {output_root}"
        )
    if cache_root == kb_root or cache_root.is_relative_to(kb_root):
        raise KbMusaWorkflowError(
            f"cache_root must not be inside the KB-MUSA checkout: {cache_root}"
        )
    if output_root == cache_root:
        raise KbMusaWorkflowError("output_root and cache_root must be distinct.")
    if output_root.is_relative_to(cache_root) or cache_root.is_relative_to(output_root):
        raise KbMusaWorkflowError(
            "output_root and cache_root must be separate trees, not nested."
        )
    if output_root.exists():
        if not output_root.is_dir():
            raise KbMusaWorkflowError(
                f"output_root exists but is not a directory: {output_root}"
            )
        try:
            entries = list(output_root.iterdir())
        except OSError as exc:
            raise KbMusaWorkflowError(
                f"could not inspect output_root {output_root}: {exc}"
            ) from exc
        if entries:
            raise KbMusaWorkflowError(
                f"output directory already exists and is not empty: {output_root}; "
                "run-kb-musa never overwrites an earlier run"
            )
    if cache_root.exists() and not cache_root.is_dir():
        raise KbMusaWorkflowError(
            f"cache_root exists but is not a directory: {cache_root}"
        )


def prepare_kb_musa_binding(
    *,
    kb_root: str | Path,
    audit_manifest_path: str | Path,
    expected_kb_commit: str,
    expected_audit_sha256: str,
    level: int,
    problem_id: int,
    output_root: str | Path,
    cache_root: str | Path,
    python_executable: str | Path,
    timeout_seconds: float,
    expected_runner_sha256: str,
    expected_candidate_eval_sha256: str,
    compile_timeout_seconds: float = 900.0,
    worker_timeout_seconds: float = 300.0,
    input_trials: int = 2,
    warmup: int = 2,
    repeats: int = 5,
    max_jobs: int = 2,
    seed: int = 0,
    atol: float = 1e-3,
    rtol: float = 1e-3,
    boundary_cases: bool = False,
    settings_profile: str | None = None,
    external_device_binding: KbMusaExternalDeviceBinding | None = None,
) -> KbMusaBinding:
    """Return the explicit, fail-closed binding for one KB-MUSA run.

    All path arguments must be absolute.  Nothing is guessed from the old
    ``--task-dir`` contract, the current directory, environment variables or a
    legacy KB installation.  The function only reads; it creates no directory
    and starts no provider or judge.
    """

    if type(level) is not int or level not in (1, 2, 3):
        raise KbMusaWorkflowError(f"level must be an int in (1, 2, 3), got {level!r}.")
    if type(problem_id) is not int or problem_id <= 0:
        raise KbMusaWorkflowError(
            f"problem_id must be a positive int, got {problem_id!r}."
        )
    timeout = _positive_seconds(timeout_seconds, "timeout_seconds")
    compile_timeout = _positive_seconds(compile_timeout_seconds, "compile_timeout_seconds")
    worker_timeout = _positive_seconds(worker_timeout_seconds, "worker_timeout_seconds")
    if timeout < compile_timeout + worker_timeout:
        raise KbMusaWorkflowError(
            "timeout_seconds must be at least compile_timeout_seconds + "
            f"worker_timeout_seconds ({compile_timeout + worker_timeout:g}s), "
            f"got {timeout:g}s; the official compile/worker limits are never shortened."
        )
    judge_settings = _validated_judge_settings(
        {
            "input_trials": input_trials,
            "warmup": warmup,
            "repeats": repeats,
            "max_jobs": max_jobs,
            "seed": seed,
            "atol": atol,
            "rtol": rtol,
            "boundary_cases": boundary_cases,
        }
    )
    if settings_profile is None:
        settings_label = _settings_profile_label(judge_settings)
    elif settings_profile in KB_MUSA_JUDGE_SETTINGS_PROFILES:
        profile_values = KB_MUSA_JUDGE_SETTINGS_PROFILES[settings_profile]
        if judge_settings != profile_values:
            raise KbMusaWorkflowError(
                f"judge settings do not match the {settings_profile!r} profile: "
                f"got {judge_settings!r}, expected {profile_values!r}."
            )
        settings_label = settings_profile
    elif settings_profile == _SETTINGS_PROFILE_EXPLICIT:
        settings_label = _SETTINGS_PROFILE_EXPLICIT
    else:
        raise KbMusaWorkflowError(
            f"unknown judge settings profile {settings_profile!r}; known profiles are "
            f"{sorted(KB_MUSA_JUDGE_SETTINGS_PROFILES)}."
        )
    if external_device_binding is not None and not isinstance(
        external_device_binding, KbMusaExternalDeviceBinding
    ):
        raise KbMusaWorkflowError(
            "external_device_binding must be a KbMusaExternalDeviceBinding or None."
        )
    expected_runner = _normalise_sha256(expected_runner_sha256, "expected_runner_sha256")
    expected_candidate_eval = _normalise_sha256(
        expected_candidate_eval_sha256, "expected_candidate_eval_sha256"
    )

    kb_path = _absolute_directory(kb_root, "kb_root")
    audit_path = _absolute_file(audit_manifest_path, "reference_audit_manifest")
    output_path = _absolute_path(output_root, "output_root")
    cache_path = _absolute_path(cache_root, "cache_root")
    _validate_output_and_cache(output_path, cache_path, kb_path)

    python_path = _executable_file(python_executable, "judge_python")

    inventory = load_kb_musa_source_inventory(
        kb_path,
        audit_path,
        expected_kb_commit=expected_kb_commit,
        expected_audit_sha256=expected_audit_sha256,
    )
    if Path(inventory.kb_root).resolve() != kb_path:
        raise KbMusaWorkflowError(
            f"inventory.kb_root does not match the explicit --kb-root: "
            f"{inventory.kb_root} != {kb_path}."
        )
    if Path(inventory.audit_manifest_path).resolve() != audit_path:
        raise KbMusaWorkflowError(
            "inventory.audit_manifest_path does not match --reference-audit-manifest: "
            f"{inventory.audit_manifest_path} != {audit_path}."
        )

    task = build_kb_musa_candidate_task(inventory, level, problem_id)
    entry = _entry_for(inventory, level, problem_id)
    if not entry.eligible or entry.audit_status != "supported":
        raise KbMusaWorkflowError(
            f"L{level}/P{problem_id} is not eligible in the bound inventory: "
            f"{entry.exclusion_reason or entry.audit_status!r}."
        )
    if task.level != level or task.problem_id != problem_id:
        raise KbMusaWorkflowError(
            f"candidate TaskSpec has mismatched identity: L{task.level}/P{task.problem_id}."
        )
    if task.benchmark_family != "kb_musa":
        raise KbMusaWorkflowError(
            f"candidate TaskSpec family is {task.benchmark_family!r}, expected 'kb_musa'."
        )
    if task.backend != "musa":
        raise KbMusaWorkflowError(
            f"candidate TaskSpec backend is {task.backend!r}, expected 'musa'."
        )
    if task.source_origin is None:
        raise KbMusaWorkflowError("candidate TaskSpec has no source_origin.")
    if Path(task.source_origin).resolve() != Path(entry.source_path).resolve():
        raise KbMusaWorkflowError(
            "candidate TaskSpec source_origin does not match the bound source file: "
            f"{task.source_origin} != {entry.source_path}."
        )

    runner_path = _absolute_file(
        kb_path / "scripts" / "evaluate_musa_candidate.py", "official runner"
    )
    if not runner_path.is_relative_to(kb_path):
        raise KbMusaWorkflowError(
            f"official runner resolves outside the bound KB-MUSA root: {runner_path}"
        )
    runner_sha = _sha256_file(runner_path)
    if runner_sha != expected_runner:
        raise KbMusaWorkflowError(
            "official runner SHA-256 mismatch: "
            f"expected={expected_runner}, actual={runner_sha}."
        )

    candidate_eval_path = _absolute_file(
        kb_path / "src" / "kernelbench" / "candidate_eval.py",
        "candidate_eval implementation",
    )
    if not candidate_eval_path.is_relative_to(kb_path):
        raise KbMusaWorkflowError(
            "candidate_eval implementation resolves outside the bound KB-MUSA root: "
            f"{candidate_eval_path}"
        )
    candidate_eval_sha = _sha256_file(candidate_eval_path)
    if candidate_eval_sha != expected_candidate_eval:
        raise KbMusaWorkflowError(
            "candidate_eval implementation SHA-256 mismatch: "
            f"expected={expected_candidate_eval}, actual={candidate_eval_sha}."
        )

    return KbMusaBinding(
        inventory=inventory,
        task=task,
        level=level,
        problem_id=problem_id,
        output_root=output_path,
        cache_root=cache_path,
        python_executable=python_path,
        timeout_seconds=timeout,
        compile_timeout_seconds=compile_timeout,
        worker_timeout_seconds=worker_timeout,
        runner_path=runner_path,
        runner_sha256=runner_sha,
        candidate_eval_path=candidate_eval_path,
        candidate_eval_sha256=candidate_eval_sha,
        input_trials=judge_settings["input_trials"],
        warmup=judge_settings["warmup"],
        repeats=judge_settings["repeats"],
        max_jobs=judge_settings["max_jobs"],
        seed=judge_settings["seed"],
        atol=judge_settings["atol"],
        rtol=judge_settings["rtol"],
        boundary_cases=judge_settings["boundary_cases"],
        settings_profile=settings_label,
        external_device_binding=external_device_binding,
    )


class KbMusaEvaluator:
    """KernelWeaver evaluator contract backed by one official KB-MUSA judge run.

    The evaluator is the only place that turns one ``evaluate(task, code,
    config)`` call into one official-judge invocation.  It is deliberately
    stateful for a single run: attempt indices, candidate paths and invocation
    paths are allocated once and kept for the run metadata.
    """

    def __init__(
        self,
        binding: KbMusaBinding,
        *,
        judge_runner: JudgeRunner | None = None,
        allow_cost_log_before_first_judge: bool = False,
    ) -> None:
        if not isinstance(binding, KbMusaBinding):
            raise KbMusaWorkflowError(
                "binding must be a KbMusaBinding produced by prepare_kb_musa_binding."
            )
        if judge_runner is not None and not callable(judge_runner):
            raise KbMusaWorkflowError("judge_runner must be callable or None.")
        self.binding = binding
        self._judge_runner = judge_runner
        self._allow_cost_log_before_first_judge = bool(allow_cost_log_before_first_judge)
        self._attempts: list[dict[str, Any]] = []
        self._attempt_index = 0
        self._output_ready = False
        self._source_entry = _entry_for(
            binding.inventory, binding.level, binding.problem_id
        )
        self._seen_candidates: set[Path] = set()
        self._seen_invocations: set[Path] = set()
        self._binding_record = self._make_binding_record()

    @property
    def output_root(self) -> Path:
        return self.binding.output_root

    @property
    def candidates_dir(self) -> Path:
        return self.binding.output_root / _CANDIDATE_DIR

    @property
    def judge_root(self) -> Path:
        return self.binding.output_root / _JUDGE_DIR

    @property
    def judge_transport(self) -> str:
        """Mark whether the official adapter or an injected test runner was used.

        A production run uses this module's imported :func:`run_kb_musa_judge`.
        The CLI tests replace that module attribute; an explicit ``judge_runner``
        is also an injection.  The marker is provenance only and never upgrades
        the software/hardware evidence level.
        """
        if self._judge_runner is not None:
            return "test_injected"
        return (
            "official_cli"
            if run_kb_musa_judge is _DEFAULT_JUDGE_RUNNER
            else "test_injected"
        )

    def _judge_settings(self) -> dict[str, Any]:
        binding = self.binding
        return {
            "input_trials": binding.input_trials,
            "warmup": binding.warmup,
            "repeats": binding.repeats,
            "max_jobs": binding.max_jobs,
            "seed": binding.seed,
            "atol": binding.atol,
            "rtol": binding.rtol,
            "boundary_cases": binding.boundary_cases,
            "compile_timeout": binding.compile_timeout_seconds,
            "worker_timeout": binding.worker_timeout_seconds,
        }

    def _requested_settings_record(self) -> dict[str, Any]:
        record = self._judge_settings()
        record["profile"] = self.binding.settings_profile
        return record

    @property
    def attempts_path(self) -> Path:
        return self.binding.output_root / _ATTEMPT_FILE

    @property
    def attempts(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._attempts)

    def attempts_sha256(self) -> str | None:
        path = self.attempts_path
        if not path.is_file():
            return None
        return _sha256_file(path)

    def evaluate(
        self,
        task: TaskSpec,
        code: str,
        config: StarkConfig,
    ) -> EvaluationResult:
        """Evaluate exactly one candidate with exactly one official judge call."""
        del config  # measurements belong to the official judge, not StarkConfig
        self._validate_task(task)
        if not isinstance(code, str):
            raise KbMusaWorkflowError("candidate code must be a str.")
        try:
            raw = code.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise KbMusaWorkflowError(
                "candidate code is not encodable as UTF-8; refusing to write it."
            ) from exc
        candidate_sha256 = _candidate_text_sha256(code)
        candidate_sha256_raw = _sha256_bytes(raw)

        self._ensure_output_root()
        self._attempt_index += 1
        attempt = self._attempt_index
        candidate_path = self._write_candidate(attempt, candidate_sha256, raw)
        judge_config = self._judge_config(task, candidate_path)

        started = time.monotonic()
        judge: KbMusaJudgeResult
        try:
            runner: JudgeRunner = (
                self._judge_runner if self._judge_runner is not None else run_kb_musa_judge
            )
            judge = runner(judge_config)
        except Exception as exc:
            duration = time.monotonic() - started
            record = self._base_record(
                attempt, candidate_path, candidate_sha256, candidate_sha256_raw, raw
            )
            record["judge"] = None
            record["duration_seconds"] = round(duration, 6)
            record["judge_error"] = {
                "type": type(exc).__name__,
                "message": str(exc),
            }
            self._append_record(record)
            raise KbMusaWorkflowError(
                f"KB-MUSA judge invocation failed for attempt {attempt}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        duration = time.monotonic() - started

        try:
            self._validate_judge_result(judge, candidate_path, candidate_sha256)
            evaluation = kb_musa_judge_to_evaluation_result(judge)
        except Exception as exc:
            record = self._base_record(
                attempt, candidate_path, candidate_sha256, candidate_sha256_raw, raw
            )
            record["judge"] = self._judge_record(judge)
            record["duration_seconds"] = round(duration, 6)
            record["adapter_error"] = f"{type(exc).__name__}: {exc}"
            self._append_record(record)
            if isinstance(exc, KbMusaWorkflowError):
                raise
            raise KbMusaWorkflowError(
                f"could not map the official judge result for attempt {attempt}: {exc}"
            ) from exc

        record = self._base_record(
            attempt, candidate_path, candidate_sha256, candidate_sha256_raw, raw
        )
        record["judge"] = self._judge_record(judge)
        record["duration_seconds"] = round(duration, 6)
        record["evaluation"] = self._evaluation_record(evaluation)
        self._append_record(record)
        return evaluation

    def _validate_task(self, task: TaskSpec) -> None:
        if not isinstance(task, TaskSpec):
            raise KbMusaWorkflowError("task must be a KernelWeaver TaskSpec.")
        if task.name != self.binding.task.name:
            raise KbMusaWorkflowError(
                f"task name {task.name!r} does not match the bound task "
                f"{self.binding.task.name!r}."
            )
        if task.level != self.binding.level or task.problem_id != self.binding.problem_id:
            raise KbMusaWorkflowError(
                f"task identity L{task.level}/P{task.problem_id} does not match the bound "
                f"L{self.binding.level}/P{self.binding.problem_id}."
            )
        if task.benchmark_family != "kb_musa":
            raise KbMusaWorkflowError(
                f"task.benchmark_family must be 'kb_musa', got {task.benchmark_family!r}."
            )
        if task.backend != "musa":
            raise KbMusaWorkflowError(
                f"task.backend must be 'musa', got {task.backend!r}."
            )

    def _ensure_output_root(self) -> None:
        if self._output_ready:
            return
        root = self.binding.output_root
        try:
            if root.exists():
                if not root.is_dir():
                    raise KbMusaWorkflowError(
                        f"output_root exists but is not a directory: {root}"
                    )
                entries = list(root.iterdir())
                cost_log_only = (
                    self._allow_cost_log_before_first_judge
                    and len(entries) == 1
                    and entries[0].name == "cost_http.jsonl"
                    and entries[0].is_file()
                    and not entries[0].is_symlink()
                )
                if entries and not cost_log_only:
                    raise KbMusaWorkflowError(
                        f"output directory already exists and is not empty: {root}; "
                        "run-kb-musa never overwrites an earlier run"
                    )
            else:
                root.mkdir(parents=True, exist_ok=True)
            self.candidates_dir.mkdir(parents=True, exist_ok=True)
            self.judge_root.mkdir(parents=True, exist_ok=True)
        except KbMusaWorkflowError:
            raise
        except OSError as exc:
            raise KbMusaWorkflowError(
                f"could not create the KB-MUSA run output directories under {root}: {exc}"
            ) from exc
        self._output_ready = True

    def _write_candidate(self, attempt: int, sha256: str, raw: bytes) -> Path:
        for index in range(_INVOCATION_ATTEMPTS):
            if index == 0:
                name = f"attempt-{attempt:04d}-{sha256[:12]}.py"
            else:
                name = f"attempt-{attempt:04d}-{uuid.uuid4().hex}.py"
            path = self.candidates_dir / name
            try:
                with path.open("xb") as handle:
                    handle.write(raw)
                    handle.flush()
                    os.fsync(handle.fileno())
            except FileExistsError:
                continue
            except OSError as exc:
                raise KbMusaWorkflowError(
                    f"could not write the attempt {attempt} candidate file: {path}: {exc}"
                ) from exc
            resolved = path.resolve()
            self._seen_candidates.add(resolved)
            return resolved
        raise KbMusaWorkflowError(
            f"could not allocate a fresh candidate path for attempt {attempt} under "
            f"{self.candidates_dir}."
        )

    def _judge_config(self, task: TaskSpec, candidate_path: Path) -> KbMusaJudgeConfig:
        binding = self.binding
        return KbMusaJudgeConfig(
            inventory=binding.inventory,
            task=task,
            level=binding.level,
            problem_id=binding.problem_id,
            candidate_path=candidate_path,
            output_root=self.judge_root,
            cache_root=binding.cache_root,
            python_executable=binding.python_executable,
            timeout_seconds=binding.timeout_seconds,
            expected_runner_sha256=binding.runner_sha256,
            expected_candidate_eval_sha256=binding.candidate_eval_sha256,
            compile_timeout_seconds=binding.compile_timeout_seconds,
            worker_timeout_seconds=binding.worker_timeout_seconds,
            input_trials=binding.input_trials,
            warmup=binding.warmup,
            repeats=binding.repeats,
            max_jobs=binding.max_jobs,
            seed=binding.seed,
            atol=binding.atol,
            rtol=binding.rtol,
            boundary_cases=binding.boundary_cases,
        )

    def _validate_judge_result(
        self,
        judge: KbMusaJudgeResult,
        candidate_path: Path,
        candidate_sha256: str,
    ) -> None:
        if not isinstance(judge, KbMusaJudgeResult):
            raise KbMusaWorkflowError(
                "judge_runner must return a KbMusaJudgeResult."
            )
        binding = self.binding
        inventory = binding.inventory
        entry = self._source_entry
        problems: list[str] = []

        def require(condition: bool, message: str) -> None:
            if not condition:
                problems.append(message)

        def same_path(left: Any, right: Any) -> bool:
            return Path(left).resolve() == Path(right).resolve()

        require(judge.level == binding.level, "level does not match the binding")
        require(
            judge.problem_id == binding.problem_id,
            "problem_id does not match the binding",
        )
        require(
            judge.kb_commit == inventory.kb_commit,
            "kb_commit does not match the bound inventory",
        )
        require(
            same_path(judge.kb_root, inventory.kb_root),
            "kb_root does not match the bound inventory",
        )
        require(
            same_path(judge.task_manifest_path, inventory.task_manifest_path),
            "task_manifest_path does not match the bound inventory",
        )
        require(
            judge.task_manifest_sha256 == inventory.task_manifest_sha256,
            "task_manifest_sha256 does not match the bound inventory",
        )
        require(
            same_path(judge.audit_manifest_path, inventory.audit_manifest_path),
            "audit_manifest_path does not match the bound inventory",
        )
        require(
            judge.audit_manifest_sha256 == inventory.audit_manifest_sha256,
            "audit_manifest_sha256 does not match the bound inventory",
        )
        require(
            same_path(judge.source_path, entry.source_path),
            "source_path does not match the bound inventory",
        )
        require(
            judge.source_sha256 == entry.source_sha256,
            "source_sha256 does not match the bound inventory",
        )
        require(
            same_path(judge.runner_path, binding.runner_path),
            "runner_path does not match the binding",
        )
        require(
            judge.runner_sha256 == binding.runner_sha256,
            "runner_sha256 does not match the binding",
        )
        require(
            same_path(judge.candidate_eval_path, binding.candidate_eval_path),
            "candidate_eval_path does not match the binding",
        )
        require(
            judge.candidate_eval_sha256 == binding.candidate_eval_sha256,
            "candidate_eval_sha256 does not match the binding",
        )
        require(
            same_path(judge.candidate_path, candidate_path),
            "candidate_path is not this attempt's candidate",
        )
        require(
            judge.candidate_sha256 == candidate_sha256,
            "candidate_sha256 is not this attempt's candidate",
        )
        require(
            same_path(judge.output_root, self.judge_root),
            "judge output_root is not this run's judge root",
        )
        require(
            same_path(judge.cache_root, binding.cache_root),
            "cache_root is not this run's cache root",
        )
        require(
            math.isclose(judge.timeout_seconds, binding.timeout_seconds, rel_tol=0.0, abs_tol=1e-9),
            "timeout_seconds does not match the binding",
        )
        require(
            math.isclose(
                judge.compile_timeout_seconds,
                binding.compile_timeout_seconds,
                rel_tol=0.0,
                abs_tol=1e-9,
            ),
            "compile_timeout_seconds does not match the binding",
        )
        require(
            math.isclose(
                judge.worker_timeout_seconds,
                binding.worker_timeout_seconds,
                rel_tol=0.0,
                abs_tol=1e-9,
            ),
            "worker_timeout_seconds does not match the binding",
        )

        expected_settings = self._judge_settings()
        require(
            judge.requested_settings == expected_settings,
            "requested_settings does not match the binding",
        )
        if judge.passed:
            require(
                judge.settings_verified is True,
                "a passed judge must verify the official settings echo",
            )
            official_settings = judge.official_settings
            require(
                isinstance(official_settings, dict),
                "a passed judge must carry the official settings object",
            )
            if isinstance(official_settings, dict):
                for key in (
                    "input_trials",
                    "warmup",
                    "repeats",
                    "max_jobs",
                    "seed",
                    "atol",
                    "rtol",
                    "compile_timeout",
                    "worker_timeout",
                ):
                    if key not in official_settings:
                        problems.append(
                            f"official settings.{key} is missing from a passed judge"
                        )
                        continue
                    value = official_settings[key]
                    if isinstance(value, bool) or not isinstance(value, (int, float)):
                        problems.append(
                            f"official settings.{key} is not numeric: {value!r}"
                        )
                        continue
                    if key in ("atol", "rtol", "compile_timeout", "worker_timeout"):
                        if not math.isfinite(float(value)) or float(value) != float(
                            expected_settings[key]
                        ):
                            problems.append(
                                f"official settings.{key} does not match the binding"
                            )
                    elif type(value) is not int or value != expected_settings[key]:
                        problems.append(
                            f"official settings.{key} does not match the binding"
                        )
                if (
                    "boundary_cases" in official_settings
                    and official_settings["boundary_cases"]
                    is not expected_settings["boundary_cases"]
                ):
                    problems.append(
                        "official settings.boundary_cases does not match the binding"
                    )

        invocation_dir = Path(judge.invocation_dir).resolve()
        judge_root = self.judge_root.resolve()
        require(
            invocation_dir != judge_root and invocation_dir.is_relative_to(judge_root),
            "invocation_dir is not a fresh directory under this run's judge root",
        )
        result_path = Path(judge.result_path).resolve()
        require(
            result_path.parent == invocation_dir,
            "result_path is not inside this invocation directory",
        )
        require(
            invocation_dir not in self._seen_invocations,
            "invocation_dir was already used by an earlier attempt",
        )
        if problems:
            raise KbMusaWorkflowError(
                "official judge result does not bind this invocation: " + "; ".join(problems)
            )
        self._seen_invocations.add(invocation_dir)

    def _make_binding_record(self) -> dict[str, Any]:
        binding = self.binding
        entry = self._source_entry
        return {
            "kb_root": str(binding.inventory.kb_root),
            "kb_commit": binding.inventory.kb_commit,
            "task_manifest_path": str(binding.inventory.task_manifest_path),
            "task_manifest_sha256": binding.inventory.task_manifest_sha256,
            "audit_manifest_path": str(binding.inventory.audit_manifest_path),
            "audit_manifest_sha256": binding.inventory.audit_manifest_sha256,
            "source_path": str(entry.source_path),
            "source_sha256": entry.source_sha256,
            "runner_path": str(binding.runner_path),
            "runner_sha256": binding.runner_sha256,
            "candidate_eval_path": str(binding.candidate_eval_path),
            "candidate_eval_sha256": binding.candidate_eval_sha256,
            "judge_settings_profile": binding.settings_profile,
            "requested_judge_settings": self._judge_settings(),
            "external_device_binding": (
                None
                if binding.external_device_binding is None
                else binding.external_device_binding.as_record()
            ),
        }

    def _base_record(
        self,
        attempt: int,
        candidate_path: Path,
        candidate_sha256: str,
        candidate_sha256_raw: str,
        raw: bytes,
    ) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "attempt": attempt,
            "recorded_at": _utc_now(),
            "level": self.binding.level,
            "problem_id": self.binding.problem_id,
            "candidate_path": str(candidate_path),
            "candidate_sha256": candidate_sha256,
            "candidate_bytes": len(raw),
            "candidate_sha256_raw": candidate_sha256_raw,
            "judge_transport": self.judge_transport,
            "requested_settings": self._requested_settings_record(),
            "binding": dict(self._binding_record),
        }

    @staticmethod
    def _evaluation_record(evaluation: EvaluationResult) -> dict[str, Any]:
        return {
            "compile_ok": evaluation.compile_ok,
            "correct": evaluation.correct,
            "runtime": evaluation.runtime,
            "score": evaluation.score,
            "score_is_infinite": not math.isfinite(evaluation.score),
            "failure_stage": evaluation.failure_stage,
            "failure_type": evaluation.failure_type,
            "reference_runtime": evaluation.reference_runtime,
            "speedup": evaluation.speedup,
            "reference_runtimes": dict(evaluation.reference_runtimes),
            "speedups": dict(evaluation.speedups),
            "primary_reference": evaluation.primary_reference,
            "logs": list(evaluation.logs),
        }

    def _judge_record(self, judge: KbMusaJudgeResult) -> dict[str, Any]:
        return {
            "passed": judge.passed,
            "compile_ok": judge.compile_ok,
            "failure_stage": judge.failure_stage,
            "failure_type": judge.failure_type,
            "contract_errors": list(judge.contract_errors),
            "official_status": judge.official_status,
            "official_failure_stage": judge.official_failure_stage,
            "official_failure_type": judge.official_failure_type,
            "official_failure_message": judge.official_failure_message,
            "level": judge.level,
            "problem_id": judge.problem_id,
            "kb_root": str(judge.kb_root),
            "kb_commit": judge.kb_commit,
            "task_manifest_path": str(judge.task_manifest_path),
            "task_manifest_sha256": judge.task_manifest_sha256,
            "audit_manifest_path": str(judge.audit_manifest_path),
            "audit_manifest_sha256": judge.audit_manifest_sha256,
            "runner_path": str(judge.runner_path),
            "runner_sha256": judge.runner_sha256,
            "candidate_eval_path": str(judge.candidate_eval_path),
            "candidate_eval_sha256": judge.candidate_eval_sha256,
            "source_path": str(judge.source_path),
            "source_sha256": judge.source_sha256,
            "candidate_path": str(judge.candidate_path),
            "candidate_sha256": judge.candidate_sha256,
            "output_root": str(judge.output_root),
            "cache_root": str(judge.cache_root),
            "invocation_dir": str(judge.invocation_dir),
            "result_path": str(judge.result_path),
            "command": list(judge.command),
            "cwd": str(judge.cwd),
            "child_pythonpath": judge.child_pythonpath,
            "timeout_seconds": judge.timeout_seconds,
            "compile_timeout_seconds": judge.compile_timeout_seconds,
            "worker_timeout_seconds": judge.worker_timeout_seconds,
            "requested_settings": judge.requested_settings,
            "official_settings": judge.official_settings,
            "settings_verified": judge.settings_verified,
            "boundary_cases_reported": judge.boundary_cases_reported,
            "judge_transport": self.judge_transport,
            "returncode": judge.returncode,
            "timed_out": judge.timed_out,
            "duration_seconds": judge.duration_seconds,
            "report_sha256": judge.report_sha256,
            "stdout_tail": judge.stdout_tail,
            "stderr_tail": judge.stderr_tail,
            "official_result": judge.official_result,
            "official_runtime": judge.official_runtime,
            "reference_median_event_ms": judge.reference_median_event_ms,
            "candidate_median_event_ms": judge.candidate_median_event_ms,
            "speedup": judge.speedup,
            "custom_op_call_count": judge.custom_op_call_count,
        }

    def _append_record(self, record: dict[str, Any]) -> None:
        payload = _json_sanitise(record)
        try:
            line = json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise KbMusaWorkflowError(
                f"attempt {record.get('attempt')} provenance is not JSON serialisable: {exc}"
            ) from exc
        path = self.attempts_path
        try:
            with path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(line + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        except OSError as exc:
            raise KbMusaWorkflowError(
                f"could not append the attempt provenance to {path}: {exc}"
            ) from exc
        self._attempts.append(payload)


def build_kb_musa_direct_result(
    task: TaskSpec,
    config: StarkConfig,
    code: str,
    evaluation: EvaluationResult,
) -> RunResult:
    """Build the one-node RunResult for an explicitly supplied candidate."""
    if not isinstance(task, TaskSpec):
        raise KbMusaWorkflowError("task must be a KernelWeaver TaskSpec.")
    if not isinstance(config, StarkConfig):
        raise KbMusaWorkflowError("config must be a StarkConfig.")
    if not isinstance(code, str):
        raise KbMusaWorkflowError("candidate code must be a str.")
    if not isinstance(evaluation, EvaluationResult):
        raise KbMusaWorkflowError("evaluation must be an EvaluationResult.")
    node = _evaluation_to_root_node(code, evaluation)
    node.origin = "candidate"
    stats = _new_stats()
    _record_failure(stats, evaluation)
    stats["direct_candidate"] = True
    return RunResult(
        task_name=task.name,
        config=config,
        best_node_id="root",
        leaderboard=["root"] if evaluation.correct else [],
        nodes={"root": node},
        selection_history=[],
        stats=stats,
        benchmark_family=task.benchmark_family,
        level=task.level,
        problem_id=task.problem_id,
        backend=task.backend,
        source_origin=task.source_origin,
        source_root=task.source_root,
        workflow="kb-musa-direct",
        run_profile=config.run_profile,
        search_profile=config.search_profile,
        evaluator_profile=config.evaluator_profile,
        measurement_profile=config.measurement_profile,
        preset=config.preset,
        evaluation_profile=config.evaluation_profile,
        kernelbench_evaluator=config.kernelbench_evaluator,
        grounded_regions=list(task.grounded_regions),
        semantic_profile=task.semantic_profile,
        reference_runtimes=dict(node.reference_runtimes),
        speedups=dict(node.speedups),
        primary_reference=node.primary_reference,
    )


def _attempt_summary(record: dict[str, Any]) -> dict[str, Any]:
    judge = record.get("judge") if isinstance(record.get("judge"), dict) else {}
    evaluation = (
        record.get("evaluation") if isinstance(record.get("evaluation"), dict) else {}
    )
    return {
        "attempt": record.get("attempt"),
        "candidate_path": record.get("candidate_path"),
        "candidate_sha256": record.get("candidate_sha256"),
        "passed": judge.get("passed"),
        "compile_ok": judge.get("compile_ok"),
        "correct": evaluation.get("correct"),
        "score": evaluation.get("score"),
        "score_is_infinite": evaluation.get("score_is_infinite"),
        "failure_stage": judge.get("failure_stage"),
        "failure_type": judge.get("failure_type"),
        "official_status": judge.get("official_status"),
        "official_failure_stage": judge.get("official_failure_stage"),
        "official_failure_type": judge.get("official_failure_type"),
        "requested_settings": judge.get("requested_settings"),
        "official_settings": judge.get("official_settings"),
        "official_runtime": judge.get("official_runtime"),
        "settings_verified": judge.get("settings_verified"),
        "boundary_cases_reported": judge.get("boundary_cases_reported"),
        "judge_transport": judge.get("judge_transport"),
        "command": judge.get("command"),
        "invocation_dir": judge.get("invocation_dir"),
        "result_path": judge.get("result_path"),
        "report_sha256": judge.get("report_sha256"),
        "returncode": judge.get("returncode"),
        "timed_out": judge.get("timed_out"),
        "reference_median_event_ms": judge.get("reference_median_event_ms"),
        "candidate_median_event_ms": judge.get("candidate_median_event_ms"),
        "speedup": judge.get("speedup"),
        "adapter_error": record.get("adapter_error"),
        "judge_error": record.get("judge_error"),
    }


def build_kb_musa_run_meta(
    *,
    binding: KbMusaBinding,
    result: RunResult,
    config: StarkConfig,
    evaluator: KbMusaEvaluator,
    workflow: str,
    direct_candidate: bool,
    provider_info: dict[str, Any] | None = None,
    tokens: dict[str, Any] | None = None,
    cost_cny: float | None = None,
    started_at: str,
    finished_at: str,
    wall_clock_seconds: float,
    argv: list[str] | tuple[str, ...],
    candidate_input: str | None = None,
    host: dict[str, Any] | None = None,
    memory_profile: str | None = None,
) -> dict[str, Any]:
    """Build the KB-MUSA ``run_meta`` block persisted beside ``run.json``."""
    if not isinstance(binding, KbMusaBinding):
        raise KbMusaWorkflowError("binding must be a KbMusaBinding.")
    if not isinstance(result, RunResult):
        raise KbMusaWorkflowError("result must be a RunResult.")
    if not isinstance(config, StarkConfig):
        raise KbMusaWorkflowError("config must be a StarkConfig.")
    if not isinstance(evaluator, KbMusaEvaluator):
        raise KbMusaWorkflowError("evaluator must be a KbMusaEvaluator.")
    entry = _entry_for(binding.inventory, binding.level, binding.problem_id)
    attempts = list(evaluator.attempts)
    provider = dict(provider_info or {})
    host_info = dict(host or {})
    host_info.setdefault("hostname", socket.gethostname())
    host_info.setdefault("platform", platform.platform())
    host_info.setdefault("python", sys.version.split()[0])
    host_info.setdefault("framework_commit", None)
    host_info.setdefault("framework_dirty", None)
    best_node = result.nodes.get(result.best_node_id)
    return {
        "schema_version": 1,
        "entrypoint": "run-kb-musa",
        "benchmark_family": "kb_musa",
        "task_name": result.task_name,
        "level": result.level,
        "problem_id": result.problem_id,
        "backend": result.backend,
        "kb_root": str(binding.inventory.kb_root),
        "kb_commit": binding.inventory.kb_commit,
        "task_manifest_path": str(binding.inventory.task_manifest_path),
        "task_manifest_sha256": binding.inventory.task_manifest_sha256,
        "audit_manifest_path": str(binding.inventory.audit_manifest_path),
        "audit_manifest_sha256": binding.inventory.audit_manifest_sha256,
        "source_path": str(entry.source_path),
        "source_sha256": entry.source_sha256,
        "runner_path": str(binding.runner_path),
        "runner_sha256": binding.runner_sha256,
        "candidate_eval_path": str(binding.candidate_eval_path),
        "candidate_eval_sha256": binding.candidate_eval_sha256,
        "official_judge_cli": str(binding.runner_path),
        "judge_output_root": str(evaluator.judge_root),
        "cache_root": str(binding.cache_root),
        "judge_python": str(binding.python_executable),
        "timeouts": {
            "outer_seconds": binding.timeout_seconds,
            "compile_seconds": binding.compile_timeout_seconds,
            "worker_seconds": binding.worker_timeout_seconds,
        },
        "requested_settings": {
            "profile": binding.settings_profile,
            "input_trials": binding.input_trials,
            "warmup": binding.warmup,
            "repeats": binding.repeats,
            "max_jobs": binding.max_jobs,
            "seed": binding.seed,
            "atol": binding.atol,
            "rtol": binding.rtol,
            "boundary_cases": binding.boundary_cases,
            "compile_timeout": binding.compile_timeout_seconds,
            "worker_timeout": binding.worker_timeout_seconds,
            "outer_timeout": binding.timeout_seconds,
        },
        "judge_transport": evaluator.judge_transport,
        "external_device_binding": (
            None
            if binding.external_device_binding is None
            else binding.external_device_binding.as_record()
        ),
        "workflow": workflow,
        "direct_candidate": bool(direct_candidate),
        "candidate_input": candidate_input,
        "attempts_budget": int(config.max_attempts),
        "run_profile": config.run_profile,
        "search_profile": config.search_profile,
        "evaluator_profile": config.evaluator_profile,
        "measurement_profile": config.measurement_profile,
        "memory_profile": memory_profile,
        "attempts": {
            "count": len(attempts),
            "path": str(evaluator.attempts_path),
            "path_exists": evaluator.attempts_path.is_file(),
            "sha256": evaluator.attempts_sha256(),
            "records": [_attempt_summary(record) for record in attempts],
        },
        "judge": {
            "adapter": "KW-KBM-03 kb_musa_judge",
            "primary_reference": PRIMARY_REFERENCE,
            "retention": (
                "one fresh invocation-* directory and one fresh candidate file per attempt; "
                "result.json, report sha256 and stdout/stderr tails are kept"
            ),
            "legacy_77_package_judge": False,
        },
        "isolation": {
            "old_77_package_evaluator_used": False,
            "musa_task_loader_used": False,
            "kernelbench_paper_evaluator_used": False,
            "old_musa_judge_used": False,
            "b_library_task_used": False,
            "merged_with_old_run_musa_results": False,
        },
        "evidence": {
            "scope": "software_contract_only",
            "hardware": "hardware_pending",
            "device_identity": (
                "not_recorded"
                if binding.external_device_binding is None
                else "external_claim_unverified"
            ),
            "external_device_binding_sha256": (
                None
                if binding.external_device_binding is None
                else binding.external_device_binding.file_sha256
            ),
            "judge_transport": evaluator.judge_transport,
            "correctness_source": PRIMARY_REFERENCE,
            "speed_source": PRIMARY_REFERENCE,
            "note": (
                "This entrypoint preserves official-judge provenance and never synthesizes "
                "device identity, correctness or speed from logs, stdout or an old "
                "torch_eager fallback. An optional --device-binding-file is recorded only "
                "as external_claim_unverified; it is not a self-validating device proof. "
                "No hardware evidence is produced by fake provider/fake judge tests, and a "
                "passed official CLI result stays hardware_pending until Codex independently "
                "checks the current device instance, snapshot, process and report SHA."
            ),
        },
        "provider": provider,
        "model": provider.get("model"),
        "model_invoked": bool(not direct_candidate and provider.get("model")),
        "provider_invoked": not direct_candidate,
        "route": {
            "provider_name": config.provider_name,
            "agent_provider_profile": config.agent_provider_profile,
            "plan_provider": config.plan_provider,
            "code_provider": config.code_provider,
            "debug_provider": config.debug_provider,
            "search_provider": config.search_provider,
        },
        "tokens": dict(tokens or {}),
        "cost_cny": cost_cny,
        "started_at": started_at,
        "finished_at": finished_at,
        "wall_clock_seconds": wall_clock_seconds,
        "hostname": host_info.get("hostname"),
        "platform": host_info.get("platform"),
        "python": host_info.get("python"),
        "framework": "kernelweaver",
        "framework_commit": host_info.get("framework_commit"),
        "framework_dirty": host_info.get("framework_dirty"),
        "argv": [str(item) for item in argv],
        "submitted_node_id": result.best_node_id,
        "submitted_is_root": result.best_node_id == "root",
        "submission_reason": result.stats.get("submission_reason"),
        "best_status": None if best_node is None else best_node.status,
        "reference_runtimes": dict(result.reference_runtimes),
        "speedups": dict(result.speedups),
        "primary_reference": result.primary_reference,
        "hardware_pending": True,
    }


def load_kb_musa_judge_attempts(
    path: str | Path,
) -> list[dict[str, Any]]:
    """Re-read and order-check ``judge_attempts.jsonl`` for one run."""
    raw = Path(path)
    if raw.is_dir():
        raw = raw / _ATTEMPT_FILE
    if not raw.is_file():
        raise KbMusaWorkflowError(f"KB-MUSA attempt provenance does not exist: {raw}")
    try:
        text = raw.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise KbMusaWorkflowError(
            f"could not read KB-MUSA attempt provenance {raw}: {exc}"
        ) from exc
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise KbMusaWorkflowError(
                f"invalid JSON on line {line_number} of {raw}: {exc}"
            ) from exc
        if not isinstance(payload, dict):
            raise KbMusaWorkflowError(
                f"line {line_number} of {raw} is not a JSON object."
            )
        if "attempt" not in payload:
            raise KbMusaWorkflowError(
                f"line {line_number} of {raw} has no 'attempt' field."
            )
        records.append(payload)
    for expected, record in enumerate(records, start=1):
        if record.get("attempt") != expected:
            raise KbMusaWorkflowError(
                f"attempt provenance order is broken in {raw}: expected {expected}, "
                f"got {record.get('attempt')!r}."
            )
    return records
