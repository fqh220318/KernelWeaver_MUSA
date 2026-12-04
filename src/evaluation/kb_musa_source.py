"""Fail-closed source inventory for one explicit colleague KB-MUSA checkout.

The module binds a KB-MUSA checkout to one external reference-audit manifest.
It verifies the checkout's Git HEAD, ``docs/task_manifest.json``, every source
file hash, the audit manifest's raw-byte hash, completeness flag and per-task
records, then statically parses all 250 problems through KernelWeaver's
KernelBench loader to prove the loader selects exactly the manifest file.

The audit ``status``/``fallback_check`` fields are the only compatibility
input.  ``docs/task_manifest.json.reference_status`` is deliberately ignored:
it is not an evaluated compatibility verdict.

This is a read-only input gate.  It does not execute or import problem files,
``torch_musa``, the old ``kernelbench.eval`` module, a judge, a model API or a
device runtime.  It does not write to the checkout or the audit manifest.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from ..core.loader import KernelBenchLoader

__all__ = [
    "KbMusaSourceError",
    "KbMusaSourceInventory",
    "KbMusaSourceTask",
    "load_kb_musa_source_inventory",
]


class KbMusaSourceError(RuntimeError):
    """Raised when the KB-MUSA source/audit binding cannot be proven."""


@dataclass(frozen=True, slots=True)
class KbMusaSourceTask:
    """One audited KernelBench source file from the KB-MUSA checkout."""

    level: int
    problem_id: int
    source_path: Path
    source_sha256: str
    audit_status: str
    eligible: bool
    exclusion_reason: str | None = None


@dataclass(frozen=True, slots=True)
class KbMusaSourceInventory:
    """The complete, reviewed input inventory plus its eligibility queues."""

    kb_root: Path
    kb_commit: str
    task_manifest_path: Path
    task_manifest_sha256: str
    audit_manifest_path: Path
    audit_manifest_sha256: str
    tasks: tuple[KbMusaSourceTask, ...]
    eligible_tasks: tuple[KbMusaSourceTask, ...]
    excluded_tasks: tuple[KbMusaSourceTask, ...]


_EXPECTED_TASK_COUNT = 250
_EXPECTED_LEVEL_COUNTS = {1: 100, 2: 100, 3: 50}

_SUPPORTED = "supported"
_UNSUPPORTED = "unsupported"
_FALLBACK_CLEAN = "no_observed_cpu_fallback"
_FALLBACK_CPU_WORK = "cpu_work_observed"

_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_TASK_FIELDS = ("level", "problem_id", "path", "source_sha256")
_AUDIT_FIELDS = ("level", "problem_id", "status", "source_sha256", "fallback_check")


@dataclass(frozen=True, slots=True)
class _ManifestTask:
    level: int
    problem_id: int
    relative_path: str
    source_path: Path
    source_sha256: str


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalise_commit(value: str, label: str) -> str:
    if not isinstance(value, str):
        raise KbMusaSourceError(f"{label} must be a 40-character hexadecimal commit.")
    commit = value.strip().lower()
    if not _COMMIT_RE.fullmatch(commit):
        raise KbMusaSourceError(f"{label} must be a 40-character hexadecimal commit, got {value!r}.")
    return commit


def _normalise_sha256(value: str, label: str) -> str:
    if not isinstance(value, str):
        raise KbMusaSourceError(f"{label} must be a 64-character hexadecimal SHA-256.")
    digest = value.strip().lower()
    if not _SHA256_RE.fullmatch(digest):
        raise KbMusaSourceError(f"{label} must be a 64-character hexadecimal SHA-256, got {value!r}.")
    return digest


def _read_json(path: Path, label: str) -> tuple[bytes, Any]:
    if not path.is_file():
        raise KbMusaSourceError(f"{label} does not exist or is not a regular file: {path}")
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise KbMusaSourceError(f"Could not read {label}: {path}: {exc}") from exc
    try:
        document = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise KbMusaSourceError(f"{label} is not valid UTF-8 JSON: {path}: {exc}") from exc
    return raw, document


def _run_git(root: Path, arguments: list[str], label: str) -> str:
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), *arguments],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except FileNotFoundError as exc:
        raise KbMusaSourceError("git executable is required to verify the KB-MUSA checkout HEAD.") from exc
    except subprocess.TimeoutExpired as exc:
        raise KbMusaSourceError(f"git {label} timed out for {root}.") from exc
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise KbMusaSourceError(f"git {label} failed for {root}: {detail or 'no output'}")
    return completed.stdout.strip()


def _verify_git_head(root: Path, expected_commit: str) -> str:
    head = _run_git(root, ["rev-parse", "HEAD"], "rev-parse HEAD").lower()
    if not _COMMIT_RE.fullmatch(head):
        raise KbMusaSourceError(f"git rev-parse HEAD returned an invalid commit for {root}: {head!r}")
    toplevel = _run_git(root, ["rev-parse", "--show-toplevel"], "rev-parse --show-toplevel")
    if not toplevel:
        raise KbMusaSourceError(f"git could not determine the repository root for {root}.")
    toplevel_path = Path(toplevel).resolve()
    if toplevel_path != root:
        raise KbMusaSourceError(
            f"kb_root is not the Git repository root: kb_root={root}, repository={toplevel_path}"
        )
    if head != expected_commit:
        raise KbMusaSourceError(
            f"KB-MUSA checkout HEAD mismatch: expected {expected_commit}, actual {head}."
        )
    return head


def _resolve_task_path(root: Path, level: int, problem_id: int, relative_path: Any) -> Path:
    if not isinstance(relative_path, str) or not relative_path:
        raise KbMusaSourceError(f"L{level}/P{problem_id} has an empty or non-string task path.")
    if "\\" in relative_path:
        raise KbMusaSourceError(f"L{level}/P{problem_id} task path must use POSIX separators: {relative_path!r}")
    pure = PurePosixPath(relative_path)
    if pure.is_absolute():
        raise KbMusaSourceError(f"L{level}/P{problem_id} task path must be relative: {relative_path!r}")
    if any(part in ("", ".", "..") for part in pure.parts):
        raise KbMusaSourceError(f"L{level}/P{problem_id} task path escapes or is non-canonical: {relative_path!r}")
    expected_parent = ("KernelBench", f"level{level}")
    if len(pure.parts) != 3 or pure.parts[:2] != expected_parent:
        raise KbMusaSourceError(
            f"L{level}/P{problem_id} task path is not under KernelBench/level{level}: {relative_path!r}"
        )
    filename = pure.parts[2]
    if not filename.startswith(f"{problem_id}_") or not filename.endswith(".py"):
        raise KbMusaSourceError(
            f"L{level}/P{problem_id} task path does not match its problem id/source role: {relative_path!r}"
        )
    resolved = (root / pure).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise KbMusaSourceError(
            f"L{level}/P{problem_id} task path escapes the KB-MUSA checkout: {relative_path!r}"
        ) from exc
    if not resolved.is_file():
        raise KbMusaSourceError(f"L{level}/P{problem_id} source file is missing: {resolved}")
    return resolved


def _parse_task_manifest(root: Path, raw: bytes, document: Any) -> tuple[str, list[_ManifestTask]]:
    if not isinstance(document, dict):
        raise KbMusaSourceError("docs/task_manifest.json must contain a JSON object.")
    entries = document.get("tasks")
    if not isinstance(entries, list):
        raise KbMusaSourceError("docs/task_manifest.json must contain a 'tasks' list.")
    if len(entries) != _EXPECTED_TASK_COUNT:
        raise KbMusaSourceError(
            f"docs/task_manifest.json must contain exactly {_EXPECTED_TASK_COUNT} tasks, got {len(entries)}."
        )

    tasks: list[_ManifestTask] = []
    seen_keys: set[tuple[int, int]] = set()
    seen_paths: set[Path] = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise KbMusaSourceError(f"docs/task_manifest.json task #{index} is not a JSON object.")
        missing = [field for field in _TASK_FIELDS if field not in entry]
        if missing:
            raise KbMusaSourceError(
                f"docs/task_manifest.json task #{index} is missing fields: {', '.join(missing)}"
            )
        level = entry["level"]
        problem_id = entry["problem_id"]
        if type(level) is not int or level not in _EXPECTED_LEVEL_COUNTS:
            raise KbMusaSourceError(f"docs/task_manifest.json task #{index} has invalid level: {level!r}")
        if type(problem_id) is not int or problem_id <= 0:
            raise KbMusaSourceError(
                f"docs/task_manifest.json task #{index} has invalid problem_id: {problem_id!r}"
            )
        key = (level, problem_id)
        if key in seen_keys:
            raise KbMusaSourceError(f"docs/task_manifest.json contains duplicate task L{level}/P{problem_id}.")
        seen_keys.add(key)
        source_sha256 = _normalise_sha256(
            entry["source_sha256"], f"docs/task_manifest.json L{level}/P{problem_id} source_sha256"
        )
        source_path = _resolve_task_path(root, level, problem_id, entry["path"])
        if source_path in seen_paths:
            raise KbMusaSourceError(
                f"docs/task_manifest.json maps multiple tasks to one source file: {source_path}"
            )
        seen_paths.add(source_path)
        actual_sha256 = _sha256_file(source_path)
        if actual_sha256 != source_sha256:
            raise KbMusaSourceError(
                f"KB-MUSA source hash mismatch for L{level}/P{problem_id} ({source_path}): "
                f"manifest={source_sha256}, actual={actual_sha256}."
            )
        tasks.append(
            _ManifestTask(
                level=level,
                problem_id=problem_id,
                relative_path=entry["path"],
                source_path=source_path,
                source_sha256=source_sha256,
            )
        )

    counts = Counter(task.level for task in tasks)
    actual_counts = {level: counts.get(level, 0) for level in _EXPECTED_LEVEL_COUNTS}
    if actual_counts != _EXPECTED_LEVEL_COUNTS:
        raise KbMusaSourceError(
            "docs/task_manifest.json level counts must be L1/L2/L3=100/100/50, "
            f"got {actual_counts}."
        )
    tasks.sort(key=lambda task: (task.level, task.problem_id))
    return _sha256_bytes(raw), tasks


def _parse_audit_manifest(
    raw: bytes,
    document: Any,
    expected_sha256: str,
    tasks: list[_ManifestTask],
) -> tuple[str, dict[tuple[int, int], tuple[str, bool]]]:
    actual_sha256 = _sha256_bytes(raw)
    if actual_sha256 != expected_sha256:
        raise KbMusaSourceError(
            f"reference audit manifest SHA-256 mismatch: expected {expected_sha256}, actual {actual_sha256}."
        )
    if not isinstance(document, dict):
        raise KbMusaSourceError("reference audit manifest must contain a JSON object.")
    if document.get("complete") is not True:
        raise KbMusaSourceError("reference audit manifest is not complete: 'complete' must be true.")
    results = document.get("results")
    if not isinstance(results, list):
        raise KbMusaSourceError("reference audit manifest must contain a 'results' list.")
    if len(results) != _EXPECTED_TASK_COUNT:
        raise KbMusaSourceError(
            f"reference audit manifest must contain exactly {_EXPECTED_TASK_COUNT} results, got {len(results)}."
        )

    task_by_key = {(task.level, task.problem_id): task for task in tasks}
    records: dict[tuple[int, int], tuple[str, bool]] = {}
    status_counts: Counter[str] = Counter()
    for index, entry in enumerate(results):
        if not isinstance(entry, dict):
            raise KbMusaSourceError(f"reference audit result #{index} is not a JSON object.")
        missing = [field for field in _AUDIT_FIELDS if field not in entry]
        if missing:
            raise KbMusaSourceError(
                f"reference audit result #{index} is missing fields: {', '.join(missing)}"
            )
        level = entry["level"]
        problem_id = entry["problem_id"]
        if type(level) is not int or type(problem_id) is not int or problem_id <= 0:
            raise KbMusaSourceError(
                f"reference audit result #{index} has invalid level/problem_id: {level!r}/{problem_id!r}"
            )
        key = (level, problem_id)
        if key in records:
            raise KbMusaSourceError(f"reference audit manifest contains duplicate result L{level}/P{problem_id}.")
        if key not in task_by_key:
            raise KbMusaSourceError(
                f"reference audit manifest contains an extra result not in docs/task_manifest.json: "
                f"L{level}/P{problem_id}."
            )
        status = entry["status"]
        if status not in (_SUPPORTED, _UNSUPPORTED):
            raise KbMusaSourceError(
                f"reference audit result L{level}/P{problem_id} has unknown status: {status!r}"
            )
        audit_sha256 = _normalise_sha256(
            entry["source_sha256"], f"reference audit L{level}/P{problem_id} source_sha256"
        )
        if audit_sha256 != task_by_key[key].source_sha256:
            raise KbMusaSourceError(
                f"reference audit source hash does not match docs/task_manifest.json for L{level}/P{problem_id}: "
                f"audit={audit_sha256}, manifest={task_by_key[key].source_sha256}."
            )

        if status == _SUPPORTED:
            fallback = entry["fallback_check"]
            if not isinstance(fallback, dict) or "status" not in fallback:
                raise KbMusaSourceError(
                    f"reference audit result L{level}/P{problem_id} is supported but has no "
                    "fallback_check.status."
                )
            fallback_status = fallback["status"]
            if fallback_status == _FALLBACK_CPU_WORK:
                raise KbMusaSourceError(
                    f"reference audit result L{level}/P{problem_id} is supported but reports "
                    "fallback_check.status='cpu_work_observed'."
                )
            if fallback_status != _FALLBACK_CLEAN:
                raise KbMusaSourceError(
                    f"reference audit result L{level}/P{problem_id} has unknown fallback_check.status: "
                    f"{fallback_status!r}"
                )
            eligible = True
        else:
            eligible = False

        records[key] = (status, eligible)
        status_counts[status] += 1

    missing_keys = [key for key in task_by_key if key not in records]
    if missing_keys:
        preview = ", ".join(f"L{level}/P{problem_id}" for level, problem_id in sorted(missing_keys)[:5])
        raise KbMusaSourceError(
            f"reference audit manifest is missing results for {len(missing_keys)} task(s): {preview}."
        )

    if "status_counts" in document:
        declared_counts = document["status_counts"]
        if not isinstance(declared_counts, dict):
            raise KbMusaSourceError("reference audit manifest status_counts must be a JSON object.")
        normalised_counts: dict[str, int] = {}
        for name, count in declared_counts.items():
            if not isinstance(name, str) or type(count) is not int or count < 0:
                raise KbMusaSourceError("reference audit manifest status_counts contains invalid entries.")
            normalised_counts[name] = count
        if normalised_counts != dict(status_counts):
            raise KbMusaSourceError(
                f"reference audit manifest status_counts contradicts its results: "
                f"declared={normalised_counts}, actual={dict(status_counts)}."
            )

    if "selected_tasks" in document:
        selected = document["selected_tasks"]
        if not isinstance(selected, list):
            raise KbMusaSourceError("reference audit manifest selected_tasks must be a JSON list.")
        selected_keys: list[tuple[int, int]] = []
        for item in selected:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise KbMusaSourceError("reference audit manifest selected_tasks contains an invalid entry.")
            level, problem_id = item
            if type(level) is not int or type(problem_id) is not int:
                raise KbMusaSourceError("reference audit manifest selected_tasks contains an invalid entry.")
            selected_keys.append((level, problem_id))
        if len(selected_keys) != len(set(selected_keys)):
            raise KbMusaSourceError("reference audit manifest selected_tasks contains duplicates.")
        if set(selected_keys) != set(task_by_key):
            raise KbMusaSourceError(
                "reference audit manifest selected_tasks does not match docs/task_manifest.json."
            )

    return actual_sha256, records


def _load_from_manifest(
    kb_root: Path,
    audit_manifest_path: Path,
    expected_kb_commit: str,
    expected_audit_sha256: str,
) -> KbMusaSourceInventory:
    task_manifest_path = kb_root / "docs" / "task_manifest.json"
    task_raw, task_document = _read_json(task_manifest_path, "docs/task_manifest.json")
    task_manifest_sha256, tasks = _parse_task_manifest(kb_root, task_raw, task_document)

    audit_raw, audit_document = _read_json(audit_manifest_path, "reference audit manifest")
    audit_manifest_sha256, audit_records = _parse_audit_manifest(
        audit_raw, audit_document, expected_audit_sha256, tasks
    )

    loader = KernelBenchLoader()
    public_tasks: list[KbMusaSourceTask] = []
    for task in tasks:
        try:
            spec = loader.load_official_problem(
                kb_root,
                task.level,
                task.problem_id,
                backend="musa",
                tier="A_kernel",
                semantics_enabled=False,
            )
        except Exception as exc:
            raise KbMusaSourceError(
                f"KernelWeaver could not statically parse L{task.level}/P{task.problem_id} "
                f"from {task.source_path}."
            ) from exc

        if spec.source_origin is None:
            raise KbMusaSourceError(
                f"KernelWeaver returned no source_origin for L{task.level}/P{task.problem_id}."
            )
        parsed_path = Path(spec.source_origin).resolve()
        if parsed_path != task.source_path:
            raise KbMusaSourceError(
                f"KernelWeaver selected a different source file for L{task.level}/P{task.problem_id}: "
                f"manifest={task.source_path}, parsed={parsed_path}."
            )
        if spec.level != task.level or spec.problem_id != task.problem_id:
            raise KbMusaSourceError(
                f"KernelWeaver returned mismatched task identity for L{task.level}/P{task.problem_id}: "
                f"L{spec.level}/P{spec.problem_id}."
            )
        if spec.backend != "musa":
            raise KbMusaSourceError(
                f"KernelWeaver returned backend {spec.backend!r} for L{task.level}/P{task.problem_id}, "
                "expected 'musa'."
            )

        audit_status, eligible = audit_records[(task.level, task.problem_id)]
        exclusion_reason = None
        if not eligible:
            exclusion_reason = f"reference audit status is {audit_status}"
        public_tasks.append(
            KbMusaSourceTask(
                level=task.level,
                problem_id=task.problem_id,
                source_path=task.source_path,
                source_sha256=task.source_sha256,
                audit_status=audit_status,
                eligible=eligible,
                exclusion_reason=exclusion_reason,
            )
        )

    eligible_tasks = tuple(task for task in public_tasks if task.eligible)
    excluded_tasks = tuple(task for task in public_tasks if not task.eligible)
    return KbMusaSourceInventory(
        kb_root=kb_root,
        kb_commit=expected_kb_commit,
        task_manifest_path=task_manifest_path,
        task_manifest_sha256=task_manifest_sha256,
        audit_manifest_path=audit_manifest_path,
        audit_manifest_sha256=audit_manifest_sha256,
        tasks=tuple(public_tasks),
        eligible_tasks=eligible_tasks,
        excluded_tasks=excluded_tasks,
    )


def load_kb_musa_source_inventory(
    kb_root: Path,
    audit_manifest_path: Path,
    *,
    expected_kb_commit: str,
    expected_audit_sha256: str,
) -> KbMusaSourceInventory:
    """Return the fail-closed source inventory for one KB-MUSA checkout.

    Both roots are explicit.  No current-working-directory, environment
    variable, legacy checkout or alternative manifest fallback is consulted.
    Any unproven or contradictory input raises :class:`KbMusaSourceError`.
    """

    expected_commit = _normalise_commit(expected_kb_commit, "expected_kb_commit")
    expected_audit = _normalise_sha256(expected_audit_sha256, "expected_audit_sha256")

    root = Path(kb_root)
    if not root.exists():
        raise KbMusaSourceError(f"KB-MUSA checkout does not exist: {root}")
    if not root.is_dir():
        raise KbMusaSourceError(f"KB-MUSA checkout is not a directory: {root}")
    root = root.resolve()

    audit_path = Path(audit_manifest_path)
    if not audit_path.is_file():
        raise KbMusaSourceError(f"reference audit manifest does not exist: {audit_path}")
    audit_path = audit_path.resolve()

    _verify_git_head(root, expected_commit)
    return _load_from_manifest(root, audit_path, expected_commit, expected_audit)
