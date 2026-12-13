"""Compact persistent experience store for cross-task kernel search."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import stat
import tempfile
from pathlib import Path
from typing import Any

JOURNAL_VERSION = 1
JOURNAL_MAX_ENTRIES = 256


class TaskExperienceJournalError(RuntimeError):
    """Raised when the on-disk task-experience journal is corrupt or unusable.

    A damaged journal must never be silently reset to an empty one: the
    original file is evidence.  Every parse failure is surfaced to the caller
    and the file on disk is left untouched.
    """


def _tokens(value: str | None) -> set[str]:
    return {x for x in re.findall(r"[a-z0-9]+", str(value or "").lower()) if len(x) > 2}


def _op_type(task) -> str:
    profile = getattr(task, "semantic_profile", None)
    return str(getattr(profile, "op_type", "unknown") or "unknown")


def _lesson(node) -> str:
    """Summarize one node as a portable lesson.

    Raw evaluator logs stay in ``run.json`` (``nodes[*].logs``); they carry
    host paths, tracebacks and compiler output that must not leak into the
    untrusted cross-task journal.
    """
    strategy = node.plan_strategy_name or "the attempted strategy"
    failure = str(node.failure_type or "failure")
    if node.correct and node.speedup is not None and node.speedup >= 1.0:
        return f"REUSE cautiously: {strategy} was correct and reached {node.speedup:.3f}x. Preserve its validated launch and indexing structure."
    if node.correct:
        return f"CORRECT_BUT_SLOW: {strategy} was correct but not faster. Keep semantics and change one performance dimension at a time."
    if node.latest_failure_stage == "compile":
        return f"AVOID: {strategy} did not compile ({failure}). Check the device/runtime APIs, includes, types, launch dimensions and wrapper signatures."
    if node.latest_failure_stage == "runtime":
        return f"AVOID: {strategy} failed at runtime ({failure}). Add bounds checks, 64-bit index arithmetic, valid launch geometry, and synchronization checks."
    if node.latest_failure_stage == "correctness":
        return f"AVOID: {strategy} compiled but was incorrect ({failure}). Recheck shape, dtype, reduction, masking, and numerical semantics."
    return f"AVOID: {strategy} produced an unclassified failure ({failure}). Validate before reuse."


def _memory_scope(entry: dict[str, Any]) -> str:
    """Return the portability scope of an experience.

    The journal is untrusted, so a non-empty ``backend`` tag always wins over
    a self-declared ``memory_scope``: a lesson that names a platform can never
    be promoted to generic cross-platform evidence.  Only backend-free entries
    may legitimately stay generic/structural.
    """
    if str(entry.get("backend") or "").strip():
        return "backend_specific"
    scope = str(entry.get("memory_scope") or "").strip().lower()
    if scope in {"generic", "structural", "backend_specific"}:
        return scope
    return "generic"


def _read_entries(path: Path) -> list[dict[str, Any]]:
    """Load journal entries, refusing to rewrite a damaged file.

    A missing or empty (whitespace-only) file is an empty library, which is
    the documented cold-start state.  Everything else is validated strictly:
    non-UTF-8 bytes, malformed JSON, a non-object payload, a non-list or null
    ``entries`` field, ``version`` != 1, a non-string ``last_task_id`` or a
    non-object entry raise ``TaskExperienceJournalError`` instead of being
    dropped.  The file is never rewritten on a failure path.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise TaskExperienceJournalError(
            f"task-experience journal {path} is not valid UTF-8 text; the file was "
            f"left unchanged: {exc}"
        ) from exc
    except OSError as exc:
        raise TaskExperienceJournalError(
            f"could not read task-experience journal {path}: {exc}"
        ) from exc
    if not text.strip():
        return []
    try:
        payload = json.loads(text)
    except ValueError as exc:
        raise TaskExperienceJournalError(
            f"task-experience journal {path} is not valid JSON; the file was left "
            f"unchanged and must be repaired or moved before it can be used: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise TaskExperienceJournalError(
            f"task-experience journal {path} must contain a JSON object, got "
            f"{type(payload).__name__}"
        )
    if "version" in payload:
        version = payload["version"]
        if isinstance(version, bool) or not isinstance(version, int) or version != JOURNAL_VERSION:
            raise TaskExperienceJournalError(
                f"task-experience journal {path} has unsupported version "
                f"{version!r}; expected {JOURNAL_VERSION} and the file was left unchanged"
            )
    entries = payload.get("entries", [])
    if not isinstance(entries, list):
        raise TaskExperienceJournalError(
            f"task-experience journal {path} has a non-list 'entries' field"
        )
    last_task_id = payload.get("last_task_id")
    if last_task_id is not None and not isinstance(last_task_id, str):
        raise TaskExperienceJournalError(
            f"task-experience journal {path} has a non-string 'last_task_id' field"
        )
    normalized: list[dict[str, Any]] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise TaskExperienceJournalError(
                f"task-experience journal {path} entry {index} is not a JSON object"
            )
        normalized.append(dict(entry))
    return normalized


class TaskExperienceJournal:
    """Untrusted JSON journal of compact successes and failures across tasks.

    Entries are useful search hints, but are not curated operator knowledge.
    Promotion into the Wiki-backed OperatorMemory is deliberately manual.
    """

    def __init__(self, path: str | Path | None, top_k: int = 4):
        self.path = Path(path) if path else None
        self.top_k = max(1, int(top_k))
        self.last_task_id: str | None = None
        self.entries: list[dict[str, Any]] = []
        if self.path is not None and self.path.exists():
            self.entries = _read_entries(self.path)

    def retrieve(self, task) -> list[dict[str, Any]]:
        if not self.entries:
            return []
        task_tokens = _tokens(getattr(task, "name", "")) | _tokens(getattr(task, "description", ""))
        op_type = _op_type(task)
        backend = str(getattr(task, "backend", "") or "").strip()
        ranked = []
        for index, entry in enumerate(self.entries):
            score = 0
            entry_backend = str(entry.get("backend") or "").strip()
            scope = _memory_scope(entry)
            # The journal is untrusted.  A backend-specific claim must be
            # backed by an exact backend match: a blank/missing backend tag can
            # never migrate an implementation lesson onto another platform (or
            # onto a task whose own backend is non-empty).
            if backend:
                if scope == "backend_specific" and entry_backend != backend:
                    continue
            else:
                if entry_backend or scope == "backend_specific":
                    continue
            if entry.get("op_type") == op_type and op_type != "unknown":
                score += 8
            if entry_backend == backend and backend:
                score += 2
            elif scope == "generic":
                score += 1
            score += 3 * len(task_tokens & _tokens(entry.get("task_name")))
            score += len(task_tokens & _tokens(entry.get("tags")))
            if score:
                item = dict(entry)
                item["memory_scope"] = scope
                item["retrieval_score"] = score
                ranked.append((score, index, item))
        ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [entry for _score, _index, entry in ranked[: self.top_k]]

    def record(self, task, result) -> None:
        if self.path is None:
            return
        candidates = [node for node_id, node in result.nodes.items() if node_id != "root"]
        selected = sorted([n for n in candidates if n.correct], key=lambda n: (n.speedup is None, -(n.speedup or 0)))[:2]
        selected += [n for n in candidates if not n.correct][:2]
        source_sha256 = getattr(task, "source_sha256", None)
        for node in selected:
            entry = {
                "task_name": task.name,
                "op_type": _op_type(task),
                "backend": task.backend,
                "memory_scope": "backend_specific" if task.backend else "generic",
                "tags": list(getattr(task, "tags", []) or []),
                "strategy": node.plan_strategy_name,
                "outcome": "correct" if node.correct else "failed",
                "failure_stage": node.latest_failure_stage,
                "failure_type": node.failure_type,
                "speedup": node.speedup,
                "lesson": _lesson(node),
            }
            if source_sha256:
                entry["source_sha256"] = str(source_sha256)
            self.entries.append(entry)
        self.entries = self.entries[-JOURNAL_MAX_ENTRIES:]
        self.last_task_id = str(getattr(task, "name", "") or "") or None
        self._atomic_write()

    def _atomic_write(self) -> None:
        """Persist through a same-directory temp file plus ``os.replace``.

        The rename is atomic on POSIX and keeps the journal to either the old
        or the new complete payload even if the process dies mid-write.
        """
        if self.path is None:
            return
        canonical_entries = json.dumps(
            self.entries, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        payload = {
            "version": JOURNAL_VERSION,
            "entry_count": len(self.entries),
            "entries_sha256": hashlib.sha256(canonical_entries.encode("utf-8")).hexdigest(),
            "entries": self.entries,
            "last_task_id": self.last_task_id,
            "updated_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        }
        text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise TaskExperienceJournalError(
                f"could not create task-experience journal directory {self.path.parent}: {exc}"
            ) from exc
        previous_mode: int | None = None
        try:
            if self.path.exists():
                previous_mode = stat.S_IMODE(self.path.stat().st_mode)
        except OSError:
            previous_mode = None
        try:
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{self.path.name}.", suffix=".tmp", dir=str(self.path.parent)
            )
        except OSError as exc:
            raise TaskExperienceJournalError(
                f"could not create a temporary task-experience journal next to {self.path}: {exc}"
            ) from exc
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            if previous_mode is not None:
                os.chmod(tmp_path, previous_mode)
            os.replace(tmp_path, self.path)
        except BaseException as exc:
            try:
                tmp_path.unlink()
            except OSError:
                pass
            if isinstance(exc, OSError):
                raise TaskExperienceJournalError(
                    f"could not atomically write task-experience journal {self.path}: {exc}"
                ) from exc
            raise


# Compatibility import for experiment scripts and manifests created before the
# operator-memory/experience-journal split.
LongTermMemory = TaskExperienceJournal
