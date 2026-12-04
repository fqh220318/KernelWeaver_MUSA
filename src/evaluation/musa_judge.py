"""Re-score a KernelWeaver candidate with the MUSA evaluation repo's judge.

The MUSA project's official judge is
``musa_operator_eval/evaluator/run_task.py``.  The in-framework paper evaluator
and the judge share the same candidate but not the same harness (golden source,
tolerances, timing protocol), so a W3 comparison that mixes them would compare
frameworks on different rulers.  This adapter runs the official judge on a
final candidate (``best_code.py``) and records enough provenance in the run:

* judge path and sha256 of its bytes,
* evaluation-repo git commit (and whether that tree was dirty),
* the exact command, return code, timeout state and the parsed report,
* a per-invocation output directory, so a report left by an earlier round can
  never be mistaken for this round's result.

This module only shells out; it never imports the evaluation repo, and it never
writes inside it.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


DEFAULT_RUNNER_RELATIVE = "musa_operator_eval/evaluator/run_task.py"
_PRECISION_BY_DTYPE = {
    "float32": "fp32",
    "float": "fp32",
    "float16": "fp16",
    "half": "fp16",
    "bfloat16": "bf16",
}
_STDOUT_TAIL_CHARS = 4000
_STDERR_TAIL_CHARS = 4000


class MusaJudgeError(RuntimeError):
    """The judge could not be located or invoked."""


@dataclass(slots=True)
class MusaJudgeConfig:
    """Everything needed for one judge invocation."""

    eval_repo: str | Path
    task_dir: str | Path
    python_exe: str = sys.executable
    runner: str | Path | None = None
    generated_dir: str | Path | None = None
    build_dir: str | Path | None = None
    backend: str = "musa"
    precision: str | None = None
    static_only: bool = False
    timeout_seconds: int = 1800
    extra_args: list[str] = field(default_factory=list)

    def resolved_repo(self) -> Path:
        repo = Path(self.eval_repo).expanduser().resolve()
        if not repo.is_dir():
            raise MusaJudgeError(f"MUSA evaluation repo does not exist: {repo}")
        return repo

    def resolved_runner(self) -> Path:
        repo = self.resolved_repo()
        raw = Path(self.runner) if self.runner else Path(DEFAULT_RUNNER_RELATIVE)
        runner = raw if raw.is_absolute() else repo / raw
        runner = runner.resolve()
        if not runner.is_file():
            raise MusaJudgeError(f"run_task.py judge was not found at: {runner}")
        return runner


def sha256_file(path: str | Path) -> str | None:
    target = Path(path)
    if not target.is_file():
        return None
    digest = hashlib.sha256()
    with target.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(repo: Path, *args: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def judge_fingerprint(config: MusaJudgeConfig) -> dict[str, Any]:
    """Stable provenance for the judge binary and its checkout."""
    repo = config.resolved_repo()
    runner = config.resolved_runner()
    status = _git(repo, "status", "--porcelain")
    return {
        "runner": str(runner),
        "runner_sha256": sha256_file(runner),
        "eval_repo": str(repo),
        "eval_repo_commit": _git(repo, "rev-parse", "HEAD"),
        "eval_repo_dirty": None if status is None else bool(status),
        "eval_repo_status_sha256": hashlib.sha256((status or "").encode("utf-8")).hexdigest(),
    }


def infer_precision(task_dir: str | Path) -> str | None:
    """Map the task's first declared input dtype to run_task's precision name."""
    task_json_path = Path(task_dir) / "task.json"
    try:
        payload = json.loads(task_json_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return None
    contract = payload.get("tensor_contract") if isinstance(payload, dict) else None
    dtypes = contract.get("input_dtypes") if isinstance(contract, dict) else None
    if not isinstance(dtypes, list) or not dtypes:
        return None
    return _PRECISION_BY_DTYPE.get(str(dtypes[0]).strip().lower())


def _tail(text: str, limit: int) -> str:
    value = str(text or "")
    return value if len(value) <= limit else value[-limit:]


def run_musa_judge(
    config: MusaJudgeConfig,
    submission_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Run the official judge once and return a JSON-serializable record.

    A non-zero judge exit code is a result, not an exception: the record keeps
    the code, the report and both output tails so a failed run stays auditable.
    """
    repo = config.resolved_repo()
    runner = config.resolved_runner()
    submission = Path(submission_path).expanduser().resolve()
    if not submission.is_file():
        raise MusaJudgeError(f"candidate submission does not exist: {submission}")
    task_dir = Path(config.task_dir).expanduser().resolve()
    if not task_dir.is_dir():
        raise MusaJudgeError(f"MUSA task package does not exist: {task_dir}")

    output_root = Path(output_dir).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    # ``output_dir`` may be reused across rounds. Every invocation therefore
    # writes into its own subdirectory; reports from earlier rounds are left
    # untouched on disk for audit but are never read back as this round's result.
    invocation_dir = output_root / f"invocation-{uuid.uuid4().hex[:12]}"
    invocation_dir.mkdir(parents=True, exist_ok=False)
    report_path = invocation_dir / "run_task_report.json"
    build_dir = Path(config.build_dir).expanduser().resolve() if config.build_dir else output_root / "build"

    precision = config.precision or infer_precision(task_dir)
    command: list[str] = [
        str(config.python_exe),
        str(runner),
        "--task-dir",
        str(task_dir),
        "--submission",
        str(submission),
        "--backend",
        str(config.backend),
        "--build-dir",
        str(build_dir),
        "--output",
        str(report_path),
    ]
    if precision:
        command.extend(["--precision", precision])
    if config.generated_dir:
        command.extend(["--generated-dir", str(Path(config.generated_dir).expanduser().resolve())])
    if config.static_only:
        command.append("--static-only")
    command.extend(str(item) for item in config.extra_args)

    fingerprint = judge_fingerprint(config)
    timed_out = False
    stdout = ""
    stderr = ""
    returncode: int | None = None
    try:
        completed = subprocess.run(
            command,
            cwd=str(repo),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=int(config.timeout_seconds),
            check=False,
        )
        returncode = int(completed.returncode)
        stdout = completed.stdout or ""
        stderr = completed.stderr or ""
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        stdout = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")

    report: dict[str, Any] | None = None
    report_error: str | None = None
    if report_path.is_file():
        try:
            raw_report = json.loads(report_path.read_text(encoding="utf-8"))
            if isinstance(raw_report, dict):
                report = raw_report
            else:
                report_error = "report is not a JSON object"
        except (OSError, json.JSONDecodeError) as exc:
            report_error = f"{exc.__class__.__name__}: {exc}"
    else:
        report_error = "judge did not write a report file"

    summary = report.get("summary") if isinstance(report, dict) else None
    # ``passed`` is bound to *this* invocation: the runner must exit 0, must not
    # have timed out, must have produced a JSON-object report and that report
    # must declare ``passed_overall`` as a literal True.
    passed = bool(
        returncode == 0
        and not timed_out
        and isinstance(report, dict)
        and isinstance(summary, dict)
        and summary.get("passed_overall") is True
    )
    return {
        "kind": "run_task",
        **fingerprint,
        "task_dir": str(task_dir),
        "submission": str(submission),
        "generated_dir": str(Path(config.generated_dir).expanduser().resolve()) if config.generated_dir else None,
        "build_dir": str(build_dir),
        "precision": precision,
        "static_only": bool(config.static_only),
        "invocation_dir": str(invocation_dir),
        "command": command,
        "returncode": returncode,
        "timed_out": timed_out,
        "passed": passed,
        "report_path": str(report_path) if report_path.is_file() else None,
        "report_sha256": sha256_file(report_path),
        "report_error": report_error,
        "summary": summary,
        "report": report,
        "stdout_tail": _tail(stdout, _STDOUT_TAIL_CHARS),
        "stderr_tail": _tail(stderr, _STDERR_TAIL_CHARS),
    }


def attach_judge_to_run(run_json_path: str | Path, judge_payload: dict[str, Any]) -> Path:
    """Write one judge record into an existing ``run.json``.

    The top-level ``judge`` key keeps the full report; ``run_meta.judge`` keeps
    a compact provenance block for ledger/report consumers.  ``run_meta`` is
    created when an older run predates it.
    """
    path = Path(run_json_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["judge"] = judge_payload
    run_meta = payload.get("run_meta")
    if not isinstance(run_meta, dict):
        run_meta = {}
        payload["run_meta"] = run_meta
    run_meta["judge"] = {
        "kind": judge_payload.get("kind"),
        "runner": judge_payload.get("runner"),
        "runner_sha256": judge_payload.get("runner_sha256"),
        "eval_repo": judge_payload.get("eval_repo"),
        "eval_repo_commit": judge_payload.get("eval_repo_commit"),
        "eval_repo_dirty": judge_payload.get("eval_repo_dirty"),
        "returncode": judge_payload.get("returncode"),
        "timed_out": judge_payload.get("timed_out"),
        "passed": judge_payload.get("passed"),
        "summary": judge_payload.get("summary"),
    }
    run_meta["judge_commit"] = judge_payload.get("eval_repo_commit")
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def find_run_candidate(run_json_path: str | Path) -> Path:
    """Locate ``best_code.py`` next to a saved ``run.json``."""
    path = Path(run_json_path)
    if path.is_dir():
        path = path / "run.json"
    if not path.is_file():
        raise MusaJudgeError(f"run.json does not exist: {path}")
    candidate = path.parent / "best_code.py"
    if not candidate.is_file():
        raise MusaJudgeError(f"best_code.py does not exist next to {path}")
    return candidate


def which_python(explicit: str | None = None) -> str:
    """Resolve the Python executable used for the judge subprocess."""
    if explicit:
        return str(explicit)
    return sys.executable or shutil.which("python") or "python"
