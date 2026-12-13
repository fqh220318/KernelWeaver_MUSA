"""Tests for the cross-task task-experience journal (T2-journal).

The journal is an untrusted, writable JSON store shared by campaign runs.  This
module pins the contracts a campaign depends on:

* a damaged journal is a hard error and is never silently reset (including
  ``entries: null``, unknown versions, bad ``last_task_id`` and non-UTF-8
  bytes);
* writes are atomic (same-directory temp file + ``os.replace``) with
  ``entry_count`` / ``entries_sha256`` metadata that can be recomputed;
* lessons are portable summaries: raw evaluator logs stay in run.json and a
  backend-tagged entry can never be relabeled generic by the entry itself;
* a journal written by one process is retrieved and injected by a *separate*
  process, and the saved ``run.json`` stats expose ``task_experience_available``
  / ``task_experience_count`` / ``task_experience_injected`` /
  ``task_experience_after_run``.

The two-process proofs drive the real ``stark.cli run-musa`` entrypoint with
the deterministic mock provider (same fixture pattern as
``tests/test_musa_run.py``).  The context-injection proof additionally runs the
src-layer ``run_workflow`` in a fresh interpreter because ``MockProvider``
ignores the context it receives; a recording subclass captures the built
``AgentContext`` and the exact prompt payload produced for a real provider.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.cli import _build_config, _build_parser, main
from src.core.long_term_memory import (
    JOURNAL_VERSION,
    TaskExperienceJournal,
    TaskExperienceJournalError,
)
from tests.test_kb_musa_cli import (
    _PASS,
    _ScriptedJudge,
    _active,
    _base_args,
    _make_synthetic_env,
    _patched_synthetic,
)

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
TASK_ID = "journal_musa_v0"


def _problem_source() -> str:
    return "\n".join(
        [
            "import torch",
            "import torch.nn as nn",
            "",
            "class Model(nn.Module):",
            "    def __init__(self):",
            "        super().__init__()",
            "",
            "    def forward(self, x):",
            "        return x + 1.0",
            "",
            "def get_inputs():",
            "    return [torch.rand(4, 4)]",
            "",
            "def get_init_inputs():",
            "    return []",
            "",
        ]
    )


def _write_musa_task(task_dir: Path) -> Path:
    """Minimal synthetic B-library MUSA task package (same shape as test_musa_run)."""
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "problem.py").write_text(_problem_source(), encoding="utf-8")
    (task_dir / "task.json").write_text(
        json.dumps(
            {
                "tier": "B_library",
                "id": TASK_ID,
                "family": "journal",
                "problem_file": "problem.py",
                "tensor_contract": {"input_dtypes": ["float32"]},
                "tolerance_profiles": {
                    "default": {"float32": {"atol": 0.001, "rtol": 0.001, "max_abs_error": 0.05}}
                },
            }
        ),
        encoding="utf-8",
    )
    return task_dir


def _write_eval_repo(root: Path) -> Path:
    """Only the entry points ``resolve_evaluation_repo`` validates are needed.

    The mock task fails the static trace gate before the evaluator imports a
    kernelbench symbol, so the checkout never has to contain a real evaluator.
    """
    package = root / "src" / "kernelbench"
    package.mkdir(parents=True, exist_ok=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "gpu.py").write_text("def is_gpu_available():\n    return False\n", encoding="utf-8")
    return root


def _entries_sha256(entries: list[dict]) -> str:
    canonical = json.dumps(entries, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _write_handcrafted_journal(path: Path, entries: list[dict], last_task_id: str = "handcrafted") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "entries": entries,
                "last_task_id": last_task_id,
                "updated_at": "2026-12-11T00:00:00+00:00",
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


_MISSING = object()


def _handcrafted_entry(
    strategy: str,
    *,
    backend=_MISSING,
    scope: str = "generic",
    speedup: float = 1.5,
    lesson: str | None = None,
) -> dict:
    entry = {
        "task_name": TASK_ID,
        "op_type": "elementwise",
        "memory_scope": scope,
        "tags": ["musa", "b_library"],
        "strategy": strategy,
        "outcome": "correct",
        "failure_stage": None,
        "failure_type": None,
        "speedup": speedup,
        "lesson": lesson or f"REUSE cautiously: {strategy}.",
    }
    if backend is not _MISSING:
        entry["backend"] = backend
    return entry


def _node(**overrides):
    values = {
        "plan_strategy_name": "tile_scan",
        "failure_type": "compile_error",
        "logs": [],
        "correct": False,
        "speedup": None,
        "latest_failure_stage": "compile",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _task(name: str = "elementwise_add"):
    return SimpleNamespace(
        name=name,
        description="elementwise add",
        backend="musa",
        tags=["musa", "b_library"],
        semantic_profile=SimpleNamespace(op_type="elementwise"),
    )


def _result(nodes: dict):
    return SimpleNamespace(nodes=nodes)


class JournalFileContractTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_corrupt_json_raises_and_preserves_the_original_file(self):
        path = self.root / "journal.json"
        garbage = '{"version": 1, "entries": [{"task_name": "half-written'
        path.write_text(garbage, encoding="utf-8")
        with self.assertRaises(TaskExperienceJournalError):
            TaskExperienceJournal(path)
        self.assertEqual(path.read_text(encoding="utf-8"), garbage)

    def test_non_object_payload_is_rejected_and_not_reset(self):
        path = self.root / "journal.json"
        path.write_text("[1, 2, 3]", encoding="utf-8")
        with self.assertRaises(TaskExperienceJournalError):
            TaskExperienceJournal(path)
        self.assertEqual(path.read_text(encoding="utf-8"), "[1, 2, 3]")

    def test_null_entries_unknown_version_and_bad_last_task_id_are_rejected(self):
        cases = (
            ('{"version": 1, "entries": null}', "entries"),
            ('{"version": 2, "entries": []}', "version"),
            ('{"version": "1", "entries": []}', "version"),
            ('{"version": 1, "entries": [], "last_task_id": 7}', "last_task_id"),
        )
        for index, (payload, label) in enumerate(cases):
            with self.subTest(field=label):
                path = self.root / f"invalid_{index}.json"
                path.write_text(payload, encoding="utf-8")
                with self.assertRaises(TaskExperienceJournalError):
                    TaskExperienceJournal(path)
                self.assertEqual(path.read_text(encoding="utf-8"), payload)

    def test_non_utf8_bytes_raise_and_are_left_untouched(self):
        path = self.root / "journal.json"
        raw = b'\xff\xfe{"version": 1, "entries": []}'
        path.write_bytes(raw)
        with self.assertRaises(TaskExperienceJournalError):
            TaskExperienceJournal(path)
        self.assertEqual(path.read_bytes(), raw)

    def test_missing_and_empty_files_are_an_empty_library(self):
        self.assertEqual(TaskExperienceJournal(self.root / "missing.json").entries, [])
        empty = self.root / "empty.json"
        empty.write_text("", encoding="utf-8")
        self.assertEqual(TaskExperienceJournal(empty).entries, [])
        blank = self.root / "blank.json"
        blank.write_text("  \n\t\n", encoding="utf-8")
        self.assertEqual(TaskExperienceJournal(blank).entries, [])
        bare = self.root / "bare.json"
        bare.write_text('{"version": 1}', encoding="utf-8")
        self.assertEqual(TaskExperienceJournal(bare).entries, [])

    def test_record_writes_atomically_without_temp_leftovers(self):
        path = self.root / "nested" / "journal.json"
        journal = TaskExperienceJournal(path)
        task = _task()
        journal.record(task, _result({"root": _node(), "n1": _node()}))
        self.assertTrue(path.is_file())
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["version"], JOURNAL_VERSION)
        self.assertEqual(len(payload["entries"]), 1)
        self.assertEqual(payload["entry_count"], 1)
        self.assertEqual(payload["entries_sha256"], _entries_sha256(payload["entries"]))
        # Only the journal itself may remain: a same-directory temp file that
        # was not renamed or cleaned up would show up here.
        self.assertEqual([item.name for item in path.parent.iterdir()], [path.name])
        journal.record(task, _result({"root": _node(), "n2": _node(failure_type="runtime_error", latest_failure_stage="runtime")}))
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["entry_count"], 2)
        self.assertEqual(payload["entries_sha256"], _entries_sha256(payload["entries"]))
        self.assertEqual([item.name for item in path.parent.iterdir()], [path.name])

    def test_payload_metadata_and_platform_neutral_lessons(self):
        path = self.root / "journal.json"
        journal = TaskExperienceJournal(path)
        task = _task(name="relu_forward")
        task.source_sha256 = "a" * 64
        journal.record(task, _result({"root": _node(), "n1": _node()}))
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["version"], JOURNAL_VERSION)
        self.assertEqual(payload["entry_count"], len(payload["entries"]))
        self.assertEqual(payload["entries_sha256"], _entries_sha256(payload["entries"]))
        self.assertEqual(payload["last_task_id"], "relu_forward")
        self.assertTrue(payload["updated_at"])
        dt.datetime.fromisoformat(payload["updated_at"])
        entry = payload["entries"][0]
        lesson = entry["lesson"]
        self.assertIn("Check the device/runtime APIs", lesson)
        self.assertNotIn("CUDA", lesson)
        self.assertEqual(entry["source_sha256"], "a" * 64)
        # A later record updates the metadata task id, not just the entries.
        journal.record(_task(name="softmax_forward"), _result({"root": _node(), "n2": _node()}))
        latest = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(latest["last_task_id"], "softmax_forward")
        self.assertEqual(latest["entry_count"], 2)
        self.assertEqual(latest["entries_sha256"], _entries_sha256(latest["entries"]))
        # Entries without a source hash stay free of the optional field.
        self.assertNotIn("source_sha256", latest["entries"][1])

    def test_lessons_do_not_embed_raw_evaluator_logs(self):
        fragments = ("/root/MUSA_Operator_Compliance", "trace", "ot commented", "SECRET-LOG")
        journals = []
        for stage, failure in (
            ("compile", "compile_error"),
            ("runtime", "runtime_error"),
            ("correctness", "correctness_error"),
        ):
            path = self.root / f"{stage}.json"
            journal = TaskExperienceJournal(path)
            journal.record(
                _task(name=f"{stage}_task"),
                _result(
                    {
                        "root": _node(),
                        "n1": _node(
                            latest_failure_stage=stage,
                            failure_type=failure,
                            logs=[" ".join(fragments)],
                        ),
                    }
                ),
            )
            journals.append(path)
        for path in journals:
            lesson = json.loads(path.read_text(encoding="utf-8"))["entries"][0]["lesson"]
            for fragment in fragments:
                self.assertNotIn(fragment, lesson)
            self.assertTrue(lesson.startswith("AVOID:"))

    def test_module_contains_no_platform_specific_api_wording(self):
        source = (ROOT / "src" / "core" / "long_term_memory.py").read_text(encoding="utf-8")
        self.assertNotIn("CUDA", source)

    def test_backend_tag_overrides_self_declared_generic_scope(self):
        path = self.root / "handcrafted.json"
        _write_handcrafted_journal(
            path,
            [
                {
                    "task_name": TASK_ID,
                    "op_type": "elementwise",
                    "backend": "musa",
                    "memory_scope": "generic",  # self-declared lie; must not win
                    "tags": ["musa", "b_library"],
                    "strategy": "handwritten_musa",
                    "outcome": "correct",
                    "failure_stage": None,
                    "failure_type": None,
                    "speedup": 1234.0,
                    "lesson": "REUSE cautiously: backend-tagged handcrafted lesson.",
                },
                {
                    "task_name": TASK_ID,
                    "op_type": "elementwise",
                    "backend": "",
                    "memory_scope": "generic",
                    "tags": ["b_library"],
                    "strategy": "handwritten_generic",
                    "outcome": "correct",
                    "failure_stage": None,
                    "failure_type": None,
                    "speedup": 1.5,
                    "lesson": "REUSE cautiously: backend-free generic lesson.",
                },
            ],
        )
        journal = TaskExperienceJournal(path)
        musa_task = _task()
        self.assertEqual(
            [item["strategy"] for item in journal.retrieve(musa_task)],
            ["handwritten_musa", "handwritten_generic"],
        )
        cuda_task = _task()
        cuda_task.backend = "cuda"
        # The musa-tagged entry stays backend-specific even though it declares
        # memory_scope=generic; the backend-free generic entry may still travel.
        self.assertEqual(
            [item["strategy"] for item in journal.retrieve(cuda_task)],
            ["handwritten_generic"],
        )
        backend_free = _task()
        backend_free.backend = ""
        retrieved = journal.retrieve(backend_free)
        self.assertEqual([item["strategy"] for item in retrieved], ["handwritten_generic"])
        no_backend = _task()
        no_backend.backend = None
        retrieved = journal.retrieve(no_backend)
        self.assertEqual([item["strategy"] for item in retrieved], ["handwritten_generic"])

    def test_backend_specific_scope_with_blank_backend_cannot_cross(self):
        path = self.root / "blank_backend.json"
        _write_handcrafted_journal(
            path,
            [
                # All three blank/missing/whitespace backend variants claim
                # backend_specific; none may be reused by a different backend.
                _handcrafted_entry("blank_backend_specific", backend="", scope="backend_specific"),
                _handcrafted_entry("missing_backend_specific", scope="backend_specific"),
                _handcrafted_entry("whitespace_backend_specific", backend="   ", scope="backend_specific"),
                # Properly tagged MUSA evidence still matches the MUSA task.
                _handcrafted_entry("properly_tagged_musa", backend="musa"),
            ],
        )
        journal = TaskExperienceJournal(path)
        cuda_task = _task()
        cuda_task.backend = "cuda"
        self.assertEqual(journal.retrieve(cuda_task), [])
        musa_task = _task()
        self.assertEqual(
            [item["strategy"] for item in journal.retrieve(musa_task)],
            ["properly_tagged_musa"],
        )
        # Backend-free generic entries remain cross-platform by contract.
        generic_path = self.root / "generic_only.json"
        _write_handcrafted_journal(
            generic_path,
            [_handcrafted_entry("backend_free_generic", backend="")],
        )
        generic_journal = TaskExperienceJournal(generic_path)
        self.assertEqual(
            [item["strategy"] for item in generic_journal.retrieve(cuda_task)],
            ["backend_free_generic"],
        )


CONTEXT_DRIVER = r"""
import json
import sys
from dataclasses import replace
from pathlib import Path

root, task_dir, journal, backend = sys.argv[1:5]
sys.path.insert(0, root)

from src.core.loader import MusaTaskLoader
from src.core.workflow import run_workflow
from src.evaluation import DemoEvaluator
from src.models import StarkConfig
from src.providers import MockProvider
from src.providers.openai_provider import _long_term_to_payload


class RecordingProvider(MockProvider):
    def __init__(self):
        super().__init__()
        self.contexts = []

    def propose_plan(self, task, node, context):
        self.contexts.append(context)
        return super().propose_plan(task, node, context)

    def generate_code(self, task, node, proposal, context):
        self.contexts.append(context)
        return super().generate_code(task, node, proposal, context)

    def debug_code(self, task, node, context):
        self.contexts.append(context)
        return super().debug_code(task, node, context)


task = MusaTaskLoader().load_task_package(Path(task_dir), backend="musa")
task = replace(task, backend=backend)
provider = RecordingProvider()
config = StarkConfig(
    max_attempts=1,
    long_term_memory_enabled=True,
    long_term_memory_path=str(journal),
    long_term_memory_top_k=4,
    long_term_memory_exploration_ratio=0.0,
)
result = run_workflow(task, config, provider, DemoEvaluator(), workflow="stark")
lessons = [str(item.get("lesson") or "") for ctx in provider.contexts for item in ctx.long_term]
prompt_entries = [entry for ctx in provider.contexts for entry in _long_term_to_payload(ctx)]
print(json.dumps({
    "stats": result.stats,
    "context_roles": [ctx.role for ctx in provider.contexts],
    "long_term_counts": [len(ctx.long_term) for ctx in provider.contexts],
    "lessons": lessons,
    "prompt_entries": prompt_entries,
}, ensure_ascii=False))
"""


class CampaignJournalCliTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _parse_musa(self, *extra: str):
        return _build_parser().parse_args(
            ["run-musa", "--task-dir", str(self.root / "task"), "--output-dir", str(self.root / "out"), *extra]
        )

    def _kb_musa_args(self, *extra: str) -> list[str]:
        return [
            "run-kb-musa",
            "--kb-root", str(self.root / "kb"),
            "--reference-audit-manifest", str(self.root / "audit.json"),
            "--expected-kb-commit", "0" * 40,
            "--expected-audit-sha256", "0" * 64,
            "--level", "1",
            "--problem-id", "19",
            "--output-dir", str(self.root / "kb_out"),
            "--cache-root", str(self.root / "cache"),
            "--judge-python", PYTHON,
            "--expected-runner-sha256", "1" * 64,
            "--expected-candidate-eval-sha256", "2" * 64,
            *extra,
        ]

    def test_run_musa_and_run_kb_musa_accept_the_campaign_journal_flag(self):
        journal = self.root / "campaign" / "journal.json"
        musa_args = self._parse_musa("--search-config", "main_memory_longterm", "--campaign-journal", str(journal))
        self.assertEqual(musa_args.campaign_journal, str(journal))
        kb_args = _build_parser().parse_args(
            self._kb_musa_args("--campaign-journal", str(journal))
        )
        self.assertEqual(kb_args.campaign_journal, str(journal))

    def test_explicit_journal_requires_an_enabled_memory_arm(self):
        journal = self.root / "campaign" / "journal.json"
        enabled = self._parse_musa(
            "--search-config", "main_memory_longterm", "--campaign-journal", str(journal)
        )
        config = _build_config(enabled, "quick")
        self.assertTrue(config.long_term_memory_enabled)
        self.assertEqual(config.long_term_memory_path, str(journal))
        # A/B control arm: the flag is accepted but the journal stays off.
        disabled = self._parse_musa(
            "--search-config", "main_memory_off", "--campaign-journal", str(journal)
        )
        control = _build_config(disabled, "quick")
        self.assertFalse(control.long_term_memory_enabled)
        self.assertIsNone(control.long_term_memory_path)

    def test_campaign_journal_requires_an_explicit_search_profile(self):
        journal = self.root / "campaign" / "journal.json"
        musa_args = self._parse_musa("--campaign-journal", str(journal))
        kb_args = _build_parser().parse_args(self._kb_musa_args("--campaign-journal", str(journal)))
        for args in (musa_args, kb_args):
            with self.subTest(command=args.command):
                with self.assertRaises(SystemExit) as ctx:
                    _build_config(args, "quick")
                self.assertIn("--search-config", str(ctx.exception))

    def test_default_journal_path_is_unchanged_for_backward_compatibility(self):
        args = self._parse_musa("--search-config", "main_memory_longterm")
        config = _build_config(args, "quick")
        self.assertEqual(
            config.long_term_memory_path,
            str(self.root / "out" / "long_term_memory.json"),
        )


class TwoProcessJournalProofTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.task_dir = _write_musa_task(self.root / "task")
        self.eval_repo = _write_eval_repo(self.root / "eval_repo")

    def tearDown(self):
        self._tmp.cleanup()

    def _env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env.pop("PYTHONPATH", None)
        return env

    def _run_musa_cli(self, output: Path, journal: Path) -> dict:
        """Run one ``stark.cli run-musa`` process and return its saved run.json."""
        command = [
            PYTHON, "-B", "-m", "stark.cli", "run-musa",
            "--task-dir", str(self.task_dir),
            "--output-dir", str(output),
            "--provider", "mock",
            "--route-config", "all_mock",
            "--search-config", "main_memory_longterm",
            "--runtime-config", "musa_single",
            "--kernelbench-root", str(self.eval_repo),
            "--max-attempts", "2",
            "--no-isolation",
            "--campaign-journal", str(journal),
        ]
        completed = subprocess.run(
            command,
            cwd=ROOT,
            env=self._env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
        )
        self.assertEqual(
            completed.returncode,
            0,
            msg=f"run-musa failed\nstdout:\n{completed.stdout[-2000:]}\nstderr:\n{completed.stderr[-2000:]}",
        )
        run_path = output / "run.json"
        self.assertTrue(run_path.is_file(), msg=f"missing run.json under {output}")
        return json.loads(run_path.read_text(encoding="utf-8"))

    def _run_context_driver(self, journal: Path, backend: str) -> dict:
        script = self.root / f"context_driver_{backend or 'none'}.py"
        script.write_text(CONTEXT_DRIVER, encoding="utf-8")
        completed = subprocess.run(
            [PYTHON, "-B", str(script), str(ROOT), str(self.task_dir), str(journal), backend],
            cwd=ROOT,
            env=self._env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
        )
        self.assertEqual(
            completed.returncode,
            0,
            msg=f"context driver({backend!r}) failed\nstdout:\n{completed.stdout[-3000:]}\nstderr:\n{completed.stderr[-3000:]}",
        )
        return json.loads(completed.stdout)

    def _assert_journal_metadata(self, journal: Path) -> dict:
        payload = json.loads(journal.read_text(encoding="utf-8"))
        self.assertEqual(payload["version"], JOURNAL_VERSION)
        self.assertEqual(payload["entry_count"], len(payload["entries"]))
        self.assertEqual(payload["entries_sha256"], _entries_sha256(payload["entries"]))
        self.assertEqual(payload["last_task_id"], TASK_ID)
        return payload

    def test_two_cli_processes_share_one_journal_and_record_run_stats(self):
        journal = self.root / "shared" / "campaign_journal.json"

        # Process 1: cold start, writes entries to the explicit journal path.
        first = self._run_musa_cli(self.root / "out1", journal)
        self.assertTrue(journal.is_file())
        written = self._assert_journal_metadata(journal)
        self.assertGreater(len(written["entries"]), 0)
        first_stats = first["stats"]
        self.assertEqual(first_stats["task_experience_journal_path"], str(journal))
        self.assertEqual(first_stats["task_experience_available"], 0)
        self.assertEqual(first_stats["task_experience_count"], 0)
        self.assertFalse(first_stats["task_experience_injected"])
        self.assertEqual(first_stats["task_experience_after_run"], len(written["entries"]))

        # Process 2: a brand-new interpreter reads the journal process 1 wrote.
        second = self._run_musa_cli(self.root / "out2", journal)
        second_stats = second["stats"]
        self.assertEqual(second_stats["task_experience_journal_path"], str(journal))
        self.assertEqual(second_stats["task_experience_available"], len(written["entries"]))
        self.assertGreater(second_stats["task_experience_available"], 0)
        self.assertGreater(second_stats["task_experience_count"], 0)
        self.assertTrue(second_stats["task_experience_injected"])
        after_second = self._assert_journal_metadata(journal)
        self.assertEqual(second_stats["task_experience_after_run"], len(after_second["entries"]))
        self.assertGreater(second_stats["task_experience_after_run"], second_stats["task_experience_available"])

        # Process 3: a different journal path is a cold start -> zero hits.
        other = self.root / "other" / "campaign_journal.json"
        third = self._run_musa_cli(self.root / "out3", other)
        third_stats = third["stats"]
        self.assertEqual(third_stats["task_experience_journal_path"], str(other))
        self.assertEqual(third_stats["task_experience_available"], 0)
        self.assertEqual(third_stats["task_experience_count"], 0)
        self.assertFalse(third_stats["task_experience_injected"])
        self.assertGreater(third_stats["task_experience_after_run"], 0)

    def test_second_process_injects_the_lesson_into_context_and_prompt_payload(self):
        journal = self.root / "shared_context" / "campaign_journal.json"
        first = self._run_musa_cli(self.root / "out_write", journal)
        self.assertEqual(first["stats"]["task_experience_available"], 0)
        written = self._assert_journal_metadata(journal)
        written_lessons = [str(entry.get("lesson") or "") for entry in written["entries"]]
        self.assertTrue(any(lesson.startswith("AVOID:") for lesson in written_lessons))

        # Process 2 (fresh interpreter): same journal, same synthetic MUSA task.
        musa = self._run_context_driver(journal, "musa")
        stats = musa["stats"]
        self.assertGreater(stats["task_experience_available"], 0)
        self.assertGreater(stats["task_experience_count"], 0)
        self.assertTrue(stats["task_experience_injected"])
        self.assertTrue(musa["long_term_counts"])
        self.assertGreater(sum(musa["long_term_counts"]), 0)
        self.assertTrue(musa["lessons"])
        self.assertTrue(all("CUDA" not in lesson for lesson in musa["lessons"]))
        # The real-provider prompt payload derives from the same context list,
        # so the lesson text that reaches an agent prompt is proven present.
        self.assertTrue(musa["prompt_entries"])
        self.assertTrue(any(entry.get("lesson") in written_lessons for entry in musa["prompt_entries"]))

        # Process 3 (fresh interpreter): same journal, CUDA backend -> zero hits.
        cuda = self._run_context_driver(journal, "cuda")
        cuda_stats = cuda["stats"]
        self.assertGreater(cuda_stats["task_experience_available"], 0)
        self.assertEqual(cuda_stats["task_experience_count"], 0)
        self.assertFalse(cuda_stats["task_experience_injected"])
        self.assertEqual(cuda["lessons"], [])
        self.assertEqual(cuda["prompt_entries"], [])

    def test_backend_tagged_generic_lesson_cannot_cross_backends(self):
        journal = self.root / "handcrafted" / "campaign_journal.json"
        _write_handcrafted_journal(
            journal,
            [
                {
                    "task_name": TASK_ID,
                    "op_type": "elementwise",
                    "backend": "musa",
                    "memory_scope": "generic",  # self-declared lie; must not win
                    "tags": ["musa", "b_library"],
                    "strategy": "handwritten_musa",
                    "outcome": "correct",
                    "failure_stage": None,
                    "failure_type": None,
                    "speedup": 1234.0,
                    "lesson": "REUSE cautiously: handcrafted backend-tagged lesson.",
                },
            ],
        )
        cuda = self._run_context_driver(journal, "cuda")
        self.assertGreater(cuda["stats"]["task_experience_available"], 0)
        self.assertEqual(cuda["stats"]["task_experience_count"], 0)
        self.assertFalse(cuda["stats"]["task_experience_injected"])
        self.assertEqual(cuda["lessons"], [])
        self.assertEqual(cuda["prompt_entries"], [])

        musa = self._run_context_driver(journal, "musa")
        self.assertEqual(musa["stats"]["task_experience_count"], 1)
        self.assertTrue(musa["stats"]["task_experience_injected"])
        self.assertTrue(musa["lessons"])
        self.assertEqual(
            set(musa["lessons"]),
            {"REUSE cautiously: handcrafted backend-tagged lesson."},
        )

    def test_backend_specific_scope_without_backend_tag_is_not_reused(self):
        journal = self.root / "blank_backend" / "campaign_journal.json"
        _write_handcrafted_journal(
            journal,
            [
                # Blank backend, missing backend key and whitespace backend all
                # declare backend_specific: none may reach a CUDA task.
                _handcrafted_entry("blank_backend_specific", backend="", scope="backend_specific"),
                _handcrafted_entry("missing_backend_specific", scope="backend_specific"),
                _handcrafted_entry("whitespace_backend_specific", backend="   ", scope="backend_specific"),
                # A properly tagged MUSA entry keeps the same journal useful
                # for the MUSA arm.
                _handcrafted_entry("properly_tagged_musa", backend="musa"),
            ],
        )
        cuda = self._run_context_driver(journal, "cuda")
        self.assertGreater(cuda["stats"]["task_experience_available"], 0)
        self.assertEqual(cuda["stats"]["task_experience_count"], 0)
        self.assertFalse(cuda["stats"]["task_experience_injected"])
        self.assertEqual(cuda["lessons"], [])
        self.assertEqual(cuda["prompt_entries"], [])

        musa = self._run_context_driver(journal, "musa")
        self.assertEqual(musa["stats"]["task_experience_count"], 1)
        self.assertTrue(musa["stats"]["task_experience_injected"])
        self.assertEqual(set(musa["lessons"]), {"REUSE cautiously: properly_tagged_musa."})

        # Backend-free generic entries may still travel cross-backend.
        generic_journal = self.root / "generic_only" / "campaign_journal.json"
        _write_handcrafted_journal(
            generic_journal,
            [_handcrafted_entry("backend_free_generic", backend="")],
        )
        generic_cuda = self._run_context_driver(generic_journal, "cuda")
        self.assertEqual(generic_cuda["stats"]["task_experience_count"], 1)
        self.assertTrue(generic_cuda["stats"]["task_experience_injected"])
        self.assertEqual(
            set(generic_cuda["lessons"]),
            {"REUSE cautiously: backend_free_generic."},
        )


class KbMusaRunMetaTelemetryTests(unittest.TestCase):
    """``run-kb-musa`` must expose the same memory_profile label as run-musa."""

    def test_kb_musa_run_meta_reports_memory_profile(self):
        with tempfile.TemporaryDirectory(prefix="t2_kbmeta_") as tmp:
            base = Path(tmp)
            env = _make_synthetic_env(base)
            output = base / "out"
            cache = base / "cache"
            candidate = base / "candidate.py"
            candidate.write_text("# kb-musa memory-profile telemetry\n", encoding="utf-8")
            journal = base / "campaign" / "journal.json"
            judge = _ScriptedJudge([_PASS])
            args = _base_args(env, output, cache) + [
                "--candidate", str(candidate),
                "--search-config", "main_memory_longterm",
                "--campaign-journal", str(journal),
            ]
            stdout = io.StringIO()
            with (
                _active(*_patched_synthetic(env, judge)),
                contextlib.redirect_stdout(stdout),
            ):
                code = main(args)
            self.assertEqual(code, 0)
            payload = json.loads((output / "run.json").read_text(encoding="utf-8"))
            meta = payload["run_meta"]
            self.assertEqual(meta["memory_profile"], "longterm")
            self.assertEqual(meta["search_profile"], "main_memory_longterm")
            # Direct-candidate mode never starts the workflow, so the explicit
            # campaign journal is not touched.
            self.assertFalse(journal.exists())


if __name__ == "__main__":
    unittest.main()
