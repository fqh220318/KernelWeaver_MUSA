#!/usr/bin/env python3
"""Read-only retrieval coverage of the frozen MUSA public Wiki.

The report loads the fifteen tasks named by the frozen sample with the actual
``KernelBenchLoader`` on ``backend="musa"`` (the loader's MUSA path), verifies
that every loaded reference source matches the sample's recorded
``source_sha256``, and asks the frozen MUSA corpus for evidence per task.

``src/knowledge/public_wiki.py`` carries the pinned MUSA documentation prefixes in
its source allow-list, so the corpus is loaded through the real
``PublicKernelWiki`` engine.  A stricter MUSA-specific audit still runs first;
the report therefore exercises the production load path and the MUSA isolation
rules together.

Output is a JSON or Markdown report.  It never executes a kernel and makes no
correctness or speed claim.  When all fifteen tasks miss specialized pages the
report carries an explicit ``WARNING`` field and prints a warning to stderr.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
for entry in (str(ROOT), str(HERE)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from src.core.loader import KernelBenchLoader, KernelBenchLoadError  # noqa: E402
from src.knowledge.public_wiki import PublicKernelWiki  # noqa: E402

from audit_musa_wiki import (  # noqa: E402
    BACKEND,
    TARGET_ARCH,
    WIKI_ROOT,
    audit_musa_corpus,
)

DEFAULT_KB_ROOT = Path("/root/KernelBench-8d03771/KernelBench")
SAMPLE_SHA256 = "08d20f018942958eb1ce80af4d8d395204995f29d5aa0775740284e5076699d8"
EXPECTED_TASKS = 15
EXPECTED_PER_LEVEL = 5


class CoverageError(RuntimeError):
    """Raised when the frozen sample or a loaded task cannot be trusted."""


class MusaPublicKernelWiki(PublicKernelWiki):
    """MUSA corpus loaded through the real engine plus the stricter MUSA audit.

    ``PublicKernelWiki`` is now the actual load path for this corpus (its pinned
    source allow-list was extended additively with the MUSA documentation
    prefixes).  The stricter MUSA-specific audit still runs first so the
    coverage tool fails closed on CUDA transfer markers, wrong architecture or
    a tampered source excerpt even if the engine audit is narrowed later.
    """

    def __init__(self, path: Path | str = WIKI_ROOT, *, target_arch: str = TARGET_ARCH) -> None:
        corpus = Path(path)
        musa_audit = audit_musa_corpus(corpus)
        super().__init__(corpus, target_arch=target_arch)
        if self.corpus_sha256 != musa_audit["sha256"]:
            raise ValueError("MUSA audit and engine lock disagree on the corpus digest")
        self.musa_audit = musa_audit


def load_sample(path: Path) -> dict:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SAMPLE_SHA256:
        raise CoverageError(
            f"sample SHA256 mismatch: got {digest}, expected {SAMPLE_SHA256}; "
            "refusing to use a changed development sample"
        )
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CoverageError(f"sample is not valid UTF-8 JSON: {exc}") from exc
    samples = payload.get("samples")
    if not isinstance(samples, list) or len(samples) != EXPECTED_TASKS:
        raise CoverageError(f"sample must contain exactly {EXPECTED_TASKS} task entries")
    algorithm = payload.get("algorithm") or {}
    selection = payload.get("selection") or {}
    if algorithm.get("total") != EXPECTED_TASKS or selection.get("total") != EXPECTED_TASKS:
        raise CoverageError("sample metadata does not declare the frozen fifteen-task total")
    per_level = selection.get("per_level") or {}
    for level in ("1", "2", "3"):
        if per_level.get(str(level)) != EXPECTED_PER_LEVEL:
            raise CoverageError(f"sample selection.per_level[{level!r}] is not {EXPECTED_PER_LEVEL}")
    for entry in samples:
        if not isinstance(entry, dict) or not {"level", "problem_id", "source_sha256"} <= entry.keys():
            raise CoverageError(f"sample entry is malformed: {entry!r}")
    return payload


def load_task(loader: KernelBenchLoader, kb_root: Path, entry: dict):
    level = int(entry["level"])
    problem_id = int(entry["problem_id"])
    try:
        task = loader.load_official_problem(
            kb_root,
            level,
            problem_id,
            backend=BACKEND,
            semantics_enabled=False,
        )
    except KernelBenchLoadError as exc:
        raise CoverageError(f"L{level}P{problem_id}: MUSA loader failed: {exc}") from exc
    digest = hashlib.sha256(task.reference_code.encode("utf-8")).hexdigest()
    expected = str(entry["source_sha256"]).lower()
    if digest != expected:
        raise CoverageError(
            f"L{level}P{problem_id}: loaded reference SHA256 {digest} does not match the frozen "
            f"sample value {expected}; the KernelBench checkout is not the frozen source"
        )
    return task


def build_report(sample_path: Path, kb_root: Path, wiki_path: Path) -> dict:
    sample = load_sample(sample_path)
    wiki = MusaPublicKernelWiki(wiki_path)
    loader = KernelBenchLoader()
    rows: list[dict] = []
    for entry in sample["samples"]:
        task = load_task(loader, kb_root, entry)
        families = sorted(wiki.task_families(task))
        evidence = wiki.retrieve(task)
        specialized = [item for item in evidence if item["page_type"] == "kernel"]
        fallback = [item for item in evidence if item["page_type"] == "contract"]
        hardware = [item for item in evidence if item["page_type"] == "hardware"]
        covered = {
            family
            for item in specialized
            for family in item.get("operator_families") or []
        }
        rows.append(
            {
                "level": int(entry["level"]),
                "problem_id": int(entry["problem_id"]),
                "detected_families": families,
                "evidence_ids": [item["id"] for item in evidence],
                "specialized_pages": [item["id"] for item in specialized],
                "coverage_mode": "specialized" if specialized else "general_contract_only",
                "general_fallback": [item["id"] for item in fallback],
                "hardware_pages": [item["id"] for item in hardware],
                "families_outside_context_budget": sorted(covered ^ set(families)),
                "source_urls": sorted(
                    {
                        record["url"]
                        for item in evidence
                        for record in item.get("source_records") or []
                        if record.get("url")
                    }
                ),
            }
        )
    specialized_count = sum(row["coverage_mode"] == "specialized" for row in rows)
    zero_hits = [f"L{row['level']}P{row['problem_id']}" for row in rows if not row["specialized_pages"]]
    report = {
        "kind": "musa_public_wiki_coverage",
        "note": (
            "Retrieval coverage only; no correctness or speed claim. Tasks are loaded with "
            "KernelBenchLoader backend='musa' and verified against the frozen sample hashes."
        ),
        "sample": str(sample_path),
        "sample_sha256": SAMPLE_SHA256,
        "sample_verified": True,
        "kb_root": str(kb_root),
        "wiki_root": str(wiki_path),
        "corpus_sha256": wiki.corpus_sha256,
        "corpus_pages": wiki.audit["pages"],
        "architecture": TARGET_ARCH,
        "backend": BACKEND,
        "task_count": len(rows),
        "specialized_task_count": specialized_count,
        "general_fallback_task_count": len(rows) - specialized_count,
        "zero_hit_tasks": zero_hits,
        "tasks": rows,
    }
    if specialized_count == 0:
        report["WARNING"] = (
            "ALL FIFTEEN TASKS HAVE ZERO SPECIALIZED HITS against the MUSA corpus; "
            "treat the corpus as non-covering for this sample"
        )
    return report


def render_markdown(report: dict) -> str:
    lines = [
        "# MUSA public Wiki coverage (read-only)",
        "",
        f"- sample: `{report['sample']}`",
        f"- sample SHA256: `{report['sample_sha256']}` (verified)",
        f"- corpus: `{report['wiki_root']}`",
        f"- corpus SHA256: `{report['corpus_sha256']}`",
        f"- backend / architecture: `{report['backend']}` / `{report['architecture']}`",
        f"- tasks: {report['task_count']}; specialized: {report['specialized_task_count']}; "
        f"general fallback: {report['general_fallback_task_count']}",
    ]
    if report.get("WARNING"):
        lines += ["", f"> **WARNING: {report['WARNING']}**"]
    lines += [
        "",
        "| Level | Problem | Detected families | Evidence ids | Mode | Families outside budget |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in report["tasks"]:
        lines.append(
            "| {level} | {problem_id} | {families} | {evidence} | {mode} | {outside} |".format(
                level=row["level"],
                problem_id=row["problem_id"],
                families=", ".join(row["detected_families"]) or "-",
                evidence=", ".join(row["evidence_ids"]) or "-",
                mode=row["coverage_mode"],
                outside=", ".join(row["families_outside_context_budget"]) or "-",
            )
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, required=True, help="frozen KW-KBM-15K5 sample JSON")
    parser.add_argument("--kb-root", type=Path, default=DEFAULT_KB_ROOT, help="KernelBench checkout root")
    parser.add_argument("--wiki", type=Path, default=WIKI_ROOT, help="MUSA Wiki corpus directory")
    parser.add_argument("--json", type=Path, help="write the JSON report here (default stdout)")
    parser.add_argument("--md", type=Path, help="write a Markdown summary here")
    args = parser.parse_args(argv)
    for output in (args.json, args.md):
        if output and output.resolve().is_relative_to(args.wiki.resolve()):
            parser.error("coverage artifacts must stay outside the frozen corpus")
    try:
        report = build_report(args.sample, args.kb_root, args.wiki)
    except (CoverageError, ValueError, OSError) as exc:
        print(f"MUSA Wiki coverage failed: {exc}", file=sys.stderr)
        return 1
    if report.get("WARNING"):
        print(f"WARNING: {report['WARNING']}", file=sys.stderr)
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
    if args.md:
        args.md.parent.mkdir(parents=True, exist_ok=True)
        args.md.write_text(render_markdown(report), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
