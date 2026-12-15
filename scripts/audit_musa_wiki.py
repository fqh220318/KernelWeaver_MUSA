#!/usr/bin/env python3
"""Strict audit and freeze for the frozen MUSA public documentation Wiki.

The corpus is a retrieval-only knowledge base for the MUSA (``torch_musa``)
backend and the ``mp_22`` target architecture.  The runtime
``PublicKernelWiki`` source allow-list now carries the same pinned MUSA
documentation prefixes, so this corpus loads through the production engine.
This checker remains deliberately stricter than that shared audit: it enforces
the MUSA-only architecture-transfer ban, the exact ``[mp_22]`` architecture
list, per-excerpt SHA256 and profile/target consistency.  The corpus manifest
format (POSIX relative paths, per-file SHA256, aggregate digest) is reused from
``src.knowledge.public_wiki`` so a future runtime binding can verify the same
lock without translation.

Fail-closed rules:

* ``index.yaml`` declares ``knowledge_scope: public_general``, ``backend: musa``
  and ``architectures: [mp_22]`` exactly.
* Every source page points at an allow-listed, version-pinned public URL
  (MUSA SDK 4.3.x programming guide, PyTorch v2.2.0 API sources or the pinned
  arXiv attention paper), carries the expected revision, and stores an excerpt
  whose SHA256 matches the recorded value.
* Delivered guidance (index policy, data files, wiki pages) contains no CUDA,
  cuBLAS/cuDNN, SM 86 / SM-86, PTX/ldmatrix/cp.async, Blackwell/Ada, NVIDIA,
  Ampere or Hopper marker; no task id (including ``Problem 31`` / ``Kernel
  Bench``), fixed task shape (``8x8`` / ``8*8`` / ``(8, 8)``), historical
  candidate, private path (including Windows ``C:\\Users\\...``), speed-multiple
  or repeated-measurement/percentage claim.
* Source excerpts are provenance, never retrieval advice, and are scanned for
  the same architecture-transfer markers; ``verbatim_doc: true`` and the
  recorded SHA256 remain mandatory.  ``README.md`` and
  ``RESTRUCTURE_GAPS.md`` are scanned for architecture-transfer markers too.
* Every wiki page links known primary sources; operator families resolve in
  ``data/operators.yaml``; page ids are unique.
* ``corpus.lock.json`` must match every file; any edit fails until an explicit
  ``--freeze`` after review.
* When a search profile under ``configs/search`` points at this corpus, its
  ``operator_memory_target_arch`` must equal ``mp_22``.  Missing profiles are
  reported as ``checked: 0`` rather than treated as a failure.  For an explicit
  ``--wiki`` copy the profile path comparison is skipped (the copy is not the
  repository corpus) and the skip is reported in the audit result.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import re
import sys
from pathlib import Path
from urllib.parse import unquote, urlparse

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Reuse the runtime corpus hashing format.  Importing is safe: the function only
# walks index.yaml, data/, sources/ and wiki/ and never writes.
from src.knowledge.public_wiki import corpus_files, corpus_manifest

WIKI_ROOT = ROOT / "knowledge" / "musa_wiki_public"
BACKEND = "musa"
TARGET_ARCH = "mp_22"
KNOWLEDGE_SCOPE = "public_general"

# (host, path prefix, expected revision).  Exact host and path prefix matching,
# never a bare scheme check.
ALLOWED_SOURCES: tuple[tuple[str, str, str], ...] = (
    (
        "docs.mthreads.com",
        "/musa-sdk/version-4.3.x/programming_guide/",
        "MUSA SDK 4.3.x",
    ),
    (
        "raw.githubusercontent.com",
        "/pytorch/pytorch/v2.2.0/",
        "PyTorch v2.2.0",
    ),
    (
        "arxiv.org",
        "/abs/2205.14135v1",
        "arXiv 2205.14135v1",
    ),
)

REQUIRED_FIELDS = {
    "id",
    "title",
    "type",
    "knowledge_scope",
    "origin",
    "status",
    "confidence",
    "reproducibility",
}
SOURCE_FIELDS = {"url", "revision", "sha256", "fetched_on", "verbatim_doc"}
FORBIDDEN_KEYS = {
    "problem_ids",
    "problem_id",
    "task_name",
    "task_id",
    "performance_claims",
    "benchmark_results",
    "match",
    "shapes",
    "shape",
    "speedup",
    "best_code",
    "winner",
    "candidates",
}
PAGE_TYPES = {"kernel", "hardware", "contract", "source"}

# Task identity, historical-run and benchmark-outcome markers.  Applied to every
# corpus file, including verbatim source records.
_BENCHMARK_MARKER = re.compile(
    r"\b(?:kernelbench|kernel[-\s]+bench|ModelNew)\b"
    r"|\bL[1-4][_ -]?P\d{1,3}\b"
    r"|\bP\d{1,3}\b"
    r"|\bproblem[-\s]+(?:no\.?\s*)?\d{1,3}\b"
    r"|\bruns/"
    r"|\bbest_code\.py\b"
    r"|\b(?:winner|best[_ ]candidate|candidate[_ ]\d+)\b"
    r"|(?:\d+(?:\.\d+)?)\s*[x\u00d7]\s*(?:speedup|faster|\u52a0\u901f\u6bd4)"
    r"|(?:\d+(?:\.\d+)?)\s*\u500d",
    re.IGNORECASE,
)

# Architecture-transfer markers.  Substring matching is intentional so that
# embedded uses in identifiers are also detected in guidance and source excerpts.
_ARCH_TRANSFER = re.compile(
    r"cuda|cublas|cudnn|nvcc|tensorrt|wmma"
    r"|\bsm[.\s_-]?\d{1,3}(?:[.\s_-]?\d{1,3})?\b"
    r"|nvidia|ampere|hopper|blackwell|\bada\b|ptx|ldmatrix|cp\.async",
    re.IGNORECASE,
)

# Private / historical roots.  Public toolkit paths such as /usr/local/musa are
# allowed; only user, hidden, project-private or Windows profile locations are
# rejected.
_PRIVATE_PATH = re.compile(
    r"/root/|/home/|autodl|KernelWeaver|MUSA_Operator|musa_sync|hidden/|private/"
    r"|[A-Za-z]:[\\/]+(?:Users|Documents and Settings)\b",
    re.IGNORECASE,
)

# Fixed task shapes such as ``8x8``, ``8*8``, ``8 by 8``, ``8, 8``,
# ``16×16`` or ``(8, 8)`` in delivered guidance.  Bracketed pairs such as the
# ``[2, 2]`` capability record are not task shapes.
_FIXED_SHAPE = re.compile(
    r"\b\d{1,4}\s*[x\u00d7]\s*\d{1,4}\b"
    r"|\b\d{1,4}\s*\*\s*\d{1,4}\b"
    r"|\b\d{1,4}\s+by\s+\d{1,4}\b"
    r"|(?<![\[(])\b\d{1,2}\s*,\s*\d{1,2}\b"
    r"|\(\s*\d{1,4}\s*,\s*\d{1,4}(?:\s*,\s*\d{1,4})*\s*\)"
)

# Speed-multiple claims in delivered guidance.
_SPEED_CLAIM = re.compile(
    r"speedup|speed-up|faster|\u52a0\u901f\u6bd4|(?:\d+(?:\.\d+)?)\s*[x\u00d7]\b|(?:\d+(?:\.\d+)?)\s*\u500d",
    re.IGNORECASE,
)

# Repeated-measurement counts or percentage claims in delivered guidance.
_MEASUREMENT_CLAIM = re.compile(
    r"\b(?:N|\d+)\s+times\b"
    r"|\bN\s*(?:[xX]\b|\u00d7)"
    r"|\b\d+(?:\.\d+)?\s*percent\b"
    r"|\b(?:two|three|four|five|six|seven|eight|nine|ten|\d+)[-\s]+fold\b"
    r"|%",
    re.IGNORECASE,
)

_FRONTMATTER = re.compile(r"^---\s*\r?\n(.*?)\r?\n---\s*\r?\n(.*)", re.DOTALL)


def _normal(value: object) -> str:
    return str(value).strip().lower()


def _all_keys(value: object):
    if isinstance(value, dict):
        for key, nested in value.items():
            yield key
            yield from _all_keys(nested)
    elif isinstance(value, list):
        for nested in value:
            yield from _all_keys(nested)


def _split_frontmatter(text: str) -> tuple[dict, str]:
    match = _FRONTMATTER.match(text)
    if not match:
        raise ValueError("Markdown page requires YAML frontmatter")
    frontmatter = yaml.safe_load(match.group(1))
    if not isinstance(frontmatter, dict):
        raise ValueError("Markdown frontmatter must be a mapping")
    return frontmatter, match.group(2)


def _canonical_excerpt(body: str) -> bytes:
    # Stable across editors: one trailing newline, no leading/trailing blanks.
    return (body.strip() + "\n").encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _repeated_unquote(raw: str, rounds: int = 3) -> str:
    """Percent-decode repeatedly so double-encoded separators/traversal surface."""
    value = raw
    for _ in range(rounds):
        decoded = unquote(value)
        if decoded == value:
            break
        value = decoded
    return value


def _check_source_url(frontmatter: dict, filename: str) -> None:
    raw = str(frontmatter.get("url") or "")
    parsed = urlparse(raw)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError(f"{filename}: source URL must be an absolute https URL: {raw!r}")

    decoded_raw = _repeated_unquote(raw)
    decoded = urlparse(decoded_raw)
    decode_chain = "\n".join((raw, unquote(raw), unquote(unquote(raw)))).lower()
    encoded_separator = "%2f" in decode_chain or "%5c" in decode_chain
    decoded_segments = [segment.split(";", 1)[0] for segment in decoded.path.split("/")]
    traversal = (
        any(segment == ".." for segment in decoded_segments)
        or ".." in decoded.path.split("/")
    )
    if (
        "?" in raw
        or "#" in raw
        or "@" in parsed.netloc
        or "?" in decoded_raw
        or "#" in decoded_raw
        or "@" in decoded.netloc
        or parsed.query
        or parsed.fragment
        or parsed.username
        or parsed.password
        or decoded.query
        or decoded.fragment
        or decoded.username
        or decoded.password
        or encoded_separator
    ):
        raise ValueError(
            f"{filename}: source URL must not carry credentials, query, fragment "
            f"or encoded separators: {raw!r}"
        )
    if traversal or "\\" in decoded.path:
        raise ValueError(
            f"{filename}: source URL must not contain '..' path segments "
            f"or backslashes: {raw!r}"
        )
    matches = [
        entry
        for entry in ALLOWED_SOURCES
        if parsed.hostname == entry[0] and parsed.path.startswith(entry[1])
    ]
    if not matches:
        raise ValueError(
            f"{filename}: source URL is outside the versioned MUSA allow-list: {raw!r}"
        )
    expected_revision = matches[0][2]
    if str(frontmatter.get("revision") or "") != expected_revision:
        raise ValueError(
            f"{filename}: revision must be {expected_revision!r} for this pinned source, "
            f"got {frontmatter.get('revision')!r}"
        )


def _forbid_arch_transfer(raw: str, filename: str, context: str) -> None:
    if _ARCH_TRANSFER.search(raw):
        raise ValueError(
            f"{filename}: architecture-transfer marker (CUDA/SM86/NVIDIA) in {context}"
        )


def _forbid_guidance_tokens(raw: str, filename: str) -> None:
    _forbid_arch_transfer(raw, filename, "delivered guidance")
    if _FIXED_SHAPE.search(raw):
        raise ValueError(f"{filename}: fixed task shape in delivered guidance")
    if _SPEED_CLAIM.search(raw):
        raise ValueError(f"{filename}: speed-multiple claim in delivered guidance")
    if _MEASUREMENT_CLAIM.search(raw):
        raise ValueError(
            f"{filename}: repeated-measurement count or percentage claim in delivered guidance"
        )


def _scan_common(raw: str, filename: str) -> None:
    if _BENCHMARK_MARKER.search(raw):
        raise ValueError(f"{filename}: benchmark/task-identity marker in public corpus")
    if _PRIVATE_PATH.search(raw):
        raise ValueError(f"{filename}: private or historical path in public corpus")


def audit_profiles(wiki_root: Path = WIKI_ROOT) -> dict:
    """Assert profile target_arch matches this corpus when a MUSA profile exists.

    A ``--wiki`` copy is audited for content and lock integrity only; profile
    paths under ``configs/search`` always point at the canonical repository
    corpus, so path comparison against a temporary copy would be a false
    positive.  Profile consistency is therefore enforced for the canonical
    corpus path and explicitly reported as skipped for a copy.
    """
    search_dir = ROOT / "configs" / "search"
    rows: list[dict] = []
    if wiki_root.resolve() != WIKI_ROOT.resolve():
        return {
            "checked": 0,
            "profiles": rows,
            "note": "corpus copy outside the canonical repository path; profile path consistency skipped",
        }
    if not search_dir.is_dir():
        return {"checked": 0, "profiles": rows, "note": "configs/search not present"}
    wiki_resolved = wiki_root.resolve()
    for file in sorted(search_dir.glob("*.yaml")):
        payload = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
        if not isinstance(payload, dict):
            continue
        configured = payload.get("operator_memory_path")
        target = payload.get("operator_memory_target_arch")
        resolved = None
        if configured:
            candidate = Path(str(configured)).expanduser()
            if not candidate.is_absolute():
                candidate = ROOT / candidate
            resolved = candidate.resolve()
        if resolved == wiki_resolved:
            rows.append(
                {
                    "profile": file.name,
                    "operator_memory_path": str(configured),
                    "operator_memory_target_arch": target,
                }
            )
            if _normal(target) != TARGET_ARCH:
                raise ValueError(
                    f"configs/search/{file.name}: profile points at the MUSA corpus but "
                    f"operator_memory_target_arch is {target!r}, expected {TARGET_ARCH!r}"
                )
        elif _normal(target) == TARGET_ARCH and resolved is not None:
            raise ValueError(
                f"configs/search/{file.name}: operator_memory_target_arch is {TARGET_ARCH!r} "
                f"but operator_memory_path is not the MUSA corpus: {configured!r}"
            )
    note = (
        "no profile targets the MUSA corpus yet; consistency assertion deferred to tests"
        if not rows
        else "profile target_arch consistent with index.yaml"
    )
    return {"checked": len(rows), "profiles": rows, "note": note}


def audit_musa_corpus(path: Path | str = WIKI_ROOT, *, check_lock: bool = True) -> dict:
    """Validate the frozen MUSA corpus; raise ValueError on any violation."""
    path = Path(path)
    if not path.is_dir():
        raise ValueError(f"MUSA Wiki does not exist: {path}")
    index_path = path / "index.yaml"
    if not index_path.is_file():
        raise ValueError(f"MUSA Wiki is missing index.yaml: {path}")
    index_raw = index_path.read_text(encoding="utf-8")
    try:
        metadata = yaml.safe_load(index_raw)
    except yaml.YAMLError as exc:
        raise ValueError(f"index.yaml is not valid YAML: {exc}") from exc
    if not isinstance(metadata, dict):
        raise ValueError("index.yaml must contain a mapping")
    if metadata.get("knowledge_scope") != KNOWLEDGE_SCOPE:
        raise ValueError("Strict MUSA retrieval requires knowledge_scope: public_general")
    if _normal(metadata.get("backend")) != BACKEND:
        raise ValueError(f"index.yaml must declare backend: {BACKEND!r}")
    if metadata.get("architectures") != [TARGET_ARCH]:
        raise ValueError(
            f"index.yaml architectures must be exactly [{TARGET_ARCH!r}], "
            f"got {metadata.get('architectures')!r}"
        )
    policy = metadata.get("policy") or {}
    if not isinstance(policy, dict):
        raise ValueError("index.yaml policy must be a mapping")
    if int(policy.get("max_entries", 0)) <= 0:
        raise ValueError("index.yaml policy.max_entries must be positive")
    constraints = policy.get("global_constraints") or []
    if not constraints or not all(str(item).strip() for item in constraints):
        raise ValueError("index.yaml policy.global_constraints must be a non-empty list")

    families_path = path / "data" / "operators.yaml"
    aliases_path = path / "data" / "aliases.yaml"
    if not families_path.is_file() or not aliases_path.is_file():
        raise ValueError("MUSA Wiki requires data/operators.yaml and data/aliases.yaml")
    families = yaml.safe_load(families_path.read_text(encoding="utf-8"))
    if not isinstance(families, dict) or not families:
        raise ValueError("data/operators.yaml must contain a non-empty mapping")
    for family, rule in families.items():
        if not isinstance(rule, dict):
            raise ValueError(f"Operator family {family!r} must be a mapping")
        any_symbols = rule.get("any") or []
        groups = rule.get("all_groups") or []
        if not any_symbols and not groups:
            raise ValueError(f"Operator family {family!r} needs 'any' or 'all_groups'")
        if not all(isinstance(item, str) and item for item in any_symbols):
            raise ValueError(f"Operator family {family!r} has a non-string 'any' entry")
        for group in groups:
            if not group or not all(isinstance(item, str) and item for item in group):
                raise ValueError(f"Operator family {family!r} has an invalid 'all_groups' entry")
    aliases = yaml.safe_load(aliases_path.read_text(encoding="utf-8"))
    if not isinstance(aliases, dict):
        raise ValueError("data/aliases.yaml must contain a mapping")
    for canonical, variants in aliases.items():
        if canonical not in families:
            raise ValueError(f"data/aliases.yaml names unknown operator family {canonical!r}")
        if not isinstance(variants, list) or not all(isinstance(item, str) for item in variants):
            raise ValueError(f"data/aliases.yaml entry {canonical!r} must be a list of strings")

    _scan_common(index_raw, "index.yaml")
    _forbid_guidance_tokens(index_raw, "index.yaml")

    pages: dict[str, dict] = {}
    sources: dict[str, dict] = {}
    for file in corpus_files(path):
        relative = file.relative_to(path).as_posix()
        raw = file.read_text(encoding="utf-8")
        _scan_common(raw, relative)
        suffix = file.suffix
        if suffix == ".md":
            frontmatter, body = _split_frontmatter(raw)
            missing = REQUIRED_FIELDS - frontmatter.keys()
            if missing:
                raise ValueError(f"{relative}: missing provenance fields {sorted(missing)}")
            page_id = str(frontmatter.get("id") or "")
            if not page_id:
                raise ValueError(f"{relative}: page id must be non-empty")
            if page_id in pages:
                raise ValueError(f"{relative}: duplicate page id {page_id!r}")
            page_type = _normal(frontmatter.get("type"))
            if page_type not in PAGE_TYPES:
                raise ValueError(f"{relative}: unsupported page type {frontmatter.get('type')!r}")
            if frontmatter.get("knowledge_scope") != KNOWLEDGE_SCOPE:
                raise ValueError(f"{relative}: knowledge_scope must be {KNOWLEDGE_SCOPE!r}")
            if frontmatter.get("origin") != "public_documentation":
                raise ValueError(f"{relative}: origin must be public_documentation")
            if frontmatter.get("status") != "reviewed":
                raise ValueError(f"{relative}: status must be reviewed")
            if _normal(frontmatter.get("confidence")) not in {"source-reported", "inferred"}:
                raise ValueError(f"{relative}: confidence must be source-reported or inferred")
            if frontmatter.get("reproducibility") != "documentation":
                raise ValueError(f"{relative}: reproducibility must be documentation")
            forbidden = set(_all_keys(frontmatter)) & FORBIDDEN_KEYS
            if forbidden:
                raise ValueError(f"{relative}: task-specific fields {sorted(forbidden)}")
            if page_type == "source":
                if not relative.startswith("sources/"):
                    raise ValueError(f"{relative}: source pages must live under sources/")
                missing_source = SOURCE_FIELDS - frontmatter.keys()
                if missing_source:
                    raise ValueError(f"{relative}: source record missing {sorted(missing_source)}")
                if frontmatter.get("verbatim_doc") is not True:
                    raise ValueError(f"{relative}: source record requires verbatim_doc: true")
                _check_source_url(frontmatter, relative)
                _forbid_arch_transfer(raw, relative, "source record")
                digest = _sha256(_canonical_excerpt(body))
                recorded = _normal(frontmatter.get("sha256"))
                if digest != recorded:
                    raise ValueError(
                        f"{relative}: excerpt SHA256 {digest} does not match recorded {recorded}"
                    )
                sources[page_id] = frontmatter
            else:
                if not relative.startswith("wiki/"):
                    raise ValueError(f"{relative}: wiki pages must live under wiki/")
                architectures = [_normal(item) for item in frontmatter.get("architectures") or []]
                if TARGET_ARCH not in architectures:
                    raise ValueError(f"{relative}: wiki page must declare architectures {TARGET_ARCH!r}")
                backends = [_normal(item) for item in frontmatter.get("backends") or []]
                if BACKEND not in backends:
                    raise ValueError(f"{relative}: wiki page must declare backend {BACKEND!r}")
                source_ids = frontmatter.get("sources") or []
                if not source_ids or not all(isinstance(item, str) for item in source_ids):
                    raise ValueError(f"{relative}: wiki page requires a non-empty sources list")
                if page_type == "kernel":
                    page_families = frontmatter.get("operator_families") or []
                    if not page_families:
                        raise ValueError(f"{relative}: kernel page requires operator_families")
                    unknown = sorted(set(page_families) - set(families))
                    if unknown:
                        raise ValueError(f"{relative}: unknown operator families {unknown}")
                _forbid_guidance_tokens(raw, relative)
            pages[page_id] = {"path": relative, "frontmatter": frontmatter, "body": body}
        elif suffix in {".yaml", ".yml"}:
            try:
                payload = yaml.safe_load(raw)
            except yaml.YAMLError as exc:
                raise ValueError(f"{relative}: invalid YAML: {exc}") from exc
            if not isinstance(payload, dict):
                raise ValueError(f"{relative}: YAML data must be a mapping")
            forbidden = set(_all_keys(payload)) & FORBIDDEN_KEYS
            if forbidden:
                raise ValueError(f"{relative}: task-specific fields {sorted(forbidden)}")
            _forbid_guidance_tokens(raw, relative)
        else:
            raise ValueError(f"{relative}: unexpected corpus file type")

    for extra in ("README.md", "RESTRUCTURE_GAPS.md"):
        extra_path = path / extra
        if extra_path.is_file():
            _forbid_arch_transfer(
                extra_path.read_text(encoding="utf-8"), extra, "corpus documentation"
            )

    for page_id, page in pages.items():
        page_type = _normal(page["frontmatter"].get("type"))
        if page_type == "source":
            continue
        for source_id in page["frontmatter"].get("sources") or []:
            if source_id not in sources:
                raise ValueError(f"{page['path']}: missing primary source {source_id!r}")

    manifest = corpus_manifest(path)
    if check_lock:
        lock_path = path / "corpus.lock.json"
        if not lock_path.is_file():
            raise ValueError("MUSA Wiki is missing corpus.lock.json; review and run --freeze")
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        if lock.get("version") != manifest["version"] or lock.get("sha256") != manifest["sha256"]:
            raise ValueError("MUSA Wiki changed since freeze; review and explicitly freeze a new version")
        if lock.get("files") != manifest["files"]:
            lock_files = lock.get("files") or {}
            changed = sorted(
                (set(manifest["files"]) ^ set(lock_files))
                | {
                    name
                    for name, digest in manifest["files"].items()
                    if lock_files.get(name) != digest
                }
            )
            raise ValueError(
                f"MUSA Wiki changed since freeze; review and explicitly freeze a new version "
                f"(changed files: {', '.join(changed)})"
            )
    profile_check = audit_profiles(path)
    return {
        "scope": KNOWLEDGE_SCOPE,
        "backend": BACKEND,
        "architectures": [TARGET_ARCH],
        "pages": len(pages),
        "source_pages": sorted(sources),
        "source_urls": {page_id: sources[page_id]["url"] for page_id in sorted(sources)},
        "profiles": profile_check,
        **manifest,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wiki", type=Path, default=WIKI_ROOT, help="MUSA Wiki corpus directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify corpus and lock (default)")
    mode.add_argument(
        "--freeze",
        action="store_true",
        help="explicitly re-freeze reviewed content and retrieval data",
    )
    args = parser.parse_args(argv)
    try:
        if args.freeze:
            audit_musa_corpus(args.wiki, check_lock=False)
            manifest = corpus_manifest(args.wiki)
            manifest["frozen_at"] = datetime.now(timezone.utc).isoformat()
            (args.wiki / "corpus.lock.json").write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
            )
        result = audit_musa_corpus(args.wiki)
    except (ValueError, OSError) as exc:
        print(f"MUSA Wiki audit failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2) + "\n", end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
