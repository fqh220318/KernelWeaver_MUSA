from __future__ import annotations

import ast
import hashlib
import math
import re
import textwrap
from dataclasses import dataclass
from typing import Any


_ANCHOR_BEGIN = re.compile(r"^[ \t]*#\s*<<<IMPROVE:(?P<name>[^>]+)>>>[ \t]*$")
_ANCHOR_END = re.compile(r"^[ \t]*#\s*<<<END_IMPROVE>>>[ \t]*$")


class AnchorScaffoldError(ValueError):
    """A candidate cannot be merged into the trusted scaffold.

    Raised when the candidate edited text outside the IMPROVE anchors and
    neither the candidate nor the merged scaffold is valid Python: restoring
    the scaffold would turn a model repair back into a compilation error, so
    the caller must record a structured failure instead.
    """


@dataclass(frozen=True, slots=True)
class AnchorRegion:
    """One ``# <<<IMPROVE:name>>>`` .. ``# <<<END_IMPROVE>>>`` region."""

    name: str
    begin_start: int
    body_start: int
    body_end: int
    end: int


@dataclass(frozen=True, slots=True)
class AnchorScan:
    regions: list[AnchorRegion]
    errors: list[str]


def scan_anchor_regions(source_code: str) -> AnchorScan:
    """Parse IMPROVE anchors with one line-oriented scan.

    This is the only anchor parser in the package.  It rejects the shapes a
    regex-based non-greedy match used to swallow silently: an ``END`` marker
    without a begin, a nested begin, an unterminated region, and a duplicated
    anchor name (what a model produces when it repeats the whole module).
    """
    regions: list[AnchorRegion] = []
    errors: list[str] = []
    seen: set[str] = set()
    cursor = 0
    opened: tuple[str, int, int, int] | None = None
    for line_number, line in enumerate(source_code.splitlines(keepends=True), start=1):
        logical = line.rstrip("\r\n")
        begin = _ANCHOR_BEGIN.match(logical)
        if begin:
            name = str(begin.group("name")).strip()
            if opened is not None:
                errors.append(
                    f"line {line_number}: anchor {name!r} opens inside {opened[0]!r}"
                )
            if name in seen:
                errors.append(f"line {line_number}: duplicate anchor name {name!r}")
            seen.add(name)
            opened = (name, cursor, cursor + len(line), line_number)
        elif _ANCHOR_END.match(logical):
            if opened is None:
                errors.append(f"line {line_number}: END_IMPROVE marker without a begin marker")
            else:
                regions.append(
                    AnchorRegion(
                        name=opened[0],
                        begin_start=opened[1],
                        body_start=opened[2],
                        body_end=cursor,
                        end=cursor + len(line),
                    )
                )
                opened = None
        cursor += len(line)
    if opened is not None:
        errors.append(f"line {opened[3]}: anchor {opened[0]!r} has no END_IMPROVE marker")
    return AnchorScan(regions=regions, errors=errors)


def extract_anchor_names(source_code: str) -> list[str]:
    """Anchor names in marker order, for well-formed regions only."""
    return [region.name for region in scan_anchor_regions(source_code).regions]


def preserve_anchor_scaffold(original_code: str, candidate_code: str) -> bool:
    """Return True when only anchor bodies changed.

    This enforces that anchor names, marker order, and all non-anchor
    scaffold text remain identical between two versions of the same file.
    """
    original_parts = _scaffold_parts(original_code)
    return original_parts is not None and original_parts == _scaffold_parts(candidate_code)


def normalize_anchor_scaffold(original_code: str, candidate_code: str) -> str | None:
    """Put candidate anchor bodies into the trusted original scaffold.

    Language models occasionally reflow comments or whitespace outside the
    editable anchors even when every marker is intact.  Those changes are
    discarded only when they leave valid Python behind: when the candidate
    itself is a valid module it is kept verbatim, because that is the only way
    a repair outside the anchors (the class/function signature of an older
    scaffold, a missing import) survives this function instead of being
    reverted into a syntax error.

    Returns ``None`` for a structural violation (missing, duplicated,
    reordered, nested or unterminated markers).  Raises
    :class:`AnchorScaffoldError` when the candidate changed scaffold text and
    neither version is valid Python, because there is no safe merge.
    """
    original_scan = scan_anchor_regions(original_code)
    candidate_scan = scan_anchor_regions(candidate_code)
    if not original_scan.regions or original_scan.errors or candidate_scan.errors:
        return None
    original_names = [region.name for region in original_scan.regions]
    candidate_names = [region.name for region in candidate_scan.regions]
    if original_names != candidate_names:
        return None

    merged = _splice_anchor_bodies(original_code, original_scan, candidate_code, candidate_scan)
    if preserve_anchor_scaffold(original_code, candidate_code):
        return merged
    if _is_valid_python(candidate_code):
        return candidate_code
    if _is_valid_python(merged):
        return merged
    raise AnchorScaffoldError(
        "candidate changed the scaffold outside the IMPROVE anchors, and neither the "
        "candidate nor the merged scaffold is valid Python; refusing to restore invalid code"
    )


def changed_anchor_excerpts(
    root_code: str,
    candidate_code: str,
    anchor_names: list[str] | None = None,
    max_chars: int = 800,
) -> dict[str, str]:
    """Return compact realized edits for short-term cross-candidate memory."""
    root_bodies = _anchor_bodies(root_code)
    candidate_bodies = _anchor_bodies(candidate_code)
    selected = set(anchor_names or candidate_bodies)
    excerpts: dict[str, str] = {}
    for name, body in candidate_bodies.items():
        if name not in selected or body == root_bodies.get(name):
            continue
        cleaned = body.strip()
        excerpts[name] = cleaned if len(cleaned) <= max_chars else cleaned[: max_chars - 3] + "..."
    return excerpts


def apply_anchor_edit(source_code: str, anchor_name: str, new_body: str, operation: str = "replace") -> str:
    region = _find_anchor_region(source_code, anchor_name)
    if region is None:
        raise ValueError(f"Anchor '{anchor_name}' not found in source.")
    if operation not in {"replace", "append"}:
        raise ValueError(f"Unsupported anchor operation: {operation}")

    begin_marker = source_code[region.begin_start:region.body_start]
    end_marker = source_code[region.body_end:region.end]
    indent = re.match(r"^([ \t]*)", begin_marker).group(1)
    current_body = textwrap.dedent(source_code[region.body_start:region.body_end]).strip("\n")
    incoming_body = textwrap.dedent(new_body).strip("\n")
    if operation == "replace":
        logical_body = incoming_body
    else:
        pieces = [piece for piece in [current_body, incoming_body] if piece]
        logical_body = "\n".join(pieces)
    if logical_body:
        lines = logical_body.splitlines()
        rendered_body = "\n".join(f"{indent}{line}" if line else "" for line in lines) + "\n"
    else:
        rendered_body = ""
    return (
        f"{source_code[:region.begin_start]}"
        f"{begin_marker}{rendered_body}{end_marker}"
        f"{source_code[region.end:]}"
    )


def replace_anchor_body(source_code: str, anchor_name: str, new_body: str) -> str:
    return apply_anchor_edit(source_code, anchor_name, new_body, operation="replace")


def compare_values(actual: Any, expected: Any, tolerance: float = 1e-5) -> bool:
    torch = _maybe_import_torch()
    if torch is not None and isinstance(actual, torch.Tensor) and isinstance(expected, torch.Tensor):
        if actual.shape != expected.shape:
            return False
        if actual.dtype != expected.dtype:
            expected = expected.to(dtype=actual.dtype)
        return bool(torch.allclose(actual, expected.to(device=actual.device), rtol=tolerance, atol=tolerance))
    if isinstance(actual, float) or isinstance(expected, float):
        try:
            return math.isclose(float(actual), float(expected), rel_tol=tolerance, abs_tol=tolerance)
        except (TypeError, ValueError):
            return False
    if isinstance(actual, list) and isinstance(expected, list):
        if len(actual) != len(expected):
            return False
        return all(compare_values(left, right, tolerance) for left, right in zip(actual, expected))
    if isinstance(actual, tuple) and isinstance(expected, tuple):
        if len(actual) != len(expected):
            return False
        return all(compare_values(left, right, tolerance) for left, right in zip(actual, expected))
    if isinstance(actual, dict) and isinstance(expected, dict):
        if actual.keys() != expected.keys():
            return False
        return all(compare_values(actual[key], expected[key], tolerance) for key in actual)
    return actual == expected


def shorten_runtime(runtime: float | None) -> str:
    if runtime is None:
        return "n/a"
    return f"{runtime * 1_000_000:.1f} us"


def clone_value(value: Any) -> Any:
    torch = _maybe_import_torch()
    if torch is not None and isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, list):
        return [clone_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(clone_value(item) for item in value)
    if isinstance(value, dict):
        return {key: clone_value(item) for key, item in value.items()}
    return value


def normalized_code_hash(source_code: str) -> str:
    normalized = "\n".join(line.rstrip() for line in source_code.strip().splitlines())
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:12]


# Environment provenance lines document where a run executed; they are never
# the reason a candidate failed, so they never answer "why did this fail".
_ENVIRONMENT_LOG_KEYS = (
    "musa_platform=",
    "musa_device=",
    "musa_device_name=",
    "musa_device_count=",
    "torch_version=",
    "torch_musa_version=",
    "torchada_version=",
    "snapshot_id=",
    "device_instance_id=",
    "musa_visible_devices=",
    "musa_home=",
    "torch_extensions_dir=",
    "static_audit=requested",
)

# Lines a compiler or the evaluator itself uses to report a failure.  Matched
# case-insensitively against a single stripped log line.
_ERROR_LOG_MARKERS = (
    "error:",
    "fatal error",
    "traceback (most recent call last)",
    "static_audit_errors=",
    "static_audit failed",
    "compilation error",
    "error building extension",
    "musa extension build failed",
    "correctness_issue",
    "invalid_anchor_edit",
    "broken_anchor_markers",
)


def failure_log_excerpt(logs: list[str], max_length: int = 240) -> str | None:
    """First log line that reports the failure, not the last (provenance) one.

    ``logs`` is ordered "error first, environment last" by the evaluators, and
    a single entry may hold a multi-line compiler message.  The old
    ``logs[-1]`` excerpt therefore returned ``static_audit=requested`` or a
    generic ``RuntimeError: Error compiling objects for extension`` and hid the
    actionable line from the planning and debugging prompts.
    """
    for entry in logs:
        for line in str(entry).splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith(_ENVIRONMENT_LOG_KEYS):
                continue
            if any(marker in stripped.lower() for marker in _ERROR_LOG_MARKERS):
                return _truncate_excerpt(stripped, max_length)
    return None


def _truncate_excerpt(text: str, max_length: int) -> str:
    if len(text) <= max_length:
        return text
    return text[: max_length - 3] + "..."


def _find_anchor_region(source_code: str, anchor_name: str) -> AnchorRegion | None:
    for region in scan_anchor_regions(source_code).regions:
        if region.name == anchor_name:
            return region
    return None


def _scaffold_parts(source_code: str) -> tuple[tuple[str, str], ...] | None:
    """Everything except anchor bodies, as an order-sensitive comparison key."""
    scan = scan_anchor_regions(source_code)
    if scan.errors:
        return None
    parts: list[tuple[str, str]] = []
    cursor = 0
    for region in scan.regions:
        parts.append(("text", source_code[cursor:region.begin_start]))
        parts.append(("begin", source_code[region.begin_start:region.body_start]))
        parts.append(("anchor", region.name))
        parts.append(("end", source_code[region.body_end:region.end]))
        cursor = region.end
    parts.append(("text", source_code[cursor:]))
    return tuple(parts)


def _splice_anchor_bodies(
    original_code: str,
    original_scan: AnchorScan,
    candidate_code: str,
    candidate_scan: AnchorScan,
) -> str:
    rendered: list[str] = []
    cursor = 0
    for original_region, candidate_region in zip(original_scan.regions, candidate_scan.regions):
        rendered.append(original_code[cursor:original_region.body_start])
        rendered.append(candidate_code[candidate_region.body_start:candidate_region.body_end])
        cursor = original_region.body_end
    rendered.append(original_code[cursor:])
    return "".join(rendered)


def _is_valid_python(source_code: str) -> bool:
    try:
        ast.parse(source_code)
    except SyntaxError:
        return False
    return True


def _anchor_bodies(source_code: str) -> dict[str, str]:
    return {
        region.name: source_code[region.body_start:region.body_end]
        for region in scan_anchor_regions(source_code).regions
    }


def _maybe_import_torch():
    try:
        import torch  # type: ignore
    except Exception:
        return None
    return torch
