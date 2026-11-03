"""Versioned prompt-guidance activation for the agent prompts.

Guidance is an explicit, recorded experimental factor (default OFF).  The
caller resolves a profile from ``configs/guidance`` through
``src.config.resolve_prompt_guidance`` and records profile + sha256 in
``run_meta``; the evaluator, task contract, and judge are untouched.  With no
guidance set the prompt contract stays byte-identical.

This module is deliberately separate from ``workflow_guidance``: that field is
an evidence-loop task contract, while this is a frozen natural-language prior
whose exact bytes are identified by sha256.
"""

from __future__ import annotations

from typing import Any

GUIDANCE_PROMPT_ROLES = ("plan", "code", "debug", "search")

_PROMPT_GUIDANCE_TEXT = ""
_PROMPT_GUIDANCE_PROFILE: str | None = None


def set_prompt_guidance(text: str, profile: str | None = None) -> None:
    """Activate a versioned prompt-guidance block for this process."""
    global _PROMPT_GUIDANCE_TEXT, _PROMPT_GUIDANCE_PROFILE
    _PROMPT_GUIDANCE_TEXT = str(text or "").strip()
    _PROMPT_GUIDANCE_PROFILE = profile if _PROMPT_GUIDANCE_TEXT else None


def clear_prompt_guidance() -> None:
    """Return the prompts to the unguided (default) protocol."""
    set_prompt_guidance("", None)


def prompt_guidance_state() -> dict[str, Any]:
    """Recorded state of the active guidance block."""
    return {"profile": _PROMPT_GUIDANCE_PROFILE, "chars": len(_PROMPT_GUIDANCE_TEXT)}


def guidance_suffix(role: str) -> str:
    """The block appended to one agent role's prompt, or ``""`` when off."""
    if role not in GUIDANCE_PROMPT_ROLES or not _PROMPT_GUIDANCE_TEXT:
        return ""
    return "\n" + _PROMPT_GUIDANCE_TEXT + "\n"
