"""Reroot a second search phase on a validated first-phase candidate.

This follows the colleague's phase-two concept without invoking CUDA NCU.
Only correctness validated candidates can become the new root.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from typing import Any

from ..core.workflow import run_workflow
from ..models import RunResult, StarkConfig, TaskSpec


@dataclass(slots=True)
class PhaseRun:
    result: RunResult
    phase1_result: RunResult
    transition: dict[str, Any]


def run_two_phase(task: TaskSpec, config: StarkConfig, provider, evaluator, *,
                  workflow: str, split_attempts: int) -> PhaseRun:
    total = int(config.max_attempts)
    if total < 2 or not 1 <= split_attempts < total:
        raise ValueError("phase-two split must be between 1 and max_attempts - 1")
    first = run_workflow(task, replace(config, max_attempts=split_attempts),
                         provider, evaluator, workflow=workflow)
    best = first.nodes[first.best_node_id]
    transition: dict[str, Any] = {
        "status": "skipped_no_validated_seed",
        "split_attempts": split_attempts,
        "remaining_attempts": total - split_attempts,
        "phase1_best_node_id": best.node_id,
        "phase1_best_status": best.status,
        "phase1_best_runtime": best.runtime,
        "phase2_root": None,
        "diagnostics_delta": None,
        "diagnostics_status": "unavailable",
        "diagnostics_reason": "mcu_not_configured",
    }
    if not best.correct or best.node_id == "root":
        if best.correct:
            transition["status"] = "skipped_no_new_seed"
        return PhaseRun(result=first, phase1_result=first, transition=transition)

    transition["status"] = "rerooted"
    transition["phase2_root"] = {
        "source_node_id": best.node_id,
        "code_sha256": hashlib.sha256(best.code.encode("utf-8")).hexdigest(),
        "validated_correct": True,
    }
    second_task = replace(task, source_code=best.code, grounded_regions=[],
                          phase_transition=transition)
    second = run_workflow(second_task, replace(config, max_attempts=total - split_attempts),
                          provider, evaluator, workflow=workflow)
    return PhaseRun(result=second, phase1_result=first, transition=transition)
