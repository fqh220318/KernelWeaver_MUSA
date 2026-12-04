#!/usr/bin/env python3
"""Aggregate KernelWeaver-MUSA run.json files into a CNY budget ledger.

This is the KernelWeaver-side counterpart of the old PyramidKernel-MUSA
``scripts/musa_budget_ledger.py``.  It reads the ``run_meta`` block written by
``run-musa`` (tokens, provider identities, host/device provenance) and appends
one audit row per run to a JSONL ledger.

Cost source precedence for one run:

1. ``run_meta.cost_cny`` recorded by ``run-musa`` (computed from the per-run
   token totals and the prices passed at run time);
2. an estimate from ``--price-input`` / ``--price-output`` (CNY per 1M tokens);
3. ``null`` (usage only), which is never silently treated as zero.

Example::

    python scripts/musa_budget_ledger.py \
      --runs 'runs_w3_kw/*/*/run.json' \
      --price-input 3 --price-output 15 \
      --out /root/w3_fix_runs/ledger.jsonl --json
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

DEFAULT_SOFT_CNY = 40.0
DEFAULT_HARD_CNY = 50.0


def load_usage(run_path: Path) -> dict:
    payload = json.loads(run_path.read_text(encoding="utf-8"))
    meta = payload.get("run_meta") or {}
    tokens = meta.get("tokens") or {}
    prompt = tokens.get("prompt_tokens")
    completion = tokens.get("completion_tokens")
    prompt = int(prompt) if prompt is not None else None
    completion = int(completion) if completion is not None else None
    total = tokens.get("total_tokens")
    if total is None and prompt is not None and completion is not None:
        total = prompt + completion
    return {
        "run": str(run_path),
        "task": payload.get("task_name"),
        "framework": meta.get("framework"),
        "framework_commit": meta.get("framework_commit"),
        "profile": payload.get("run_profile"),
        "search": payload.get("search_profile"),
        "memory_profile": meta.get("memory_profile"),
        "guidance_profile": meta.get("guidance_profile"),
        "attempts_budget": meta.get("attempts_budget"),
        "backend": payload.get("backend") or meta.get("backend"),
        "device": meta.get("device"),
        "requests": int(tokens.get("requests") or 0),
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": int(total) if total is not None else None,
        "missing_usage_requests": int(tokens.get("missing_usage_requests") or 0),
        "accounting_status": tokens.get("accounting_status"),
        "model_ids": [
            {"role": entry.get("role"), "profile": entry.get("profile"), "model": entry.get("model")}
            for entry in ((meta.get("provider") or {}).get("providers") or [])
        ],
        "hostname": meta.get("hostname"),
        "snapshot_id": ((meta.get("environment") or {}).get("snapshot_id")),
        "device_instance_id": ((meta.get("environment") or {}).get("device_instance_id")),
        "recorded_cost_cny": meta.get("cost_cny"),
        "judge_commit": meta.get("judge_commit"),
        "judge": meta.get("judge"),
    }


def estimate_cny(
    prompt_tokens: int | None,
    completion_tokens: int | None,
    price_input: float | None,
    price_output: float | None,
) -> float | None:
    if price_input is None or price_output is None or prompt_tokens is None or completion_tokens is None:
        return None
    return prompt_tokens / 1_000_000 * price_input + completion_tokens / 1_000_000 * price_output


def resolve_cost(
    row: dict,
    price_input: float | None,
    price_output: float | None,
) -> tuple[float | None, str]:
    recorded = row.get("recorded_cost_cny")
    if isinstance(recorded, (int, float)) and not isinstance(recorded, bool):
        return round(float(recorded), 6), "recorded"
    estimated = estimate_cny(
        row["prompt_tokens"], row["completion_tokens"], price_input, price_output
    )
    if estimated is not None:
        return round(estimated, 6), "estimated"
    return None, "usage_only"


def decision(total_cny: float | None, soft: float, hard: float) -> str:
    if total_cny is None:
        return "usage_only"
    if total_cny >= hard:
        return "hard_stop"
    if total_cny >= soft:
        return "stop_new_requests"
    return "ok"


def expand_run_paths(patterns: list[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        matched = [Path(item) for item in glob.glob(pattern)]
        paths.extend(matched or [Path(pattern)])
    return [path for path in paths if path.name == "run.json" and path.is_file()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, help="run.json paths (globs allowed)")
    parser.add_argument("--price-input", type=float, default=None, help="CNY per 1M input tokens (fallback estimate)")
    parser.add_argument("--price-output", type=float, default=None, help="CNY per 1M output tokens (fallback estimate)")
    parser.add_argument("--gate-soft", type=float, default=DEFAULT_SOFT_CNY)
    parser.add_argument("--gate-hard", type=float, default=DEFAULT_HARD_CNY)
    parser.add_argument("--out", default=None, help="append per-run ledger rows to this JSONL file")
    parser.add_argument("--json", action="store_true", help="print the summary as JSON")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    paths = expand_run_paths(args.runs)
    if not paths:
        raise SystemExit("no run.json files matched")

    rows: list[dict] = []
    total_prompt = total_completion = total_requests = 0
    total_cny = 0.0
    cost_known = True
    for path in sorted(paths):
        row = load_usage(path)
        cost, source = resolve_cost(row, args.price_input, args.price_output)
        row["estimated_cny"] = cost
        row["cost_source"] = source
        rows.append(row)
        if row["prompt_tokens"] is None:
            total_prompt = None
        elif total_prompt is not None:
            total_prompt += row["prompt_tokens"]
        if row["completion_tokens"] is None:
            total_completion = None
        elif total_completion is not None:
            total_completion += row["completion_tokens"]
        total_requests += row["requests"]
        if cost is None:
            cost_known = False
        else:
            total_cny += cost

    total_cost = round(total_cny, 6) if cost_known else None
    summary = {
        "runs": len(rows),
        "requests": total_requests,
        "prompt_tokens": total_prompt,
        "completion_tokens": total_completion,
        "estimated_cny": total_cost,
        "cost_known": cost_known,
        "gate_soft_cny": args.gate_soft,
        "gate_hard_cny": args.gate_hard,
        "decision": decision(total_cost, args.gate_soft, args.gate_hard),
    }

    if args.out:
        target = Path(args.out)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        for row in rows:
            print(
                f"{row['task']}: profile={row['profile']} memory={row['memory_profile']} "
                f"requests={row['requests']} prompt={row['prompt_tokens']} "
                f"completion={row['completion_tokens']} cny={row['estimated_cny']} "
                f"source={row['cost_source']}"
            )
        print(json.dumps(summary, ensure_ascii=False))
    return 0 if summary["decision"] in {"ok", "usage_only"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
