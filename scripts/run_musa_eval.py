#!/usr/bin/env python3
"""Run one KernelWeaver evaluator pass on a MUSA task, with no LLM/API calls.

Two task layouts are accepted:

* ``--task-dir``: a MUSA operator task package (``task.json`` + ``problem.py``,
  optionally ``public_cases.json``).  The loader reads the package's tier.
* ``--kernelbench-root/--level/--problem-id``: an official KernelBench problem
  directory, scaffolded with the MUSA A-tier device-kernel path.

The evaluator is the same ``KernelBenchPaperEvaluator`` the STARK workflow uses;
this script is a hardware smoke gate for the evaluator chain
(static audit -> compile -> correctness -> timing) and writes the exact
environment snapshot into the JSON result.

Example (010, A-tier task package)::

    KERNELWEAVER_KERNELBENCH_ROOT=/root/MUSA_Operator_Compliance \
    python scripts/run_musa_eval.py \
      --task-dir /root/MUSA_Operator_Compliance/musa_operator_eval/tasks/gemm_scale_leaky_relu_a \
      --candidate /root/kw-musa-tests/model_new.py \
      --device musa:0 --output-json /root/kw-musa-tests/result.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.core.loader import KernelBenchLoader, MusaTaskLoader  # noqa: E402
from src.evaluation.evaluator_paper import KernelBenchPaperEvaluator  # noqa: E402
from src.models import StarkConfig  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_argument_group("task source")
    source.add_argument("--task-dir", type=Path, help="MUSA operator task package directory")
    source.add_argument("--kernelbench-root", type=Path, help="KernelBench checkout root")
    source.add_argument("--level", type=int, default=1)
    source.add_argument("--problem-id", type=int)
    source.add_argument("--tier", default="A_kernel", choices=("A_kernel", "B_library"))
    parser.add_argument("--candidate", type=Path, required=True, help="candidate model_new.py / ModelNew source")
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--correct-trials", type=int, default=3)
    parser.add_argument("--perf-trials", type=int, default=10)
    parser.add_argument("--timing-method", default="cuda_event")
    parser.add_argument("--static-check", choices=("on", "off"), default="on")
    parser.add_argument("--no-isolation", action="store_true", help="run the evaluator in this process")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--verbose", action="store_true")
    return parser


def load_task(args: argparse.Namespace):
    if args.task_dir:
        return MusaTaskLoader().load_task_package(
            args.task_dir,
            backend="musa",
            semantics_enabled=False,
        )
    if args.kernelbench_root is None or args.problem_id is None:
        raise SystemExit("Use --task-dir, or --kernelbench-root together with --problem-id.")
    return KernelBenchLoader().load_official_problem(
        args.kernelbench_root,
        args.level,
        args.problem_id,
        backend="musa",
        tier=args.tier,
        semantics_enabled=False,
    )


def main() -> int:
    args = build_parser().parse_args()
    if args.no_isolation:
        os.environ["STARK_PAPER_EVAL_ISOLATION"] = "0"
    task = load_task(args)
    candidate = args.candidate.read_text(encoding="utf-8")
    config = StarkConfig(
        seed=args.seed,
        num_correct_trials=args.correct_trials,
        num_perf_trials=args.perf_trials,
        paper_num_warmup=3,
        paper_discard_first=1,
        device=args.device,
        timing_method=args.timing_method,
        kernelbench_static_check=(args.static_check == "on"),
        verbose=args.verbose,
    )
    result = KernelBenchPaperEvaluator().evaluate(task, candidate, config)
    payload: dict[str, Any] = {
        "task": {
            "name": task.name,
            "backend": task.backend,
            "benchmark_family": task.benchmark_family,
            "tags": list(task.tags),
            "source_origin": task.source_origin,
        },
        "candidate": str(args.candidate.resolve()),
        "device": args.device,
        "static_check": args.static_check,
        "result": dataclasses.asdict(result),
    }
    text = json.dumps(payload, indent=2, ensure_ascii=False, default=str)
    print(text)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + "\n", encoding="utf-8")
    return 0 if (result.compile_ok and result.correct) else 1


if __name__ == "__main__":
    raise SystemExit(main())
