#!/usr/bin/env python3
"""Re-score a MUSA candidate with the official run_task.py judge (no LLM, no API).

Two modes:

* ``--run-json <run.json | run dir>``: take ``best_code.py`` next to the run,
  invoke the judge, and write the result into that ``run.json`` (top-level
  ``judge`` plus a compact ``run_meta.judge`` block).  This is the B2
  framework-comparison path: both W3 arms can be judged by the same ruler.
* ``--candidate <model_new.py>``: judge a hand-written candidate directly and
  write a standalone payload.  Useful for a no-LLM A-tier hardware check.

The script never imports the evaluation repo as a package, never edits it, and
records the judge path + sha256 + git commit so the measurement is auditable.

Example::

    python scripts/run_musa_judge.py \
      --task-dir /root/MUSA_Operator_Compliance/musa_operator_eval/tasks/gemm_scale_leaky_relu_a \
      --candidate examples/musa/gemm_scale_leaky_relu_model_new.py \
      --eval-repo /root/MUSA_Operator_Compliance \
      --generated-dir /root/w3_0_generated/gemm_scale_leaky_relu_a \
      --output-dir /root/w3_fix_b2/a_tier
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.musa_judge import (  # noqa: E402
    MusaJudgeConfig,
    MusaJudgeError,
    attach_judge_to_run,
    find_run_candidate,
    infer_precision,
    run_musa_judge,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task-dir", type=Path, required=True, help="MUSA operator task package directory")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-json", type=Path, help="saved run.json (or its directory) whose best_code.py is judged")
    source.add_argument("--candidate", type=Path, help="candidate model_new.py to judge directly")
    parser.add_argument(
        "--eval-repo",
        type=Path,
        default=None,
        help="MUSA evaluation checkout; defaults to KERNELWEAVER_KERNELBENCH_ROOT.",
    )
    parser.add_argument("--runner", type=Path, default=None, help="explicit run_task.py path")
    parser.add_argument("--generated-dir", type=Path, default=None)
    parser.add_argument("--build-dir", type=Path, default=None)
    parser.add_argument("--precision", choices=("fp16", "bf16", "fp32"), default=None)
    parser.add_argument("--static-only", action="store_true", help="audit only; no device needed")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--python-exe", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--no-attach", action="store_true", help="do not write the judge block into run.json")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    repo = args.eval_repo
    if repo is None:
        import os

        raw_repo = os.environ.get("KERNELWEAVER_KERNELBENCH_ROOT")
        if not raw_repo:
            raise SystemExit("--eval-repo is required (or set KERNELWEAVER_KERNELBENCH_ROOT)")
        repo = Path(raw_repo)

    run_json_path: Path | None = None
    if args.run_json is not None:
        run_json_path = args.run_json / "run.json" if args.run_json.is_dir() else args.run_json
        candidate = find_run_candidate(run_json_path)
        output_dir = args.output_dir or (run_json_path.parent / "judge")
    else:
        candidate = args.candidate
        output_dir = args.output_dir or (
            args.output_json.parent if args.output_json is not None else Path(tempfile.mkdtemp(prefix="kw_musa_judge_"))
        )

    config = MusaJudgeConfig(
        eval_repo=repo,
        task_dir=args.task_dir,
        python_exe=args.python_exe or sys.executable,
        runner=args.runner,
        generated_dir=args.generated_dir,
        build_dir=args.build_dir,
        precision=args.precision,
        static_only=bool(args.static_only),
        timeout_seconds=int(args.timeout),
    )
    try:
        payload = run_musa_judge(config, candidate, output_dir)
    except MusaJudgeError as exc:
        print(f"judge_error={exc}", file=sys.stderr)
        return 3

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if run_json_path is not None and not args.no_attach:
        attach_judge_to_run(run_json_path, payload)
        print(f"attached={run_json_path}")

    print(f"judge=run_task passed={payload.get('passed')} rc={payload.get('returncode')} timed_out={payload.get('timed_out')}")
    print(
        f"judge_path={payload.get('runner')} sha256={payload.get('runner_sha256')} "
        f"repo_commit={payload.get('eval_repo_commit')} repo_dirty={payload.get('eval_repo_dirty')}"
    )
    print(f"precision={payload.get('precision') or infer_precision(args.task_dir)} report={payload.get('report_path')}")
    summary = payload.get("summary") or {}
    if summary:
        print(
            f"summary cases={summary.get('cases')} passed={summary.get('passed')} failed={summary.get('failed')} "
            f"skipped={summary.get('skipped')} exit_code={summary.get('exit_code')} "
            f"description={summary.get('exit_code_description')}"
        )
    if payload.get("report_error"):
        print(f"report_error={payload['report_error']}", file=sys.stderr)
    return 0 if payload.get("passed") else 2


if __name__ == "__main__":
    raise SystemExit(main())
