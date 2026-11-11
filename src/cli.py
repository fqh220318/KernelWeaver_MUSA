"""Command line entrypoints for the KernelWeaver baseline."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .config import (
    asset_path,
    agent_provider_profile,
    agent_provider_profile_choices,
    backend_choices,
    default_setting,
    evaluator_profile,
    evaluator_profile_choices,
    experiment_profile,
    kernelbench_evaluator_kind,
    legacy_evaluation_profile_name,
    legacy_preset_name,
    load_env_file,
    measurement_profile,
    measurement_profile_choices,
    path_setting,
    profile_path,
    prompt_guidance_choices,
    provider_choices,
    provider_defaults,
    resolve_agent_provider_profile,
    resolve_evaluator_profile,
    resolve_measurement_profile,
    resolve_prompt_guidance,
    resolve_run_profile,
    resolve_runtime_profile,
    resolve_search_profile,
    resolve_task_profile,
    run_profile_choices,
    runtime_profile,
    runtime_profile_choices,
    search_profile,
    search_profile_choices,
    task_profile_choices,
    validate_backend,
    workflow_choices,
)
from .core.loader import KernelBenchLoader, MusaTaskLoader
from .core.workflow import _evaluation_to_root_node, _new_stats, _record_failure, run_stark, run_workflow
from .demo import build_demo_tasks
from .evaluation import (
    DemoEvaluator,
    KernelBenchPaperEvaluator,
    MusaJudgeConfig,
    TritonEvaluator,
    attach_judge_to_run,
    load_validation,
    run_musa_judge,
    verify_kernelbench_run,
)
from .evaluation import musa_runtime
from .experiment import (
    aggregate_batch_rows,
    batch_output_dir_name,
    candidate_attempt_stats,
    format_speedup,
    load_task_manifest,
    runtime_for_mode,
    speedup_for_mode,
    write_batch_csv,
    build_paper_summary_report,
    write_paper_summary_report,
)
from .experiment.resource_cost import summarize_http
from .io import load_run, save_run
from .models import RunResult, StarkConfig
from .providers import (
    GUIDANCE_PROMPT_ROLES,
    ClaudeCompatibleConfig,
    ClaudeCompatibleProvider,
    LocalCudaLLMConfig,
    LocalCudaLLMProvider,
    MockProvider,
    OpenAICompatibleProvider,
    RoleRoutedProvider,
    clear_prompt_guidance,
    prompt_guidance_state,
    set_prompt_guidance,
)
from .triton_tasks import build_triton_tasks
from .utils import shorten_runtime

DEFAULT_KERNELBENCH_ROOT = path_setting("kernelbench_root")
DEFAULT_KERNELBENCH_MANIFEST = path_setting("default_manifest")
DEFAULT_KERNELBENCH_PAPER_MANIFEST = path_setting("paper_manifest")
WORKFLOW_CHOICES = workflow_choices()
BACKEND_CHOICES = backend_choices()
EXPERIMENT_CHOICES = run_profile_choices()
SEARCH_CHOICES = search_profile_choices()
EVALUATOR_CHOICES = evaluator_profile_choices()
MEASUREMENT_CHOICES = measurement_profile_choices()
PROVIDER_CHOICES = provider_choices()
ROUTE_CHOICES = agent_provider_profile_choices()
TASK_CHOICES = task_profile_choices()
RUNTIME_CHOICES = runtime_profile_choices()
ROLE_PROVIDER_CHOICES = ["inherit", *PROVIDER_CHOICES]
MUSA_JUDGE_CHOICES = ("builtin", "run_task")


def _demo_task_map() -> dict[str, Any]:
    return {task.name: task for task in build_demo_tasks()}


def _triton_task_map() -> dict[str, Any]:
    return {task.name: task for task in build_triton_tasks()}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stark", description="Run the KernelWeaver baseline workflows.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_demo = subparsers.add_parser("run-demo", help="Run a demo task.")
    _add_shared_run_arguments(run_demo, sorted(_demo_task_map().keys()))

    run_triton = subparsers.add_parser("run-triton", help="Run a built-in Triton toy task.")
    _add_shared_run_arguments(run_triton, None)

    run_kernelbench = subparsers.add_parser("run-kernelbench", help="Run one KernelBench task.")
    _add_kernelbench_run_arguments(run_kernelbench)

    run_musa = subparsers.add_parser("run-musa", help="Run one MUSA operator task package.")
    _add_musa_run_arguments(run_musa)

    run_kernelbench_batch = subparsers.add_parser("run-kernelbench-batch", help="Run a task manifest.")
    run_kernelbench_batch.add_argument("--manifest", default=None, help="Path to a YAML or JSON manifest file.")
    _add_kernelbench_run_arguments(run_kernelbench_batch, include_problem_flags=False)

    verify_kernelbench = subparsers.add_parser("verify-kernelbench", help="Re-run the best KernelBench candidate.")
    verify_kernelbench.add_argument("path", type=str, help="Path to a saved run.json")
    verify_kernelbench.add_argument("--kernelbench-root", default=DEFAULT_KERNELBENCH_ROOT)
    verify_kernelbench.add_argument("--output", type=str, default=None)

    report_paper = subparsers.add_parser("report-paper", help="Build a paper-style summary report.")
    report_paper.add_argument("paths", nargs="+", type=str, help="Summary files or directories that contain summary.json")
    report_paper.add_argument("--output-dir", required=True, type=str)
    report_paper.add_argument("--title", default="KernelWeaver Paper Summary")

    show_parser = subparsers.add_parser("show-run", help="Show a saved run summary.")
    show_parser.add_argument("path", type=str)

    summarize = subparsers.add_parser("summarize-runs", help="Print one compact line per saved run.")
    summarize.add_argument("paths", nargs="+", type=str)
    return parser


def _add_shared_run_arguments(parser: argparse.ArgumentParser, task_choices: list[str] | None) -> None:
    if task_choices is None:
        parser.add_argument("--task", required=True)
    else:
        parser.add_argument("--task", required=True, choices=task_choices)
    parser.add_argument("--experiment", "--run-profile", dest="run_profile", default=default_setting("run_profile"), choices=EXPERIMENT_CHOICES)
    parser.add_argument("--max-attempts", type=int, default=None)
    parser.add_argument("--epsilon", type=float, default=None)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--provider", default=None, choices=PROVIDER_CHOICES)
    parser.add_argument("--search-config", "--search-profile", dest="search_profile", default=None, choices=SEARCH_CHOICES)
    parser.add_argument("--route-config", "--agent-provider-profile", dest="agent_provider_profile", default=None, choices=ROUTE_CHOICES)
    _add_provider_routing_arguments(parser)
    parser.add_argument("--env-file", default=None)
    parser.add_argument("--verbose", action="store_true")


def _add_kernelbench_run_arguments(parser: argparse.ArgumentParser, include_problem_flags: bool = True) -> None:
    parser.add_argument("--experiment", "--run-profile", dest="run_profile", default="main", choices=EXPERIMENT_CHOICES)
    parser.add_argument("--kernelbench-root", default=None)
    if include_problem_flags:
        parser.add_argument("--level", type=int, required=True)
        parser.add_argument("--problem-id", type=int, required=True)
    parser.add_argument("--backend", default=None, choices=BACKEND_CHOICES)
    parser.add_argument("--workflow", default=None, choices=WORKFLOW_CHOICES)
    parser.add_argument("--task-config", default=None, choices=TASK_CHOICES, help="Advanced: choose a named task manifest under configs/tasks.")
    parser.add_argument("--runtime-config", default=None, choices=RUNTIME_CHOICES, help="Advanced: choose a runtime profile under configs/runtime.")
    parser.add_argument("--search-config", "--search-profile", dest="search_profile", default=None, choices=SEARCH_CHOICES)
    parser.add_argument("--evaluator-config", "--evaluator-profile", dest="evaluator_profile", default=None, choices=EVALUATOR_CHOICES)
    parser.add_argument("--measurement-config", "--measurement-profile", dest="measurement_profile", default=None, choices=MEASUREMENT_CHOICES)
    parser.add_argument("--route-config", "--agent-provider-profile", dest="agent_provider_profile", default=None, choices=ROUTE_CHOICES)
    parser.add_argument("--max-attempts", type=int, default=None)
    parser.add_argument("--epsilon", type=float, default=None)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--provider", default=None, choices=PROVIDER_CHOICES)
    _add_provider_routing_arguments(parser)
    parser.add_argument("--env-file", default=None)
    parser.add_argument("--verbose", action="store_true")


def _add_musa_run_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--task-dir",
        "--task-package",
        dest="task_dir",
        required=True,
        help="MUSA operator task package directory (task.json + problem.py).",
    )
    parser.add_argument("--experiment", "--run-profile", dest="run_profile", default="quick", choices=EXPERIMENT_CHOICES)
    parser.add_argument("--workflow", default=None, choices=WORKFLOW_CHOICES)
    parser.add_argument("--runtime-config", default="musa_single", choices=RUNTIME_CHOICES)
    parser.add_argument("--kernelbench-root", default=None)
    parser.add_argument("--search-config", "--search-profile", dest="search_profile", default=None, choices=SEARCH_CHOICES)
    parser.add_argument("--evaluator-config", "--evaluator-profile", dest="evaluator_profile", default=None, choices=EVALUATOR_CHOICES)
    parser.add_argument("--measurement-config", "--measurement-profile", dest="measurement_profile", default=None, choices=MEASUREMENT_CHOICES)
    parser.add_argument("--route-config", "--agent-provider-profile", dest="agent_provider_profile", default=None, choices=ROUTE_CHOICES)
    parser.add_argument("--max-attempts", type=int, default=None)
    parser.add_argument("--epsilon", type=float, default=None)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--provider", default=None, choices=PROVIDER_CHOICES)
    _add_provider_routing_arguments(parser)
    parser.add_argument("--env-file", default=None)
    parser.add_argument(
        "--candidate",
        default=None,
        help="Direct no-LLM candidate: evaluate this model_new.py once instead of running the search workflow.",
    )
    parser.add_argument("--device", default="musa:0", help="MUSA device used by the evaluator (default musa:0).")
    parser.add_argument("--static-check", choices=("on", "off"), default="on")
    parser.add_argument("--correct-trials", type=int, default=None)
    parser.add_argument("--perf-trials", type=int, default=None)
    parser.add_argument("--timing-method", default=None)
    parser.add_argument(
        "--guidance",
        default=None,
        choices=prompt_guidance_choices(),
        help="Versioned prompt-guidance profile under configs/guidance (default OFF).",
    )
    parser.add_argument(
        "--memory-profile",
        default=None,
        help="Recorded memory arm label; derived from the search profile when omitted.",
    )
    parser.add_argument(
        "--no-isolation",
        action="store_true",
        help="Run the evaluator in-process instead of a spawned worker (smoke runs only).",
    )
    parser.add_argument(
        "--judge",
        default="builtin",
        choices=MUSA_JUDGE_CHOICES,
        help="builtin = KernelBenchPaperEvaluator; run_task = re-score best_code.py with the MUSA judge.",
    )
    parser.add_argument("--judge-repo", default=None, help="MUSA evaluation checkout (defaults to KERNELWEAVER_KERNELBENCH_ROOT).")
    parser.add_argument("--judge-python", default=None, help="Python executable used for the judge subprocess.")
    parser.add_argument("--judge-runner", default=None, help="Explicit run_task.py path.")
    parser.add_argument("--judge-generated-dir", default=None)
    parser.add_argument("--judge-build-dir", default=None)
    parser.add_argument("--judge-precision", default=None, choices=("fp16", "bf16", "fp32"))
    parser.add_argument("--judge-static-only", action="store_true")
    parser.add_argument("--judge-timeout", type=int, default=1800)
    parser.add_argument("--price-input", type=float, default=None, help="CNY per 1M prompt tokens (ledger estimate).")
    parser.add_argument("--price-output", type=float, default=None, help="CNY per 1M completion tokens (ledger estimate).")
    parser.add_argument("--verbose", action="store_true")


def _add_provider_routing_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--plan-provider", default=None, choices=ROLE_PROVIDER_CHOICES)
    parser.add_argument("--code-provider", default=None, choices=ROLE_PROVIDER_CHOICES)
    parser.add_argument("--debug-provider", default=None, choices=ROLE_PROVIDER_CHOICES)
    parser.add_argument("--search-provider", default=None, choices=ROLE_PROVIDER_CHOICES)


def _resolve_run_name(args: argparse.Namespace) -> str:
    return resolve_run_profile(getattr(args, "run_profile", None))


def _resolve_search_name(args: argparse.Namespace, run_name: str) -> str:
    return resolve_search_profile(getattr(args, "search_profile", None), run_name)


def _resolve_evaluator_name(args: argparse.Namespace, run_name: str) -> str:
    return resolve_evaluator_profile(getattr(args, "evaluator_profile", None), run_name)


def _resolve_measurement_name(args: argparse.Namespace, run_name: str) -> str:
    return resolve_measurement_profile(getattr(args, "measurement_profile", None), run_name)


def _resolve_route_name(args: argparse.Namespace, run_name: str) -> str:
    return resolve_agent_provider_profile(getattr(args, "agent_provider_profile", None), run_name)


def _resolve_task_name(args: argparse.Namespace, run_name: str) -> str:
    return resolve_task_profile(getattr(args, "task_config", None), run_name)


def _resolve_runtime_name(args: argparse.Namespace, run_name: str) -> str:
    return resolve_runtime_profile(getattr(args, "runtime_config", None), run_name)


def _resolve_runtime_settings(args: argparse.Namespace, run_name: str) -> dict[str, Any]:
    return runtime_profile(_resolve_runtime_name(args, run_name))


def _resolve_provider_name(args: argparse.Namespace, run_name: str) -> str:
    if getattr(args, "provider", None):
        return str(args.provider)
    experiment = experiment_profile(run_name)
    return str(experiment.get("provider", default_setting("provider")))


def _resolve_backend(args: argparse.Namespace, run_name: str) -> str:
    if getattr(args, "backend", None):
        return validate_backend(args.backend)
    experiment = experiment_profile(run_name)
    return validate_backend(experiment.get("backend", default_setting("backend")))


def _resolve_workflow(args: argparse.Namespace, run_name: str) -> str:
    if getattr(args, "workflow", None):
        return str(args.workflow)
    experiment = experiment_profile(run_name)
    return str(experiment.get("workflow", default_setting("workflow")))


def _resolve_semantics_settings(run_name: str) -> dict[str, Any]:
    experiment = experiment_profile(run_name)
    raw = experiment.get("semantics", {})
    if not isinstance(raw, dict):
        raw = {}
    return {
        "enabled": bool(raw.get("enabled", True)),
        "mode": str(raw.get("mode", "rule")),
        "max_anchor_hints": int(raw.get("max_anchor_hints", 6)),
    }


def _resolve_env_file(args: argparse.Namespace, run_name: str) -> str:
    if getattr(args, "env_file", None):
        return str(args.env_file)
    runtime_settings = _resolve_runtime_settings(args, run_name)
    return str(runtime_settings.get("env_file", path_setting("env_file")))


def _resolve_kernelbench_root(args: argparse.Namespace, run_name: str) -> str:
    if getattr(args, "kernelbench_root", None):
        return str(args.kernelbench_root)
    runtime_settings = _resolve_runtime_settings(args, run_name)
    return str(runtime_settings.get("kernelbench_root", path_setting("kernelbench_root")))


def _resolve_manifest_path(args: argparse.Namespace, run_name: str) -> Path:
    if getattr(args, "manifest", None):
        return Path(str(args.manifest))
    return profile_path("tasks", _resolve_task_name(args, run_name))


def _resolve_provider_routing(args: argparse.Namespace, run_name: str) -> dict[str, str]:
    provider_name = _resolve_provider_name(args, run_name)
    route_name = _resolve_route_name(args, run_name)
    route = agent_provider_profile(route_name)

    def _pick(explicit_attr: str, route_key: str) -> str:
        explicit = getattr(args, explicit_attr, None)
        raw_value = explicit if explicit is not None else route.get(route_key, "inherit")
        chosen = str(raw_value or "inherit")
        return provider_name if chosen == "inherit" else chosen

    return {
        "provider_name": provider_name,
        "agent_provider_profile": route_name,
        "plan_provider": _pick("plan_provider", "plan_provider"),
        "code_provider": _pick("code_provider", "code_provider"),
        "debug_provider": _pick("debug_provider", "debug_provider"),
        "search_provider": _pick("search_provider", "search_provider"),
    }


def _apply_runtime_device_env(runtime_settings: dict[str, Any]) -> None:
    """Export only the visibility variable that belongs to the runtime profile.

    ``musa_single`` sets ``device_type: musa``; exporting CUDA_VISIBLE_DEVICES
    there would be misleading on a box where torch.cuda is an alias shim, and
    the MUSA evaluator uses the MUSA variable.  Existing CUDA profiles have no
    ``device_type`` and keep the original behavior.
    """
    device_type = str(runtime_settings.get("device_type") or "").strip().lower()
    if device_type == "musa":
        musa_visible = runtime_settings.get("musa_visible_devices")
        if musa_visible is not None and "MUSA_VISIBLE_DEVICES" not in os.environ:
            os.environ["MUSA_VISIBLE_DEVICES"] = str(musa_visible)
        return
    if runtime_settings.get("cuda_visible_devices") and "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(runtime_settings["cuda_visible_devices"])


def _build_provider(args: argparse.Namespace, run_name: str):
    routing = _resolve_provider_routing(args, run_name)
    search_settings = search_profile(_resolve_search_name(args, run_name))
    runtime_settings = _resolve_runtime_settings(args, run_name)
    _apply_runtime_device_env(runtime_settings)

    def _provider_overrides() -> dict[str, Any]:
        return {
            key: search_settings[key]
            for key in ["plan_temperature", "code_temperature", "debug_temperature", "timeout_seconds", "max_retries"]
            if key in search_settings
        }

    def _config_payload(raw: dict[str, Any], allowed_keys: set[str]) -> dict[str, Any]:
        return {key: value for key, value in raw.items() if key in allowed_keys}

    def _instantiate_single_provider(name: str, overrides: dict[str, Any]):
        if name == "mock":
            return MockProvider()
        if name == "openai-compatible":
            provider = OpenAICompatibleProvider.from_env(provider_defaults(name))
            return provider.with_overrides(**overrides) if overrides else provider
        if name == "micu-compatible":
            provider = OpenAICompatibleProvider.from_env(
                provider_defaults(name),
                env_prefix="MICU",
            )
            return provider.with_overrides(**overrides) if overrides else provider
        if name == "claude-compatible":
            provider = ClaudeCompatibleProvider.from_env(
                _config_payload(
                    provider_defaults(name),
                    set(ClaudeCompatibleConfig.__dataclass_fields__.keys()),
                )
            )
            return provider.with_overrides(**overrides) if overrides else provider
        if name == "local-cudallm":
            provider = LocalCudaLLMProvider(
                LocalCudaLLMConfig(
                    **_config_payload(
                        provider_defaults(name),
                        set(LocalCudaLLMConfig.__dataclass_fields__.keys()),
                    )
                )
            )
            return provider.with_overrides(**overrides) if overrides else provider
        raise SystemExit(f"Unsupported provider: {name}")

    resolved_names = {routing["plan_provider"], routing["code_provider"], routing["debug_provider"], routing["search_provider"]}
    if any(name in {"openai-compatible", "micu-compatible", "claude-compatible"} for name in resolved_names):
        load_env_file(_resolve_env_file(args, run_name))
    overrides = _provider_overrides()
    instances = {name: _instantiate_single_provider(name, overrides) for name in sorted(resolved_names)}
    if len(instances) == 1:
        return instances[next(iter(instances))]
    return RoleRoutedProvider(
        plan_provider=instances[routing["plan_provider"]],
        code_provider=instances[routing["code_provider"]],
        debug_provider=instances[routing["debug_provider"]],
        search_provider=instances[routing["search_provider"]],
    )


def _close_provider(provider) -> None:
    close_fn = getattr(provider, "close", None)
    if callable(close_fn):
        close_fn()


def _build_config(args: argparse.Namespace, run_name: str) -> StarkConfig:
    search_name = _resolve_search_name(args, run_name)
    eval_commands = {"run-kernelbench", "run-kernelbench-batch", "run-musa"}
    evaluator_name = _resolve_evaluator_name(args, run_name) if getattr(args, "command", "") in eval_commands else "quick"
    measurement_name = _resolve_measurement_name(args, run_name) if getattr(args, "command", "") in eval_commands else "quick"
    route = _resolve_provider_routing(args, run_name)
    search_settings = search_profile(search_name)
    evaluator_settings = evaluator_profile(evaluator_name)
    measure_settings = measurement_profile(measurement_name)
    runtime_settings = _resolve_runtime_settings(args, run_name)
    semantics_settings = _resolve_semantics_settings(run_name)
    max_attempts = int(getattr(args, "max_attempts", None) or search_settings.get("max_attempts", 6))
    epsilon = float(getattr(args, "epsilon", None) if getattr(args, "epsilon", None) is not None else search_settings.get("epsilon", 0.4))
    operator_memory_enabled = bool(
        search_settings.get("operator_memory_enabled", search_settings.get("domain_wiki_enabled", False))
    )
    operator_memory_path_value = search_settings.get("operator_memory_path", search_settings.get("domain_wiki_path"))
    operator_memory_arch = search_settings.get(
        "operator_memory_target_arch", search_settings.get("domain_wiki_target_arch")
    )
    operator_memory_experimental_ids = search_settings.get(
        "operator_memory_experimental_page_ids",
        search_settings.get("domain_wiki_experimental_page_ids") or [],
    )
    return StarkConfig(
        max_attempts=max_attempts,
        search_policy_path=(str(asset_path(str(search_settings["search_policy_path"])).resolve())
                            if search_settings.get("search_policy_path") else None),
        epsilon=epsilon,
        root_child_limit=int(search_settings.get("root_child_limit", 2)),
        dead_branch_threshold=int(search_settings.get("dead_branch_threshold", 2)),
        leaderboard_size=int(search_settings.get("leaderboard_size", 3)),
        context_limit=int(search_settings.get("context_limit", 5)),
        benchmark_loops=int(measure_settings.get("benchmark_loops", 50)),
        warmup_loops=int(measure_settings.get("warmup_loops", 5)),
        verbose=bool(getattr(args, "verbose", False)),
        run_profile=run_name,
        search_profile=search_name,
        evaluator_profile=evaluator_name,
        measurement_profile=measurement_name,
        provider_name=route["provider_name"],
        agent_provider_profile=route["agent_provider_profile"],
        plan_provider=route["plan_provider"],
        code_provider=route["code_provider"],
        debug_provider=route["debug_provider"],
        search_provider=route["search_provider"],
        preset=legacy_preset_name(search_name),
        evaluation_profile=legacy_evaluation_profile_name(measurement_name),
        kernelbench_evaluator=kernelbench_evaluator_kind(evaluator_name),
        num_correct_trials=int(measure_settings.get("num_correct_trials", 1)),
        num_perf_trials=int(measure_settings.get("num_perf_trials", 10)),
        paper_num_warmup=int(measure_settings.get("paper_num_warmup", 5)),
        paper_discard_first=int(measure_settings.get("paper_discard_first", 1)),
        device=(str(runtime_settings["device"]) if runtime_settings.get("device") else None),
        timing_method=str(measure_settings.get("timing_method", "cuda_event")),
        kernelbench_static_check=(
            bool(runtime_settings["kernelbench_static_check"])
            if "kernelbench_static_check" in runtime_settings else None
        ),
        reference_modes=list(evaluator_settings.get("reference_modes") or ["torch_eager"]),
        paper_eval_timeout_seconds=int(evaluator_settings.get("paper_eval_timeout_seconds", 900)),
        semantics_enabled=semantics_settings["enabled"],
        semantics_mode=semantics_settings["mode"],
        semantics_max_anchor_hints=semantics_settings["max_anchor_hints"],
        long_term_memory_enabled=bool(search_settings.get("long_term_memory_enabled", False)),
        long_term_memory_path=(str(Path(getattr(args, "output_dir", "runs")) / "long_term_memory.json")
                               if search_settings.get("long_term_memory_enabled", False) else None),
        long_term_memory_top_k=int(search_settings.get("long_term_memory_top_k", 4)),
        long_term_memory_exploration_ratio=float(search_settings.get("long_term_memory_exploration_ratio", 0.0)),
        local_tuning_enabled=bool(search_settings.get("local_tuning_enabled", False)),
        local_tuning_max_attempts=int(search_settings.get("local_tuning_max_attempts", 2)),
        local_tuning_start_attempt=int(search_settings.get("local_tuning_start_attempt", 3)),
        profile_feedback_enabled=bool(search_settings.get("profile_feedback_enabled", False)),
        profile_feedback_timeout_seconds=int(search_settings.get("profile_feedback_timeout_seconds", 240)),
        evidence_workflow_enabled=bool(search_settings.get("evidence_workflow_enabled", False)),
        operator_memory_enabled=operator_memory_enabled,
        operator_memory_public_only=bool(search_settings.get("operator_memory_public_only", False)),
        operator_memory_public_corpus=bool(search_settings.get("operator_memory_public_corpus", False)),
        operator_memory_path=(str(asset_path(str(operator_memory_path_value)).resolve())
                              if operator_memory_enabled and operator_memory_path_value else None),
        operator_memory_target_arch=(str(operator_memory_arch) if operator_memory_arch else None),
        operator_memory_experimental_page_ids=[
            str(item) for item in operator_memory_experimental_ids
        ],
        domain_wiki_enabled=bool(search_settings.get("domain_wiki_enabled", False)),
        domain_wiki_path=(str(asset_path(str(search_settings["domain_wiki_path"])).resolve())
                          if search_settings.get("domain_wiki_enabled") and search_settings.get("domain_wiki_path") else None),
        domain_wiki_target_arch=(str(search_settings.get("domain_wiki_target_arch"))
                                 if search_settings.get("domain_wiki_target_arch") else None),
        domain_wiki_experimental_page_ids=[
            str(item) for item in search_settings.get("domain_wiki_experimental_page_ids") or []
        ],
    )


def _kernelbench_evaluator(backend: str, evaluator_name: str):
    del backend
    del evaluator_name
    return KernelBenchPaperEvaluator()


def _run_demo(args: argparse.Namespace) -> int:
    run_name = _resolve_run_name(args)
    task = _demo_task_map()[args.task]
    provider = _build_provider(args, run_name)
    try:
        result = run_stark(task, _build_config(args, run_name), provider, DemoEvaluator())
        return _save_and_print(result, args.output_dir)
    finally:
        _close_provider(provider)


def _run_triton(args: argparse.Namespace) -> int:
    run_name = _resolve_run_name(args)
    task_map = _triton_task_map()
    if args.task not in task_map:
        raise SystemExit(f"Unknown Triton task: {args.task}")
    provider = _build_provider(args, run_name)
    try:
        result = run_stark(task_map[args.task], _build_config(args, run_name), provider, TritonEvaluator())
        return _save_and_print(result, args.output_dir)
    finally:
        _close_provider(provider)


def _run_kernelbench(args: argparse.Namespace) -> int:
    run_name = _resolve_run_name(args)
    backend = _resolve_backend(args, run_name)
    workflow = _resolve_workflow(args, run_name)
    loader = KernelBenchLoader()
    config = _build_config(args, run_name)
    task = loader.load_official_problem(
        _resolve_kernelbench_root(args, run_name),
        args.level,
        args.problem_id,
        backend=backend,
        semantics_enabled=config.semantics_enabled,
        semantics_mode=config.semantics_mode,
        semantics_max_anchor_hints=config.semantics_max_anchor_hints,
    )
    provider = _build_provider(args, run_name)
    try:
        result = run_workflow(task, config, provider, _kernelbench_evaluator(backend, config.evaluator_profile or "quick"), workflow=workflow)
        return _save_and_print(result, args.output_dir)
    finally:
        _close_provider(provider)


def _run_musa(args: argparse.Namespace) -> int:
    """Run one MUSA operator task package through the STARK search workflow.

    This is the MUSA counterpart of ``run-kernelbench``.  It keeps the same
    provider/route/search/memory machinery, evaluates with the
    ``KernelBenchPaperEvaluator`` (or re-scores the final candidate with the
    official ``run_task.py`` judge when ``--judge run_task`` is set), and writes
    a KernelBench-shaped ``run.json`` plus the MUSA provenance block.
    """
    run_name = _resolve_run_name(args)
    config = _build_config(args, run_name)
    config.device = str(getattr(args, "device", None) or config.device or "musa:0")
    config.kernelbench_static_check = str(getattr(args, "static_check", "on")) == "on"
    if getattr(args, "correct_trials", None) is not None:
        config.num_correct_trials = int(args.correct_trials)
    if getattr(args, "perf_trials", None) is not None:
        config.num_perf_trials = int(args.perf_trials)
    if getattr(args, "timing_method", None):
        config.timing_method = str(args.timing_method)

    guidance = resolve_prompt_guidance(getattr(args, "guidance", None), run_name)
    if guidance is None:
        clear_prompt_guidance()
        config.prompt_guidance_profile = None
        config.prompt_guidance_sha256 = None
        config.prompt_guidance_chars = None
    else:
        set_prompt_guidance(guidance["text"], guidance["profile"])
        config.prompt_guidance_profile = str(guidance["profile"])
        config.prompt_guidance_sha256 = str(guidance["sha256"])
        config.prompt_guidance_chars = int(guidance["chars"])

    previous_isolation = os.environ.get("STARK_PAPER_EVAL_ISOLATION")
    if getattr(args, "no_isolation", False):
        os.environ["STARK_PAPER_EVAL_ISOLATION"] = "0"

    task = MusaTaskLoader().load_task_package(
        args.task_dir,
        backend="musa",
        semantics_enabled=config.semantics_enabled,
        semantics_mode=config.semantics_mode,
        semantics_max_anchor_hints=config.semantics_max_anchor_hints,
    )
    workflow = _resolve_workflow(args, run_name)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cost_log_path = output_dir / "cost_http.jsonl"
    cost_env_keys = ("PYRAMID_COST_LOG", "PYRAMID_COST_TASK", "PYRAMID_COST_METHOD")
    previous_cost_env = {key: os.environ.get(key) for key in cost_env_keys}
    os.environ["PYRAMID_COST_LOG"] = str(cost_log_path)
    os.environ["PYRAMID_COST_TASK"] = task.name
    os.environ["PYRAMID_COST_METHOD"] = "run-musa"
    wall_start = time.monotonic()
    started_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    provider = None
    direct_candidate = getattr(args, "candidate", None)
    try:
        if direct_candidate:
            candidate_code = Path(str(direct_candidate)).read_text(encoding="utf-8")
            evaluation = KernelBenchPaperEvaluator().evaluate(task, candidate_code, config)
            result = _direct_candidate_result(task, config, candidate_code, evaluation)
        else:
            provider = _build_provider(args, run_name)
            result = run_workflow(
                task,
                config,
                provider,
                KernelBenchPaperEvaluator(),
                workflow=workflow,
            )
        tokens = _token_summary(cost_log_path)
        run_meta = _musa_run_meta(
            args,
            provider,
            config,
            task,
            result.workflow,
            wall_start,
            started_at,
            tokens,
            cost_log_path,
            result=result,
        )
        run_path = save_run(result, args.output_dir, run_meta=run_meta)
        judge_payload = None
        if str(getattr(args, "judge", "builtin")) == "run_task":
            judge_config = _build_judge_config(args)
            judge_payload = run_musa_judge(
                judge_config,
                output_dir / "best_code.py",
                output_dir / "judge",
            )
            attach_judge_to_run(run_path, judge_payload)
        _print_musa_run(result, run_path, run_meta, judge_payload)
        return 0
    finally:
        if provider is not None:
            _close_provider(provider)
        for key, value in previous_cost_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        if previous_isolation is None:
            os.environ.pop("STARK_PAPER_EVAL_ISOLATION", None)
        else:
            os.environ["STARK_PAPER_EVAL_ISOLATION"] = previous_isolation
        clear_prompt_guidance()


def _direct_candidate_result(task, config: StarkConfig, code: str, evaluation) -> RunResult:
    """Build a one-node RunResult for a hand-supplied candidate (no LLM)."""
    node = _evaluation_to_root_node(code, evaluation)
    node.origin = "candidate"
    stats = _new_stats()
    _record_failure(stats, evaluation)
    stats["direct_candidate"] = True
    return RunResult(
        task_name=task.name,
        config=config,
        best_node_id="root",
        leaderboard=["root"],
        nodes={"root": node},
        selection_history=[],
        stats=stats,
        benchmark_family=task.benchmark_family,
        level=task.level,
        problem_id=task.problem_id,
        backend=task.backend,
        source_origin=task.source_origin,
        source_root=task.source_root,
        workflow="direct-candidate",
        run_profile=config.run_profile,
        search_profile=config.search_profile,
        evaluator_profile=config.evaluator_profile,
        measurement_profile=config.measurement_profile,
        preset=config.preset,
        evaluation_profile=config.evaluation_profile,
        kernelbench_evaluator=config.kernelbench_evaluator,
        grounded_regions=list(task.grounded_regions),
        semantic_profile=task.semantic_profile,
        reference_runtimes=dict(node.reference_runtimes),
        speedups=dict(node.speedups),
        primary_reference=node.primary_reference,
    )


def _git_output(repo: str | Path | None, *args: str) -> str | None:
    if not repo:
        return None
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


def _git_commit(repo: str | Path | None) -> str | None:
    """HEAD of an actual repository root, or ``None`` for a bare path.

    ``git -C <subdir>`` would discover an enclosing repo and report its commit
    even when the requested path is not a checkout (e.g. the placeholder
    ``KernelBench/`` directory).  Requiring the toplevel to equal the requested
    path keeps ``judge_commit`` identifiable.
    """
    if not repo:
        return None
    root = Path(repo).expanduser()
    if not root.is_dir():
        return None
    resolved = root.resolve()
    toplevel = _git_output(resolved, "rev-parse", "--show-toplevel")
    if not toplevel or Path(toplevel).resolve() != resolved:
        return None
    return _git_output(resolved, "rev-parse", "HEAD")


def _git_dirty(repo: str | Path | None) -> bool | None:
    if not repo:
        return None
    root = Path(repo).expanduser()
    if not root.is_dir():
        return None
    resolved = root.resolve()
    toplevel = _git_output(resolved, "rev-parse", "--show-toplevel")
    if not toplevel or Path(toplevel).resolve() != resolved:
        return None
    status = _git_output(resolved, "status", "--porcelain")
    return None if status is None else bool(status)


def _framework_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _env_first(keys: tuple[str, ...]) -> str:
    for key in keys:
        value = os.environ.get(key)
        if value:
            return str(value)
    return "unknown"


def _provider_meta(provider) -> dict[str, Any]:
    """Provider/model identities without ever reading a credential."""
    if provider is None:
        return {"providers": [], "models": [], "model": None}
    entries: list[dict[str, Any]] = []
    seen: set[int] = set()
    for role in ("plan", "code", "debug", "search"):
        child = getattr(provider, f"{role}_provider", provider)
        if child is None or id(child) in seen:
            continue
        seen.add(id(child))
        child_config = getattr(child, "config", None)
        entries.append(
            {
                "role": role,
                "profile": getattr(child, "name", None),
                "model": getattr(child_config, "model", None),
            }
        )
    models = sorted({str(entry["model"]) for entry in entries if entry.get("model")})
    return {
        "providers": entries,
        "models": models,
        "model": ", ".join(models) if models else None,
    }


def _read_cost_events(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    if not path.is_file():
        return events
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return events
    for line in lines:
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            events.append(payload)
    return events


def _token_summary(cost_log_path: Path) -> dict[str, Any]:
    """Token/call totals from this run's opt-in HTTP cost log.

    Missing usage stays missing (``missing_usage_requests``), never zero: a
    provider that omits usage must not look free in the ledger.
    """
    events = _read_cost_events(cost_log_path)
    summary: dict[str, Any] = {
        "source": "http_cost_log",
        "events": len(events),
        "requests": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "missing_usage_requests": 0,
        "http_seconds": 0.0,
    }
    if not events:
        return summary
    try:
        totals = summarize_http(events)
    except ValueError as exc:
        summary["error"] = f"cost_log_unparsable: {exc}"
        return summary
    input_tokens = totals.get("input_tokens")
    output_tokens = totals.get("output_tokens")
    total_tokens = totals.get("total_tokens")
    summary.update(
        {
            "requests": int(totals.get("llm_requests_total") or 0),
            "prompt_tokens": int(input_tokens or 0),
            "completion_tokens": int(output_tokens or 0),
            "total_tokens": int(total_tokens or 0),
            "missing_usage_requests": int(totals.get("input_tokens_missing_requests") or 0)
            + int(totals.get("output_tokens_missing_requests") or 0),
            "http_seconds": round(float(totals.get("http_seconds_completed_requests") or 0.0), 3),
            "logged_total_tokens": total_tokens,
        }
    )
    return summary


def _price_setting(args: argparse.Namespace, attr: str, env_key: str) -> float | None:
    explicit = getattr(args, attr, None)
    if explicit is not None:
        return float(explicit)
    raw = os.environ.get(env_key)
    if raw is None or not str(raw).strip():
        return None
    try:
        return float(str(raw).strip())
    except ValueError:
        return None


def _estimate_cost_cny(tokens: dict[str, Any], price_input: float | None, price_output: float | None) -> float | None:
    if price_input is None or price_output is None:
        # A run with no metered request costs nothing; a metered run without
        # prices stays unknown rather than silently zero.
        if int(tokens.get("requests") or 0) == 0 and int(tokens.get("total_tokens") or 0) == 0:
            return 0.0
        return None
    return round(
        int(tokens.get("prompt_tokens") or 0) / 1_000_000 * float(price_input)
        + int(tokens.get("completion_tokens") or 0) / 1_000_000 * float(price_output),
        6,
    )


_MEMORY_PROFILE_BY_SEARCH = {
    "main_memory_off": "off",
    "main_memory_on": "short",
    "main_memory_longterm": "longterm",
    "main_memory_public_control": "short_public_control",
    "main_memory_public_wiki_sm86": "short_public_wiki_sm86",
    "memory_wiki_sm86": "short_longterm_wiki_sm86",
}


def _memory_profile(args: argparse.Namespace, config: StarkConfig) -> str:
    explicit = getattr(args, "memory_profile", None)
    if explicit:
        return str(explicit)
    search_name = str(config.search_profile or "")
    if search_name in _MEMORY_PROFILE_BY_SEARCH:
        return _MEMORY_PROFILE_BY_SEARCH[search_name]
    return f"custom:{search_name}" if search_name else "unknown"


def _musa_run_meta(
    args: argparse.Namespace,
    provider,
    config: StarkConfig,
    task,
    workflow: str,
    wall_start: float,
    started_at: str,
    tokens: dict[str, Any],
    cost_log_path: Path,
    result=None,
) -> dict[str, Any]:
    """MUSA run provenance required by the W3 preregistration."""
    run_name = config.run_profile or _resolve_run_name(args)
    kernelbench_root = _resolve_kernelbench_root(args, run_name)
    eval_repo_path = Path(str(kernelbench_root)).expanduser()
    eval_repo_commit = _git_commit(eval_repo_path)
    provider_meta = _provider_meta(provider)
    price_input = _price_setting(args, "price_input", "KERNELWEAVER_PRICE_INPUT_CNY_PER_MTOK")
    price_output = _price_setting(args, "price_output", "KERNELWEAVER_PRICE_OUTPUT_CNY_PER_MTOK")
    guidance_state = prompt_guidance_state()
    tier = next((tag for tag in task.tags if tag in {"a_kernel", "b_library"}), "unknown")
    environment_probe = musa_runtime.probe_evaluation_environment(eval_repo_path)
    snapshot_id = str(
        environment_probe.get("snapshot_id")
        or _env_first(("KERNELWEAVER_MUSA_SNAPSHOT_ID", "KW_MUSA_SNAPSHOT_ID", "MUSA_SNAPSHOT_ID"))
    )
    device_instance_id = str(
        environment_probe.get("device_instance_id")
        or _env_first(
            ("KERNELWEAVER_MUSA_DEVICE_INSTANCE_ID", "KW_MUSA_DEVICE_INSTANCE_ID", "MUSA_DEVICE_INSTANCE_ID")
        )
    )
    return {
        "started_at": started_at,
        "wall_clock_seconds": round(time.monotonic() - wall_start, 3),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "framework": "kernelweaver",
        "framework_commit": _git_commit(_framework_root()),
        "framework_dirty": _git_dirty(_framework_root()),
        "backend": task.backend,
        "device": config.device or "musa:0",
        "snapshot_id": snapshot_id,
        "device_instance_id": device_instance_id,
        "task_id": task.name,
        "task_package": str(Path(args.task_dir).expanduser().resolve()),
        "task_tier": tier,
        "workflow": workflow,
        # What the judge actually received.  ``submitted_is_root`` is True only
        # when the search produced no submittable candidate of its own.
        "submitted_node_id": getattr(result, "best_node_id", None),
        "submitted_is_root": getattr(result, "best_node_id", None) == "root",
        "submission_reason": (getattr(result, "stats", None) or {}).get("submission_reason"),
        "run_profile": run_name,
        "search_profile": config.search_profile,
        "memory_profile": _memory_profile(args, config),
        "attempts_budget": int(config.max_attempts),
        "direct_candidate": bool(getattr(args, "candidate", None)),
        "model": provider_meta["model"],
        "provider": {
            **provider_meta,
            "provider_name": _resolve_provider_name(args, run_name),
            "agent_provider_profile": _resolve_route_name(args, run_name),
        },
        "guidance_profile": config.prompt_guidance_profile,
        "guidance_sha256": config.prompt_guidance_sha256,
        "guidance_chars": config.prompt_guidance_chars,
        "guidance_active_chars": int(guidance_state.get("chars") or 0),
        "judge_commit": eval_repo_commit,
        "judge": {
            "kind": "builtin",
            "runner": "KernelBenchPaperEvaluator",
            "eval_repo": str(eval_repo_path),
            "eval_repo_commit": eval_repo_commit,
        },
        "eval_repo": str(eval_repo_path),
        "tokens": tokens,
        "cost_cny": _estimate_cost_cny(tokens, price_input, price_output),
        "price_input_cny_per_mtok": price_input,
        "price_output_cny_per_mtok": price_output,
        "cost_log": str(cost_log_path),
        "environment": {
            "status": environment_probe.get("status"),
            "snapshot_id": snapshot_id,
            "device_instance_id": device_instance_id,
            "hardware": environment_probe.get("hardware"),
            "software": environment_probe.get("software"),
            "hostname": socket.gethostname(),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "kernelbench_root": str(eval_repo_path),
        },
        "key_fingerprints": "not_recorded",
    }


def _build_judge_config(args: argparse.Namespace) -> MusaJudgeConfig:
    repo = getattr(args, "judge_repo", None) or os.environ.get("KERNELWEAVER_KERNELBENCH_ROOT")
    if not repo:
        raise SystemExit(
            "--judge run_task requires --judge-repo (or KERNELWEAVER_KERNELBENCH_ROOT) pointing at the MUSA evaluation repo."
        )
    return MusaJudgeConfig(
        eval_repo=repo,
        task_dir=args.task_dir,
        python_exe=str(getattr(args, "judge_python", None) or sys.executable),
        runner=getattr(args, "judge_runner", None),
        generated_dir=getattr(args, "judge_generated_dir", None),
        build_dir=getattr(args, "judge_build_dir", None),
        precision=getattr(args, "judge_precision", None),
        static_only=bool(getattr(args, "judge_static_only", False)),
        timeout_seconds=int(getattr(args, "judge_timeout", 1800)),
    )


def _print_musa_run(result, run_path: Path, run_meta: dict[str, Any], judge_payload: dict[str, Any] | None) -> None:
    best = result.nodes[result.best_node_id]
    tokens = run_meta.get("tokens") or {}
    print(f"saved={run_path}")
    print(f"workflow={result.workflow} task={result.task_name} best_node={result.best_node_id} status={best.status}")
    print(
        f"submitted_node={run_meta.get('submitted_node_id')} "
        f"submitted_is_root={run_meta.get('submitted_is_root')} "
        f"reason={run_meta.get('submission_reason')}"
    )
    print(
        f"run_profile={result.run_profile} search={result.search_profile} "
        f"evaluator={result.evaluator_profile} measurement={result.measurement_profile} "
        f"memory_profile={run_meta.get('memory_profile')}"
    )
    print(
        f"guidance=profile:{run_meta.get('guidance_profile')} sha256:{run_meta.get('guidance_sha256')} "
        f"chars:{run_meta.get('guidance_chars')} active_chars:{run_meta.get('guidance_active_chars')}"
    )
    print(
        f"best_runtime={shorten_runtime(best.runtime)} reference_runtime={shorten_runtime(best.reference_runtime)} "
        f"speedup={format_speedup(best.speedup)}"
    )
    print(
        f"tokens requests={tokens.get('requests')} prompt={tokens.get('prompt_tokens')} "
        f"completion={tokens.get('completion_tokens')} cost_cny={run_meta.get('cost_cny')}"
    )
    if judge_payload is not None:
        print(
            f"judge=run_task passed={judge_payload.get('passed')} rc={judge_payload.get('returncode')} "
            f"report={judge_payload.get('report_path')} commit={judge_payload.get('eval_repo_commit')}"
        )


def _run_kernelbench_batch(args: argparse.Namespace) -> int:
    run_name = _resolve_run_name(args)
    backend = _resolve_backend(args, run_name)
    workflow = _resolve_workflow(args, run_name)
    kernelbench_root = _resolve_kernelbench_root(args, run_name)
    manifest = load_task_manifest(_resolve_manifest_path(args, run_name), kernelbench_root=kernelbench_root, default_backend=backend)
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    loader = KernelBenchLoader()
    provider = _build_provider(args, run_name)
    rows: list[dict[str, Any]] = []

    def write_checkpoint() -> None:
        summary_payload = {
            "manifest": manifest,
            "workflow": workflow,
            "provider": _resolve_provider_name(args, run_name),
            "run_profile": run_name,
            "search_profile": _resolve_search_name(args, run_name),
            "evaluator_profile": _resolve_evaluator_name(args, run_name),
            "measurement_profile": _resolve_measurement_name(args, run_name),
            "agent_provider_profile": _resolve_route_name(args, run_name),
            "kernelbench_root": kernelbench_root,
            "output_dir": str(output_root),
            "rows": rows,
            "aggregates": aggregate_batch_rows(rows),
        }
        (output_root / "summary.json").write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        write_batch_csv(rows, output_root / "summary.csv")

    try:
        for item in manifest["tasks"]:
            level = int(item["level"])
            problem_id = int(item["problem_id"])
            alias = str(item.get("alias") or f"L{level}_P{problem_id}")
            item_backend = str(item.get("backend") or backend)
            row = {
                "alias": alias,
                "level": level,
                "problem_id": problem_id,
                "backend": item_backend,
                "workflow": workflow,
                "run_profile": run_name,
                "search_profile": _resolve_search_name(args, run_name),
                "evaluator_profile": _resolve_evaluator_name(args, run_name),
                "measurement_profile": _resolve_measurement_name(args, run_name),
                "agent_provider_profile": _resolve_route_name(args, run_name),
                "status": "error",
                "error": None,
            }
            try:
                config = _build_config(args, run_name)
                task = loader.load_official_problem(
                    kernelbench_root,
                    level,
                    problem_id,
                    backend=item_backend,
                    semantics_enabled=config.semantics_enabled,
                    semantics_mode=config.semantics_mode,
                    semantics_max_anchor_hints=config.semantics_max_anchor_hints,
                )
                task_output_dir = output_root / batch_output_dir_name(alias, level, problem_id)
                result = run_workflow(
                    task,
                    config,
                    provider,
                    _kernelbench_evaluator(item_backend, _resolve_evaluator_name(args, run_name)),
                    workflow=workflow,
                )
                run_path = save_run(result, task_output_dir)
                validation_path = None
                best = result.nodes[result.best_node_id]
                validation = {}
                stats = candidate_attempt_stats(result)
                row.update(
                    {
                        "status": "ok",
                        "workflow": result.workflow,
                        "run_profile": result.run_profile,
                        "search_profile": result.search_profile,
                        "evaluator_profile": result.evaluator_profile,
                        "measurement_profile": result.measurement_profile,
                        "agent_provider_profile": result.config.agent_provider_profile,
                        "plan_provider": result.config.plan_provider,
                        "code_provider": result.config.code_provider,
                        "debug_provider": result.config.debug_provider,
                        "search_provider": result.config.search_provider,
                        "preset": result.preset,
                        "evaluation_profile": result.evaluation_profile,
                        "kernelbench_evaluator": result.kernelbench_evaluator,
                        "task_name": result.task_name,
                        "best_node_id": result.best_node_id,
                        "best_status": best.status,
                        "best_node_is_root": result.best_node_id == "root",
                        "best_correct": bool(best.compile_ok and best.correct),
                        "paper_fast1": bool(best.correct and isinstance(best.speedup, (int, float)) and best.speedup >= 1.0),
                        "generated_best_correct": bool(stats["best_correct"]),
                        "generated_fast1": bool(stats["fast1"]),
                        "generated_best_speedup": stats["best_speedup"],
                        "run_path": str(run_path),
                        "validation_path": None,
                        "root_correct": bool(result.nodes.get("root") and result.nodes["root"].correct),
                        "non_root_correct": any(node.correct and node.node_id != "root" for node in result.nodes.values()),
                        "improved_over_reference": bool(best.runtime is not None and best.reference_runtime is not None and best.runtime < best.reference_runtime),
                        "candidate_runtime": best.runtime,
                        "reference_runtime": best.reference_runtime,
                        "speedup": best.speedup,
                        "primary_reference": best.primary_reference or result.primary_reference or "torch_eager",
                        "torch_eager_reference_runtime": runtime_for_mode(best.reference_runtimes, "torch_eager", best.reference_runtime),
                        "torch_compile_default_reference_runtime": runtime_for_mode(best.reference_runtimes, "torch_compile_default"),
                        "torch_compile_max_autotune_reference_runtime": runtime_for_mode(best.reference_runtimes, "torch_compile_max_autotune"),
                        "torch_eager_speedup": speedup_for_mode(best.speedups, "torch_eager", best.speedup),
                        "torch_compile_default_speedup": speedup_for_mode(best.speedups, "torch_compile_default"),
                        "torch_compile_max_autotune_speedup": speedup_for_mode(best.speedups, "torch_compile_max_autotune"),
                        "candidate_total_count": stats["total"],
                        "candidate_compile_count": stats["compile"],
                        "candidate_correct_count": stats["correct"],
                        "compile_rate": stats["compile_rate"],
                        "correct_rate": stats["correct_rate"],
                        "failure_stage": best.latest_failure_stage or "none",
                        "failure_type": best.failure_type,
                        "validation_correctness_matches": (validation.get("checks") or {}).get("correctness_matches"),
                        "validation_speed_direction_matches": (validation.get("checks") or {}).get("speed_direction_matches"),
                    }
                )
            except Exception as exc:
                row["error"] = str(exc)
                if bool(getattr(args, "verbose", False)):
                    print(f"task_error alias={alias} error={exc}")
            rows.append(row)
            write_checkpoint()
        print(f"summary_json={output_root / 'summary.json'}")
        print(f"summary_csv={output_root / 'summary.csv'}")
        return 0
    finally:
        _close_provider(provider)


def _verify_kernelbench(args: argparse.Namespace) -> int:
    validation_path = verify_kernelbench_run(args.path, kernelbench_root=args.kernelbench_root, output_path=args.output)
    payload = load_validation(validation_path)
    print(f"saved={validation_path}")
    if payload is not None:
        print(
            f"validation correct={payload['validation']['correct']} "
            f"direction={payload['validation']['speed_direction']} "
            f"correctness_match={payload['checks']['correctness_matches']} "
            f"direction_match={payload['checks']['speed_direction_matches']}"
        )
    return 0


def _resolve_summary_path(raw_path: str | Path) -> Path:
    candidate = Path(raw_path)
    if candidate.is_dir():
        candidate = candidate / "summary.json"
    if not candidate.exists():
        raise FileNotFoundError(f"Could not find summary.json at: {candidate}")
    return candidate


def _report_paper(args: argparse.Namespace) -> int:
    named_summaries: dict[str, dict[str, Any]] = {}
    for raw_path in args.paths:
        summary_path = _resolve_summary_path(raw_path)
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        label = summary_path.parent.name if summary_path.parent.name else summary_path.stem
        if label in named_summaries:
            label = f"{label}_{len(named_summaries) + 1}"
        named_summaries[label] = payload
    written = write_paper_summary_report(build_paper_summary_report(named_summaries), args.output_dir, title=args.title)
    print(f"paper_report_json={written['json']}")
    print(f"paper_report_markdown={written['markdown']}")
    return 0


def _save_and_print(result, output_dir: str) -> int:
    run_path = save_run(result, output_dir)
    best = result.nodes[result.best_node_id]
    print(f"saved={run_path}")
    print(f"workflow={result.workflow} task={result.task_name} best_node={result.best_node_id} status={best.status}")
    print(f"run_profile={result.run_profile} search={result.search_profile} evaluator={result.evaluator_profile} measurement={result.measurement_profile}")
    print(f"best_runtime={shorten_runtime(best.runtime)} reference_runtime={shorten_runtime(best.reference_runtime)} speedup={format_speedup(best.speedup)}")
    return 0


def _show_run(args: argparse.Namespace) -> int:
    result = load_run(args.path)
    best = result.nodes[result.best_node_id]
    print(f"task={result.task_name} workflow={result.workflow} best_node={result.best_node_id} status={best.status}")
    print(f"run_profile={result.run_profile} search={result.search_profile} evaluator={result.evaluator_profile} measurement={result.measurement_profile}")
    print(f"attempts={result.stats.get('attempt_count', 0)} pruned={len(result.pruned_nodes)}")
    print(f"best_runtime={shorten_runtime(best.runtime)} reference_runtime={shorten_runtime(best.reference_runtime)} speedup={format_speedup(best.speedup)}")
    validation = load_validation(args.path)
    if validation:
        print(
            f"validation_correct={validation['validation']['correct']} "
            f"direction_match={validation['checks']['speed_direction_matches']}"
        )
    return 0


def _summarize_runs(args: argparse.Namespace) -> int:
    for raw_path in args.paths:
        result = load_run(raw_path)
        best = result.nodes[result.best_node_id]
        print(
            f"{raw_path}: task={result.task_name} workflow={result.workflow} "
            f"run_profile={result.run_profile} best={result.best_node_id} "
            f"status={best.status} speedup={format_speedup(best.speedup)}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "run-demo":
        return _run_demo(args)
    if args.command == "run-triton":
        return _run_triton(args)
    if args.command == "run-kernelbench":
        return _run_kernelbench(args)
    if args.command == "run-musa":
        return _run_musa(args)
    if args.command == "run-kernelbench-batch":
        return _run_kernelbench_batch(args)
    if args.command == "verify-kernelbench":
        return _verify_kernelbench(args)
    if args.command == "report-paper":
        return _report_paper(args)
    if args.command == "show-run":
        return _show_run(args)
    if args.command == "summarize-runs":
        return _summarize_runs(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
