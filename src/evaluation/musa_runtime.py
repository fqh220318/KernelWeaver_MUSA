"""Fail-closed MUSA environment probing for the paper evaluator.

This module is an independent KernelWeaver implementation.  It does **not**
import ``PyramidKernel-MUSA`` and does not share any runtime directory with it.
The platform facts come from the evaluation repo's ``kernelbench.gpu`` helper
(torchada) when that repo is on ``sys.path``; otherwise the helpers below use
``torch.musa`` directly.

Why this module exists: on torch_musa + torchada, ``torch.cuda.is_available()``
is intentionally **not** patched (the MUSA evaluation repo documents this in
``src/kernelbench/gpu.py``).  A MUSA evaluator therefore must never use it as
its availability gate.  The probe below fails closed: it returns a failure
instead of silently falling back to a CUDA device or a CPU-only run.
"""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


MUSA_DEVICE_TYPE = "musa"
DEFAULT_MUSA_DEVICE = "musa:0"

# One resolved evaluation-repo root is shared by the builtin evaluator, the
# official judge and the run metadata.  ``run-musa`` exports it under this name
# so the evaluator's spawned worker processes import the same checkout.
EVALUATION_REPO_ENV = "KERNELWEAVER_KERNELBENCH_ROOT"
_MUSA_FORK_ENTRY = Path("src") / "kernelbench" / "gpu.py"
_JUDGE_RUNNER_ENTRY = Path("musa_operator_eval") / "evaluator" / "run_task.py"
_FRAMEWORK_ROOT = Path(__file__).resolve().parents[2]

_SNAPSHOT_ENV_KEYS = (
    "KERNELWEAVER_MUSA_SNAPSHOT_ID",
    "KW_MUSA_SNAPSHOT_ID",
    "MUSA_SNAPSHOT_ID",
)
_DEVICE_INSTANCE_ENV_KEYS = (
    "KERNELWEAVER_MUSA_DEVICE_INSTANCE_ID",
    "KW_MUSA_DEVICE_INSTANCE_ID",
    "MUSA_DEVICE_INSTANCE_ID",
)


class MusaEnvironmentError(RuntimeError):
    """The process is not on a usable MUSA device/environment."""


class MusaEvaluationRepoError(RuntimeError):
    """The evaluation-repo root is missing or is not the MUSA-aware fork."""


@dataclass(frozen=True, slots=True)
class EvaluationRepo:
    """One resolved evaluation-repo root shared by evaluator, judge and metadata."""

    root: Path
    source: str
    judge_runner: Path | None


@dataclass(slots=True)
class MusaEnvironment:
    device: Any
    device_name: str
    platform: str
    torch_version: str
    torch_musa_version: str
    torchada_version: str | None
    snapshot_id: str
    device_instance_id: str
    musa_visible_devices: str | None
    musa_home: str | None
    torch_extensions_dir: str | None
    device_count: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "platform": self.platform,
            "device": str(self.device),
            "device_name": self.device_name,
            "device_count": self.device_count,
            "torch": self.torch_version,
            "torch_musa": self.torch_musa_version,
            "torchada": self.torchada_version,
            "snapshot_id": self.snapshot_id,
            "device_instance_id": self.device_instance_id,
            "musa_visible_devices": self.musa_visible_devices,
            "musa_home": self.musa_home,
            "torch_extensions_dir": self.torch_extensions_dir,
        }


def _first_env(keys: tuple[str, ...]) -> str:
    for key in keys:
        value = os.environ.get(key)
        if value:
            return str(value)
    return "unknown"


def _version(module: Any) -> str:
    return str(getattr(module, "__version__", "unknown"))


def configured_evaluation_repo_root() -> Path | None:
    """Root exported by ``run-musa`` for the evaluator's worker processes."""
    raw = os.environ.get(EVALUATION_REPO_ENV)
    if not raw:
        return None
    return Path(raw).expanduser().resolve()


def _normalized_repo_root(value: str | Path) -> Path:
    return Path(str(value)).expanduser().resolve()


def resolve_evaluation_repo(
    *,
    kernelbench_root: str | Path | None = None,
    judge_repo: str | Path | None = None,
    env_root: str | Path | None = None,
    runtime_root: str | Path | None = None,
    require_judge_runner: bool = False,
) -> EvaluationRepo:
    """Resolve the single evaluation-repo root used by one MUSA run.

    Precedence: explicit ``--kernelbench-root`` / ``--judge-repo`` (both must
    agree when given together), then ``KERNELWEAVER_KERNELBENCH_ROOT``, then the
    runtime profile.  The root must contain the MUSA fork's
    ``src/kernelbench/gpu.py``; ``require_judge_runner`` additionally requires
    ``musa_operator_eval/evaluator/run_task.py``.  There is deliberately no
    fallback to the in-repo CUDA gitlink or to an installed CPU/CUDA
    ``kernelbench`` package.
    """
    explicit: list[tuple[str, Path]] = []
    if kernelbench_root:
        explicit.append(("--kernelbench-root", _normalized_repo_root(kernelbench_root)))
    if judge_repo:
        explicit.append(("--judge-repo", _normalized_repo_root(judge_repo)))
    if len(explicit) == 2 and explicit[0][1] != explicit[1][1]:
        raise MusaEvaluationRepoError(
            "--kernelbench-root and --judge-repo must name the same evaluation repo root, "
            f"got {explicit[0][1]} and {explicit[1][1]}"
        )
    if explicit:
        root, source = explicit[0][1], explicit[0][0]
    elif env_root:
        root, source = _normalized_repo_root(env_root), EVALUATION_REPO_ENV
    elif runtime_root:
        root, source = _normalized_repo_root(runtime_root), "runtime config"
    else:
        raise MusaEvaluationRepoError(
            "no evaluation repo root configured; pass --kernelbench-root (or --judge-repo, "
            f"or set {EVALUATION_REPO_ENV}) pointing at the MUSA-aware KernelBench checkout"
        )
    if root == (_FRAMEWORK_ROOT / "KernelBench").resolve():
        raise MusaEvaluationRepoError(
            f"{root} is the in-repo KernelBench gitlink (CUDA upstream fixed point); point "
            "--kernelbench-root at an external MUSA-aware evaluation checkout instead"
        )
    if not root.is_dir():
        raise MusaEvaluationRepoError(f"evaluation repo root does not exist: {root}")
    gpu_entry = root / _MUSA_FORK_ENTRY
    if not gpu_entry.is_file():
        raise MusaEvaluationRepoError(
            f"{root} is not a MUSA-aware KernelBench fork: {gpu_entry} is missing"
        )
    judge_runner = root / _JUDGE_RUNNER_ENTRY
    if require_judge_runner and not judge_runner.is_file():
        raise MusaEvaluationRepoError(
            f"--judge run_task needs the official judge at {judge_runner}; it is missing under {root}"
        )
    return EvaluationRepo(
        root=root,
        source=source,
        judge_runner=judge_runner if judge_runner.is_file() else None,
    )


def require_import_from_root(module: Any, root: str | Path | None = None) -> Path:
    """Prove that ``module`` was imported from the configured evaluation repo.

    Fail closed instead of silently evaluating against an installed CPU/CUDA
    ``kernelbench`` package or a different checkout.
    """
    expected = Path(root).expanduser().resolve() if root is not None else configured_evaluation_repo_root()
    origin = getattr(module, "__file__", None)
    name = getattr(module, "__name__", "module")
    if not origin:
        raise MusaEnvironmentError(f"{name} has no __file__; cannot prove which evaluation repo it came from")
    origin_path = Path(origin).resolve()
    if expected is None:
        return origin_path
    try:
        origin_path.relative_to(expected)
    except ValueError as exc:
        raise MusaEnvironmentError(
            f"imported {name} from {origin_path}, which is outside the configured evaluation repo "
            f"{expected}; remove the other kernelbench installation or point --kernelbench-root "
            "at the MUSA fork"
        ) from exc
    return origin_path


def kernelbench_gpu_module() -> Any:
    """Import ``kernelbench.gpu``, the MUSA-aware platform abstraction.

    The evaluator puts the evaluation repo on ``sys.path`` before calling this.
    When ``run-musa`` exported a resolved root, the imported module must live
    inside it; an installed CPU/CUDA ``kernelbench`` is rejected instead of
    being silently used.
    """
    try:
        module = importlib.import_module("kernelbench.gpu")
    except ModuleNotFoundError as exc:
        raise MusaEnvironmentError(
            "kernelbench.gpu is not importable; put the MUSA evaluation repo on "
            "PYTHONPATH (or set KERNELWEAVER_KERNELBENCH_ROOT) before evaluating."
        ) from exc
    expected = configured_evaluation_repo_root()
    if expected is not None:
        require_import_from_root(module, expected)
    return module


def resolve_musa_device(kb_gpu: Any, requested: str | None = None) -> Any:
    """Resolve a device through the MUSA fork, rejecting non-MUSA devices."""
    device = kb_gpu.resolve_device(requested or DEFAULT_MUSA_DEVICE)
    device_type = getattr(device, "type", "")
    if device_type != MUSA_DEVICE_TYPE:
        raise MusaEnvironmentError(
            f"kernelbench.gpu.resolve_device({requested or DEFAULT_MUSA_DEVICE!r}) "
            f"returned {device!r}; backend='musa' requires a musa device"
        )
    return device


def probe_musa_environment(
    requested_device: str | None = None,
    *,
    gpu_module_loader: Callable[[], Any] = kernelbench_gpu_module,
) -> MusaEnvironment:
    """Probe and validate the MUSA environment; raise on any inconsistency."""
    import torch  # local import: CPU-only tests must not need it at import time

    try:
        import torch_musa
    except Exception as exc:  # noqa: BLE001 - import failure is an environment fact
        raise MusaEnvironmentError(
            f"torch_musa is not importable ({exc.__class__.__name__}: {exc})"
        ) from exc

    kb_gpu = gpu_module_loader()
    try:
        available = bool(kb_gpu.is_gpu_available())
        platform = str(kb_gpu.get_gpu_platform())
    except Exception as exc:  # noqa: BLE001
        raise MusaEnvironmentError(f"kernelbench.gpu probe failed: {exc}") from exc
    if not available:
        raise MusaEnvironmentError(
            "kernelbench.gpu.is_gpu_available() returned False; no MUSA device is visible"
        )
    if platform != MUSA_DEVICE_TYPE:
        raise MusaEnvironmentError(
            f"kernelbench.gpu.get_gpu_platform() returned {platform!r}; "
            "backend='musa' refuses to run on a non-MUSA platform"
        )

    device = resolve_musa_device(kb_gpu, requested_device)
    gpu = kb_gpu.get_gpu_module()
    try:
        device_name = str(gpu.get_device_name(device=device))
    except Exception as exc:  # noqa: BLE001 - device facts are part of the evidence
        raise MusaEnvironmentError(
            f"could not read the MUSA device name for {device}: {exc}"
        ) from exc
    try:
        device_count = int(gpu.device_count())
    except Exception:  # noqa: BLE001 - non-fatal, recorded as 0
        device_count = 0

    torchada_version: str | None
    try:
        import torchada

        torchada_version = _version(torchada)
    except Exception:  # noqa: BLE001 - torchada is optional outside torch_musa stacks
        torchada_version = None

    return MusaEnvironment(
        device=device,
        device_name=device_name,
        platform=platform,
        torch_version=_version(torch),
        torch_musa_version=_version(torch_musa),
        torchada_version=torchada_version,
        snapshot_id=_first_env(_SNAPSHOT_ENV_KEYS),
        device_instance_id=_first_env(_DEVICE_INSTANCE_ENV_KEYS),
        musa_visible_devices=os.environ.get("MUSA_VISIBLE_DEVICES"),
        musa_home=os.environ.get("MUSA_HOME"),
        torch_extensions_dir=os.environ.get("TORCH_EXTENSIONS_DIR"),
        device_count=device_count,
    )


def snapshot_logs(environment: MusaEnvironment) -> list[str]:
    """Stable ``key=value`` log lines for run.json / failure diagnostics."""
    logs = [
        f"musa_platform={environment.platform}",
        f"musa_device={environment.device}",
        f"musa_device_name={environment.device_name}",
        f"musa_device_count={environment.device_count}",
        f"torch_version={environment.torch_version}",
        f"torch_musa_version={environment.torch_musa_version}",
        f"torchada_version={environment.torchada_version or 'missing'}",
        f"snapshot_id={environment.snapshot_id}",
        f"device_instance_id={environment.device_instance_id}",
        f"musa_visible_devices={environment.musa_visible_devices or 'unset'}",
        f"musa_home={environment.musa_home or 'unset'}",
        f"torch_extensions_dir={environment.torch_extensions_dir or 'unset'}",
    ]
    return logs


def source_root_candidates(task: Any = None) -> list[Path]:
    """Candidate evaluation-repo roots, including the explicit env override."""
    candidates: list[Path] = []
    for env_key in ("KERNELWEAVER_KERNELBENCH_ROOT", "KERNELBENCH_ROOT"):
        value = os.environ.get(env_key)
        if value:
            root = Path(value).expanduser()
            candidates.extend([root / "src", root])
    source_root = getattr(task, "source_root", None) if task is not None else None
    if source_root:
        root = Path(str(source_root))
        candidates.extend([root / "src", root])
    return candidates


def probe_evaluation_environment(eval_repo: str | Path | None) -> dict[str, Any]:
    """Load the evaluation repo's own environment fingerprint, defensively.

    The MUSA repo ships ``musa_operator_eval/evaluator/collect_environment.py``
    which names the snapshot/device the run actually executed on.  It is loaded
    by path (no package import) and a failure is recorded as unavailable, never
    raised: provenance must not fail an otherwise valid run.
    """
    if not eval_repo:
        return {"status": "unavailable", "reason": "no evaluation repo configured"}
    module_path = Path(eval_repo).expanduser() / "musa_operator_eval" / "evaluator" / "collect_environment.py"
    if not module_path.is_file():
        return {"status": "unavailable", "reason": f"{module_path} is missing"}
    try:
        import importlib.util

        spec = importlib.util.spec_from_file_location("_kernelweaver_musa_environment", module_path)
        if spec is None or spec.loader is None:
            return {"status": "unavailable", "reason": "could not load collect_environment.py"}
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        identity = module.environment_fingerprint()
    except Exception as exc:  # noqa: BLE001 - provenance must not fail the run
        return {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"}
    return {
        "status": "ok",
        "snapshot_id": identity.get("snapshot_id"),
        "device_instance_id": identity.get("device_instance_id"),
        "hardware": identity.get("hardware"),
        "software": identity.get("software"),
    }
