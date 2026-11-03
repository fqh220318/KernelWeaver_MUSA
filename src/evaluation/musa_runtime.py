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


def kernelbench_gpu_module() -> Any:
    """Import ``kernelbench.gpu``, the MUSA-aware platform abstraction.

    The evaluator puts the evaluation repo on ``sys.path`` before calling this.
    """
    try:
        return importlib.import_module("kernelbench.gpu")
    except ModuleNotFoundError as exc:
        raise MusaEnvironmentError(
            "kernelbench.gpu is not importable; put the MUSA evaluation repo on "
            "PYTHONPATH (or set KERNELWEAVER_KERNELBENCH_ROOT) before evaluating."
        ) from exc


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
