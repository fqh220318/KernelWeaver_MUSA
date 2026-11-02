"""Shared backend names and helpers for KernelBench-style tasks.

The backend name is the single switch the loader and evaluator use to decide
which scaffold and which device runtime a KernelBench-style task needs.  MUSA
is a first-class backend here: it is a native device-kernel backend just like
``cuda``, but its toolchain (torch_musa / mcc / kernelbench.musa_extension) is
different, so helpers below also expose the expected torch device type.
"""

from __future__ import annotations

KERNELBENCH_BACKENDS: tuple[str, ...] = ("triton", "cuda", "musa", "tilelang", "cute")

# Backend -> torch device type used by the evaluator.  Only native device-kernel
# backends have one; DSL backends keep the evaluator's default device.
BACKEND_DEVICE_TYPES: dict[str, str] = {
    "cuda": "cuda",
    "musa": "musa",
}

# Backends whose scaffold may compile a native device kernel through a JIT
# extension loader.  MUSA deliberately uses the evaluation repo's neutral
# ``kernelbench.musa_extension.load_inline`` instead of torch's CUDA-only loader.
NATIVE_DEVICE_BACKENDS: tuple[str, ...] = ("cuda", "musa")


def normalize_backend(name: str | None, default: str = "triton") -> str:
    normalized = str(name or default).strip().lower()
    return normalized or default


def is_supported_kernelbench_backend(name: str | None) -> bool:
    return normalize_backend(name) in KERNELBENCH_BACKENDS


def is_native_cuda_backend(name: str | None) -> bool:
    return normalize_backend(name) == "cuda"


def is_musa_backend(name: str | None) -> bool:
    return normalize_backend(name) == "musa"


def is_native_device_backend(name: str | None) -> bool:
    return normalize_backend(name) in NATIVE_DEVICE_BACKENDS


def is_tilelang_backend(name: str | None) -> bool:
    return normalize_backend(name) == "tilelang"


def is_cute_backend(name: str | None) -> bool:
    return normalize_backend(name) == "cute"


def backend_device_type(name: str | None) -> str | None:
    """Return the torch device type for a native backend, else ``None``."""
    return BACKEND_DEVICE_TYPES.get(normalize_backend(name))


def supported_kernelbench_backends_text() -> str:
    return ", ".join(KERNELBENCH_BACKENDS)

