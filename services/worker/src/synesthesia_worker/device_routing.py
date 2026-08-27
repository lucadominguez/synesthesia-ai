"""Automatic real TRIBE CPU/CUDA device selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

from .tribe.real import (
    MINIMUM_CUDA_VRAM_BYTES,
    CudaDeviceEvidence,
    probe_device,
)


class DeviceProbe(Protocol):
    def __call__(self, requested_device: str) -> CudaDeviceEvidence: ...


@dataclass(frozen=True)
class DeviceRoute:
    device: Literal["cpu", "cuda"]
    allow_slow_cpu: bool
    reason: str
    detected: CudaDeviceEvidence
    minimum_cuda_vram_bytes: int = MINIMUM_CUDA_VRAM_BYTES


def auto_device_route(*, probe: DeviceProbe = probe_device) -> DeviceRoute:
    try:
        detected = probe("cuda")
    except ModuleNotFoundError:
        detected = CudaDeviceEvidence(
            requested_device="cuda",
            cuda_available=False,
            device_name="cuda-runtime-unavailable",
            total_vram_bytes=0,
        )
        return DeviceRoute(
            device="cpu",
            allow_slow_cpu=True,
            reason="cuda_runtime_unavailable",
            detected=detected,
        )
    if not isinstance(detected, CudaDeviceEvidence):
        raise TypeError("device probe must return CudaDeviceEvidence")
    if (
        detected.cuda_available
        and detected.total_vram_bytes >= MINIMUM_CUDA_VRAM_BYTES
    ):
        return DeviceRoute(
            device="cuda",
            allow_slow_cpu=False,
            reason="qualifying_cuda",
            detected=detected,
        )
    return DeviceRoute(
        device="cpu",
        allow_slow_cpu=True,
        reason=(
            "cuda_unavailable"
            if not detected.cuda_available
            else "insufficient_vram"
        ),
        detected=detected,
    )


__all__ = ["DeviceRoute", "auto_device_route"]
