"""Automatic real TRIBE device routing tests."""

from __future__ import annotations

from typing import cast

import pytest

from synesthesia_worker.device_routing import auto_device_route
from synesthesia_worker.tribe.real import CudaDeviceEvidence


def evidence(*, available: bool, bytes_: int, name: str = "gpu") -> CudaDeviceEvidence:
    return CudaDeviceEvidence(
        requested_device="cuda",
        cuda_available=available,
        device_name=name,
        total_vram_bytes=bytes_,
    )


@pytest.mark.parametrize(
    ("detected", "device", "slow", "reason"),
    [
        (evidence(available=False, bytes_=0, name="unavailable"), "cpu", True, "cuda_unavailable"),
        (evidence(available=True, bytes_=24_000_000_000), "cpu", True, "insufficient_vram"),
        (evidence(available=True, bytes_=40_000_000_000), "cuda", False, "qualifying_cuda"),
        (evidence(available=True, bytes_=80_000_000_000), "cuda", False, "qualifying_cuda"),
    ],
)
def test_auto_route_uses_only_qualifying_cuda(
    detected: CudaDeviceEvidence, device: str, slow: bool, reason: str
) -> None:
    route = auto_device_route(probe=lambda requested: detected)

    assert route.device == device
    assert route.allow_slow_cpu is slow
    assert route.reason == reason
    assert route.detected == detected
    assert route.minimum_cuda_vram_bytes == 40_000_000_000


def test_missing_torch_routes_to_real_cpu_path() -> None:
    def missing(requested: str) -> CudaDeviceEvidence:
        del requested
        raise ModuleNotFoundError("torch")

    route = auto_device_route(probe=missing)

    assert route.device == "cpu"
    assert route.allow_slow_cpu is True
    assert route.reason == "cuda_runtime_unavailable"


def test_malformed_probe_fails_closed() -> None:
    with pytest.raises(TypeError, match="CudaDeviceEvidence"):
        auto_device_route(
            probe=lambda requested: cast(CudaDeviceEvidence, {"requested": requested})
        )
