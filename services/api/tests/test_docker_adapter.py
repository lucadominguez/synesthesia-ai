"""Pinned Docker TRIBE adapter tests."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from synesthesia_api.docker_adapter import DockerTribeAdapter
from synesthesia_worker.tribe.base import (
    TRIBE_CORTICAL_VERTEX_COUNT,
    prediction_array_npy_bytes,
)
from synesthesia_worker.tribe.real import (
    TRIBE_CHECKPOINT_REVISION,
    TRIBE_SOURCE_REVISION,
)


class ArtifactRunner:
    def __init__(self, *, real: bool = True) -> None:
        self.real = real
        self.command: list[str] = []
        self.environment: dict[str, str] = {}

    def __call__(
        self, command: list[str], *, env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[str]:
        assert timeout == 123.0
        self.command = command
        self.environment = env
        mount = next(
            item for index, item in enumerate(command) if command[index - 1] == "-v" and item.endswith(":/out")
        )
        output = Path(mount.removesuffix(":/out"))
        prediction = np.linspace(
            -1.0, 1.0, TRIBE_CORTICAL_VERTEX_COUNT, dtype=np.float32
        ).reshape(1, -1)
        payloads = {
            "predictions.npy": prediction_array_npy_bytes(prediction),
            "events.json": (json.dumps([{"word": "Alpha", "start": 0.0, "stop": 0.2}]) + "\n").encode(),
            "segments.json": (json.dumps([{"word": "Alpha", "start": 0.0, "stop": 1.0}]) + "\n").encode(),
        }
        run = {
            "is_real_inference": self.real,
            "model_mode": "real" if self.real else "fixture",
            "source_revision": TRIBE_SOURCE_REVISION if self.real else "fixture:source:v1",
            "checkpoint_revision": (
                f"hf:{TRIBE_CHECKPOINT_REVISION}"
                if self.real
                else "fixture:checkpoint:v1"
            ),
            "prediction_sha256": "sha256:" + hashlib.sha256(payloads["predictions.npy"]).hexdigest(),
            "shape": [1, TRIBE_CORTICAL_VERTEX_COUNT],
            "dtype": "float32",
            "device": {
                "requested": "cpu",
                "cuda_available": False,
                "name": "cpu",
                "total_vram_bytes": 0,
            },
        }
        payloads["run.json"] = (json.dumps(run) + "\n").encode()
        checksums = {
            name: "sha256:" + hashlib.sha256(payload).hexdigest()
            for name, payload in payloads.items()
        }
        for name, payload in payloads.items():
            (output / name).write_bytes(payload)
        (output / "checksums.json").write_text(json.dumps(checksums), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")


def test_docker_adapter_injects_token_without_putting_it_in_command(tmp_path) -> None:
    token = "hf_secret_test_value"
    token_path = tmp_path / "token"
    token_path.write_text(token, encoding="utf-8")
    runner = ArtifactRunner()
    adapter = DockerTribeAdapter(
        cache_root=tmp_path / "models",
        device="cpu",
        allow_slow_cpu=True,
        image="synesthesia-worker:test",
        token_path=token_path,
        timeout_seconds=123,
        runner=runner,
    )

    result = adapter.predict("Alpha")

    assert result.is_real_inference is True
    assert result.predictions.shape == (1, TRIBE_CORTICAL_VERTEX_COUNT)
    assert result.device.requested_device == "cpu"
    assert runner.environment["HF_TOKEN"] == token
    assert token not in " ".join(runner.command)
    assert runner.command[:3] == ["docker", "run", "--rm"]
    assert ["-e", "HF_TOKEN"] == runner.command[
        runner.command.index("-e") : runner.command.index("-e") + 2
    ]


def test_missing_token_fails_before_docker_execution(tmp_path) -> None:
    runner = ArtifactRunner()
    adapter = DockerTribeAdapter(
        cache_root=tmp_path / "models",
        device="cpu",
        allow_slow_cpu=True,
        token_path=tmp_path / "missing",
        runner=runner,
    )

    with pytest.raises(RuntimeError, match="Hugging Face login"):
        adapter.predict("Alpha")
    assert runner.command == []


def test_fixture_artifact_cannot_cross_docker_boundary(tmp_path) -> None:
    token_path = tmp_path / "token"
    token_path.write_text("hf_test", encoding="utf-8")
    adapter = DockerTribeAdapter(
        cache_root=tmp_path / "models",
        device="cpu",
        allow_slow_cpu=True,
        token_path=token_path,
        timeout_seconds=123,
        runner=ArtifactRunner(real=False),
    )

    with pytest.raises(ValueError, match="real inference"):
        adapter.predict("Alpha")
