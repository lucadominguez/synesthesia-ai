"""Execute pinned TRIBE inference in the verified Docker image."""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import tempfile
from contextlib import suppress
from pathlib import Path
from typing import Protocol, cast

import numpy as np
from synesthesia_worker.tribe.real import (
    CudaDeviceEvidence,
    RealTribePrediction,
)


class CommandRunner(Protocol):
    def __call__(
        self, command: list[str], *, env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[str]: ...


class DockerTribeAdapter:
    def __init__(
        self,
        *,
        cache_root: str | Path,
        device: str,
        allow_slow_cpu: bool,
        image: str = "synesthesia-worker:text-spatial-0.2.0",
        token_path: str | Path = "~/.cache/huggingface/token",
        timeout_seconds: float = 900,
        runner: CommandRunner | None = None,
    ) -> None:
        if device not in {"cpu", "cuda"}:
            raise ValueError("device must be cpu or cuda")
        if device == "cpu" and not allow_slow_cpu:
            raise RuntimeError("CPU mode requires explicit slow-CPU permission")
        if not image.strip():
            raise ValueError("Docker image must be non-empty")
        self.cache_root = Path(cache_root).expanduser().resolve()
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.allow_slow_cpu = allow_slow_cpu
        self.image = image
        self.token_path = Path(token_path).expanduser().resolve()
        self.timeout_seconds = float(timeout_seconds)
        self._runner = runner or _run_command

    def predict(self, text: str) -> RealTribePrediction:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not text.strip():
            raise ValueError("text must be non-empty")
        token = os.environ.get("HF_TOKEN") or self._stored_token()
        if not token:
            raise RuntimeError(
                "Hugging Face login is required for meta-llama/Llama-3.2-3B"
            )
        with tempfile.TemporaryDirectory(prefix="synesthesia-docker-input-") as input_name:
            with tempfile.TemporaryDirectory(prefix="synesthesia-docker-output-") as output_name:
                input_root = Path(input_name).resolve()
                output_root = Path(output_name).resolve()
                (input_root / "source.txt").write_text(text, encoding="utf-8")
                command = self._command(input_root=input_root, output_root=output_root)
                environment = dict(os.environ)
                environment["HF_TOKEN"] = token
                environment.pop("HF_HUB_OFFLINE", None)
                try:
                    completed = self._runner(
                        command, env=environment, timeout=self.timeout_seconds
                    )
                except subprocess.TimeoutExpired as error:
                    name = command[command.index("--name") + 1]
                    with suppress(subprocess.SubprocessError, OSError):
                        self._runner(["docker", "rm", "-f", name], env=environment, timeout=10)
                    raise RuntimeError("Real inference timed out. Try a shorter passage.") from error
                if completed.returncode != 0:
                    message = (completed.stderr or completed.stdout or "").strip()
                    raise RuntimeError(
                        "TRIBE Docker inference failed: "
                        + message.replace(token, "[REDACTED]")[-2000:]
                    )
                return _load_prediction(output_root)

    def _stored_token(self) -> str | None:
        if not self.token_path.is_file():
            return None
        value = self.token_path.read_text(encoding="utf-8").strip()
        return value or None

    def _command(self, *, input_root: Path, output_root: Path) -> list[str]:
        command = ["docker", "run", "--rm", "--name", "synesthesia-" + output_root.name, "--label", "synesthesia.owner=api", "--cpus", "8"]
        if self.device == "cuda":
            command.extend(["--gpus", "all"])
        command.extend(
            [
                "-e",
                "HF_TOKEN",
                "-v",
                f"{self.cache_root}:/models",
                "-v",
                f"{input_root}:/input:ro",
                "-v",
                f"{output_root}:/out",
                self.image,
                "smoke",
                "--device",
                self.device,
                "--input",
                "/input/source.txt",
                "--output",
                "/out",
                "--cache-root",
                "/models",
            ]
        )
        if self.device == "cpu":
            command.append("--allow-slow-cpu")
        return command


def _run_command(
    command: list[str], *, env: dict[str, str], timeout: float
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        env=env,
        timeout=timeout,
        check=False,
        capture_output=True,
        text=True,
    )


def _load_prediction(root: Path) -> RealTribePrediction:
    required = {
        "predictions.npy",
        "events.json",
        "segments.json",
        "run.json",
        "checksums.json",
    }
    if {path.name for path in root.iterdir()} != required:
        raise ValueError("TRIBE Docker output files are incomplete or unexpected")
    checksums = _json_object(root / "checksums.json")
    payloads: dict[str, bytes] = {}
    for name in required - {"checksums.json"}:
        payload = (root / name).read_bytes()
        expected = checksums.get(name)
        actual = "sha256:" + hashlib.sha256(payload).hexdigest()
        if expected != actual:
            raise ValueError(f"TRIBE Docker output checksum mismatch: {name}")
        payloads[name] = payload
    run = json.loads(payloads["run.json"])
    if not isinstance(run, dict) or run.get("is_real_inference") is not True:
        raise ValueError("TRIBE Docker output must be real inference")
    try:
        predictions = np.load(
            io.BytesIO(payloads["predictions.npy"]), allow_pickle=False
        )
    except (OSError, ValueError, EOFError) as error:
        raise ValueError("TRIBE Docker predictions are invalid") from error
    events = _json_records(payloads["events.json"], "events")
    segments = _json_records(payloads["segments.json"], "segments")
    device_value = run.get("device")
    if not isinstance(device_value, dict):
        raise ValueError("TRIBE Docker device provenance is missing")
    evidence = CudaDeviceEvidence(
        requested_device=str(device_value.get("requested")),
        cuda_available=device_value.get("cuda_available"),
        device_name=str(device_value.get("name")),
        total_vram_bytes=device_value.get("total_vram_bytes"),
    )
    result = RealTribePrediction(
        predictions=predictions,
        segments=segments,
        source_revision=str(run.get("source_revision")),
        checkpoint_revision=str(run.get("checkpoint_revision")),
        is_real_inference=True,
        events=events,
        device=evidence,
        input_protocol=str(run.get("input_protocol", "legacy-tts-asr")),
    )
    if (
        run.get("model_mode") != "real"
        or run.get("prediction_sha256") != result.prediction_sha256
        or run.get("shape") != list(result.predictions.shape)
        or run.get("dtype") != str(result.predictions.dtype)
    ):
        raise ValueError("TRIBE Docker run provenance does not match artifacts")
    return result


def _json_object(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain an object")
    return cast(dict[str, object], value)


def _json_records(payload: bytes, label: str) -> list[dict[str, object]]:
    value = json.loads(payload)
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError(f"TRIBE Docker {label} must contain object records")
    return cast(list[dict[str, object]], value)


__all__ = ["DockerTribeAdapter"]
