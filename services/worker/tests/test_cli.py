"""Smoke CLI and real-run artifact tests without GPU dependencies."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable, cast

import numpy as np
import pytest

from synesthesia_worker.cli import main, write_smoke_artifacts
from synesthesia_worker.tribe.base import TRIBE_CORTICAL_VERTEX_COUNT, TribePrediction
from synesthesia_worker.tribe.real import CudaDeviceEvidence, RealTribePrediction


def real_result() -> RealTribePrediction:
    values = np.stack(
        [
            np.zeros(TRIBE_CORTICAL_VERTEX_COUNT, dtype=np.float32),
            np.ones(TRIBE_CORTICAL_VERTEX_COUNT, dtype=np.float32),
        ]
    )
    return RealTribePrediction(
        predictions=values,
        segments=[
            {"start": 0.0, "stop": 1.0, "word": "exact"},
            {"start": 1.0, "stop": 2.0, "word": "text"},
        ],
        source_revision="af58661791a351a448a489042a28f6c37e1c14b7",
        checkpoint_revision="hf:f894e783020944dcd96e5568550afe2aa9743f9f",
        is_real_inference=True,
        events=[
            {"type": "Word", "text": "exact", "start": np.float32(0.1)},
            {"type": "Word", "text": "text", "start": Path("source.txt")},
        ],
        device=CudaDeviceEvidence(
            requested_device="cuda",
            cuda_available=True,
            device_name="Fake A100",
            total_vram_bytes=40_000_000_000,
        ),
    )


def test_write_smoke_artifacts_emits_real_run_with_checksums(tmp_path: Path) -> None:
    result = real_result()

    summary = write_smoke_artifacts(
        result=result,
        source_text="exact text",
        output_root=tmp_path,
    )

    expected = {
        "predictions.npy",
        "events.json",
        "segments.json",
        "run.json",
        "checksums.json",
    }
    assert {path.name for path in tmp_path.iterdir()} == expected
    stored = np.load(tmp_path / "predictions.npy", allow_pickle=False)
    assert stored.shape == (2, TRIBE_CORTICAL_VERTEX_COUNT)
    assert stored.dtype == np.float32
    assert np.isfinite(stored).all()

    run = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert run["is_real_inference"] is True
    assert run["model_mode"] == "real"
    assert run["prediction_sha256"] == result.prediction_sha256
    assert run["source_text_sha256"] == (
        "sha256:" + hashlib.sha256(b"exact text").hexdigest()
    )
    assert run["shape"] == [2, TRIBE_CORTICAL_VERTEX_COUNT]
    assert run["dtype"] == "float32"
    assert run["device"]["name"] == "Fake A100"
    assert run["device"]["total_vram_bytes"] == 40_000_000_000
    assert summary == run

    checksums = json.loads(
        (tmp_path / "checksums.json").read_text(encoding="utf-8")
    )
    assert set(checksums) == {
        "predictions.npy",
        "events.json",
        "segments.json",
        "run.json",
    }
    for filename, digest in checksums.items():
        assert digest == (
            "sha256:"
            + hashlib.sha256((tmp_path / filename).read_bytes()).hexdigest()
        )
    assert checksums["predictions.npy"] == result.prediction_sha256

    events = json.loads((tmp_path / "events.json").read_text(encoding="utf-8"))
    assert events[0]["start"] == pytest.approx(0.1)
    assert events[1]["start"] == "source.txt"


def test_artifact_writer_rejects_non_real_prediction(tmp_path: Path) -> None:
    fixture = TribePrediction(
        predictions=np.zeros((1, TRIBE_CORTICAL_VERTEX_COUNT), dtype=np.float32),
        segments=[{"start": 0.0, "stop": 1.0, "word": "fixture"}],
        source_revision="fixture:source:v1",
        checkpoint_revision="fixture:checkpoint:v1",
        is_real_inference=False,
    )

    with pytest.raises(ValueError, match="requires a real TRIBE prediction"):
        write_smoke_artifacts(
            result=cast(RealTribePrediction, fixture),
            source_text="fixture",
            output_root=tmp_path,
        )


class FakeAdapter:
    def __init__(self, result: RealTribePrediction) -> None:
        self.result = result
        self.received_text: str | None = None

    def predict(self, text: str) -> RealTribePrediction:
        self.received_text = text
        return self.result


def test_cli_smoke_uses_exact_input_file_and_writes_output(tmp_path: Path) -> None:
    source_path = tmp_path / "input.txt"
    source_path.write_text("exact text\n", encoding="utf-8")
    output = tmp_path / "output"
    adapter = FakeAdapter(real_result())
    factory_calls: list[dict[str, object]] = []

    def factory(**kwargs: object) -> FakeAdapter:
        factory_calls.append(kwargs)
        return adapter

    exit_code = main(
        [
            "smoke",
            "--input",
            str(source_path),
            "--output",
            str(output),
            "--cache-root",
            str(tmp_path / "cache"),
            "--device",
            "cpu",
            "--allow-slow-cpu",
        ],
        adapter_factory=factory,
    )

    assert exit_code == 0
    assert adapter.received_text == "exact text\n"
    assert (output / "run.json").is_file()
    assert factory_calls == [
        {
            "cache_root": (tmp_path / "cache"),
            "device": "cpu",
            "allow_slow_cpu": True,
        }
    ]


def test_cli_smoke_accepts_inline_text(tmp_path: Path) -> None:
    adapter = FakeAdapter(real_result())

    exit_code = main(
        ["smoke", "--text", "exact text", "--output", str(tmp_path / "out")],
        adapter_factory=lambda **kwargs: adapter,
    )

    assert exit_code == 0
    assert adapter.received_text == "exact text"


def test_cli_returns_nonzero_and_prints_gpu_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    class RefusingAdapter:
        def predict(self, text: str) -> RealTribePrediction:
            del text
            raise RuntimeError("CUDA GPU with at least 40 GB VRAM required")

    exit_code = main(
        ["smoke", "--text", "test", "--output", str(tmp_path / "out")],
        adapter_factory=lambda **kwargs: RefusingAdapter(),
    )

    captured = capsys.readouterr()
    assert exit_code != 0
    assert "CUDA GPU with at least 40 GB VRAM required" in captured.err
    assert not (tmp_path / "out").exists()


def test_cli_rejects_text_and_input_together(tmp_path: Path) -> None:
    source_path = tmp_path / "input.txt"
    source_path.write_text("input", encoding="utf-8")

    with pytest.raises(SystemExit) as caught:
        main(
            [
                "smoke",
                "--text",
                "inline",
                "--input",
                str(source_path),
            ],
            adapter_factory=cast_factory(lambda **kwargs: FakeAdapter(real_result())),
        )
    assert caught.value.code == 2


def cast_factory(factory: Callable[..., FakeAdapter]) -> Callable[..., FakeAdapter]:
    return factory
