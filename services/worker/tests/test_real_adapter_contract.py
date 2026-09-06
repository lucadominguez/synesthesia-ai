"""Contract tests for the pinned real TRIBE adapter without loading TRIBE."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, cast

import numpy as np
import pytest

from synesthesia_worker.tribe import real as real_module
from synesthesia_worker.tribe.base import TRIBE_CORTICAL_VERTEX_COUNT
from synesthesia_worker.tribe.real import (
    MINIMUM_CUDA_VRAM_BYTES,
    TRIBE_CHECKPOINT_REVISION,
    TRIBE_MODEL_ID,
    TRIBE_SOURCE_REVISION,
    CudaDeviceEvidence,
    RealTribeAdapter,
    RealTribePrediction,
)


@dataclass
class FakeWordEvent:
    word: str


@dataclass
class FakeSegment:
    start: float
    duration: float
    timeline: str
    words: tuple[str, ...]

    @property
    def stop(self) -> float:
        return self.start + self.duration

    @property
    def ns_events(self) -> list[FakeWordEvent]:
        return [FakeWordEvent(word) for word in self.words]


class FakeEvents:
    def __init__(self, records: list[dict[str, object]]) -> None:
        self._records = records

    def to_dict(self, orient: str) -> list[dict[str, object]]:
        assert orient == "records"
        return [dict(record) for record in self._records]


class FakeTribeModel:
    def __init__(self, *, fail_prediction: bool = False, no_words: bool = False) -> None:
        self.fail_prediction = fail_prediction
        self.no_words = no_words
        self.received_text: str | None = None
        self.received_verbose: bool | None = None

    def get_events_dataframe(self, *, text_path: str) -> FakeEvents:
        path = Path(text_path)
        assert path.suffix == ".txt"
        self.received_text = path.read_text(encoding="utf-8")
        return FakeEvents(
            [
                {"type": "Word", "word": "exact", "start": 0.1, "duration": 0.2},
                {"type": "Word", "word": "text", "start": 1.1, "duration": 0.2},
            ]
        )

    def predict(
        self, *, events: FakeEvents, verbose: bool
    ) -> tuple[np.ndarray, list[FakeSegment]]:
        records = events.to_dict("records")
        self.received_text = records[-1]["context"]
        self.received_verbose = verbose
        if self.fail_prediction:
            raise RuntimeError("fake model prediction failed")
        values = np.stack(
            [
                np.full(TRIBE_CORTICAL_VERTEX_COUNT, 0.25, dtype=np.float32),
                np.full(TRIBE_CORTICAL_VERTEX_COUNT, 0.75, dtype=np.float32),
            ]
        )
        segments = [
            FakeSegment(0.0, 1.0, "default", () if self.no_words else ("exact",)),
            FakeSegment(1.0, 1.0, "default", () if self.no_words else ("text",)),
        ]
        return values, segments


def cuda_probe(
    *, available: bool = True, total_vram_bytes: int = MINIMUM_CUDA_VRAM_BYTES
) -> Callable[[str], CudaDeviceEvidence]:
    def probe(requested_device: str) -> CudaDeviceEvidence:
        return CudaDeviceEvidence(
            requested_device=requested_device,
            cuda_available=available,
            device_name="Fake A100" if available else "none",
            total_vram_bytes=total_vram_bytes if available else 0,
        )

    return probe


def adapter_with_fake(
    tmp_path: Path,
    *,
    device: str = "cuda",
    allow_slow_cpu: bool = False,
    model: FakeTribeModel | None = None,
    probe: Callable[[str], CudaDeviceEvidence] | None = None,
) -> tuple[RealTribeAdapter, FakeTribeModel, list[dict[str, object]]]:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    selected_model = model or FakeTribeModel()
    factory_calls: list[dict[str, object]] = []

    def factory(
        checkpoint_dir: Path, *, cache_folder: Path, device: str
    ) -> FakeTribeModel:
        factory_calls.append(
            {
                "checkpoint_dir": checkpoint_dir,
                "cache_folder": cache_folder,
                "device": device,
            }
        )
        return selected_model

    adapter = RealTribeAdapter(
        cache_root=tmp_path / "cache",
        checkpoint_root=checkpoint,
        device=device,
        allow_slow_cpu=allow_slow_cpu,
        model_factory=factory,
        device_probe=probe or cuda_probe(),
    )
    return adapter, selected_model, factory_calls


def test_direct_text_never_calls_speech_transcription(tmp_path: Path) -> None:
    model = FakeTribeModel()
    def forbidden(**kwargs):
        raise AssertionError("pasted text must not be sent to TTS or transcription")
    model.get_events_dataframe = forbidden
    adapter, _, _ = adapter_with_fake(tmp_path, model=model)
    result = adapter.predict("exact text")
    assert [event["text"] for event in result.events] == ["exact", "text"]
    assert [event["start"] for event in result.events] == [0.0, 1.0]
    assert [event["context"] for event in result.events] == ["exact", "exact text"]
    assert all(event["type"] == "Word" for event in result.events)
    assert result.input_protocol == "text-only-1s-word-1.0.0"


def test_pinned_revisions_are_exact() -> None:
    assert TRIBE_SOURCE_REVISION == "af58661791a351a448a489042a28f6c37e1c14b7"
    assert TRIBE_CHECKPOINT_REVISION == "f894e783020944dcd96e5568550afe2aa9743f9f"
    assert TRIBE_MODEL_ID == "facebook/tribev2"
    assert MINIMUM_CUDA_VRAM_BYTES == 40_000_000_000


def test_cuda_is_required_before_model_loading(tmp_path: Path) -> None:
    adapter, _, factory_calls = adapter_with_fake(
        tmp_path, probe=cuda_probe(available=False)
    )

    with pytest.raises(
        RuntimeError, match="CUDA GPU with at least 40 GB VRAM required"
    ):
        adapter.predict("exact text")

    assert factory_calls == []


def test_low_vram_is_rejected_before_model_loading(tmp_path: Path) -> None:
    adapter, _, factory_calls = adapter_with_fake(
        tmp_path,
        probe=cuda_probe(total_vram_bytes=MINIMUM_CUDA_VRAM_BYTES - 1),
    )

    with pytest.raises(
        RuntimeError, match="CUDA GPU with at least 40 GB VRAM required"
    ):
        adapter.predict("exact text")

    assert factory_calls == []


def test_cpu_requires_explicit_slow_mode(tmp_path: Path) -> None:
    adapter, _, factory_calls = adapter_with_fake(
        tmp_path,
        device="cpu",
        allow_slow_cpu=False,
        probe=cuda_probe(available=False),
    )

    with pytest.raises(RuntimeError, match="CPU mode requires --allow-slow-cpu"):
        adapter.predict("exact text")

    assert factory_calls == []


def test_explicit_slow_cpu_mode_runs_fake_model(tmp_path: Path) -> None:
    adapter, model, factory_calls = adapter_with_fake(
        tmp_path,
        device="cpu",
        allow_slow_cpu=True,
        probe=cuda_probe(available=False),
    )

    result = adapter.predict("exact text")

    assert result.is_real_inference is True
    assert result.device.cuda_available is False
    assert model.received_text == "exact text"
    assert factory_calls[0]["device"] == "cpu"


def test_real_flag_is_set_only_after_model_prediction_returns(tmp_path: Path) -> None:
    model = FakeTribeModel(fail_prediction=True)
    adapter, _, _ = adapter_with_fake(tmp_path, model=model)

    with pytest.raises(RuntimeError, match="fake model prediction failed"):
        adapter.predict("exact text")

    assert adapter.last_prediction is None


def test_success_records_revisions_hash_events_and_device(tmp_path: Path) -> None:
    adapter, model, factory_calls = adapter_with_fake(tmp_path)

    result = adapter.predict("exact text")

    assert isinstance(result, RealTribePrediction)
    assert result.is_real_inference is True
    assert result.source_revision == TRIBE_SOURCE_REVISION
    assert result.checkpoint_revision == f"hf:{TRIBE_CHECKPOINT_REVISION}"
    buffer = io.BytesIO()
    np.save(buffer, result.predictions, allow_pickle=False)
    expected_hash = hashlib.sha256(buffer.getvalue()).hexdigest()
    assert result.prediction_sha256 == f"sha256:{expected_hash}"
    assert [event["text"] for event in result.events] == ["exact", "text"]
    assert result.input_protocol == "text-only-1s-word-1.0.0"
    assert result.device.device_name == "Fake A100"
    assert result.device.total_vram_bytes == MINIMUM_CUDA_VRAM_BYTES
    assert result.predictions.flags.writeable is False
    assert model.received_verbose is False
    assert factory_calls == [
        {
            "checkpoint_dir": (tmp_path / "checkpoint").resolve(),
            "cache_folder": (tmp_path / "cache").resolve(),
            "device": "cuda",
        }
    ]


def test_nonfinite_optional_event_metadata_is_recorded_as_null() -> None:
    events = FakeEvents(
        [
            {
                "word": "exact",
                "start": 0.0,
                "optional": np.nan,
                "nested": [np.inf, {"missing": -np.inf}],
            }
        ]
    )

    assert real_module._event_records(events) == [
        {
            "word": "exact",
            "start": 0.0,
            "optional": None,
            "nested": [None, {"missing": None}],
        }
    ]


def test_real_segments_are_serialized_from_upstream_objects(tmp_path: Path) -> None:
    adapter, _, _ = adapter_with_fake(tmp_path)

    result = adapter.predict("exact text")

    assert result.segments == [
        {
            "start": 0.0,
            "stop": 1.0,
            "word": "exact",
            "words": ["exact"],
            "timeline": "default",
        },
        {
            "start": 1.0,
            "stop": 2.0,
            "word": "text",
            "words": ["text"],
            "timeline": "default",
        },
    ]


def test_text_segment_without_word_events_fails_closed(tmp_path: Path) -> None:
    adapter, _, _ = adapter_with_fake(tmp_path, model=FakeTribeModel(no_words=True))

    with pytest.raises(ValueError, match="TRIBE text segment contains no word events"):
        adapter.predict("exact text")


def test_model_load_is_lazy_and_cached(tmp_path: Path) -> None:
    adapter, _, factory_calls = adapter_with_fake(tmp_path)

    adapter.predict("exact text")
    adapter.predict("exact text")

    assert len(factory_calls) == 1


@pytest.mark.parametrize("text", ["", "   "])
def test_real_adapter_rejects_empty_text(tmp_path: Path, text: str) -> None:
    adapter, _, factory_calls = adapter_with_fake(tmp_path)
    with pytest.raises(ValueError, match="text must be non-empty"):
        adapter.predict(text)
    assert factory_calls == []


def test_real_adapter_rejects_non_string_text(tmp_path: Path) -> None:
    adapter, _, factory_calls = adapter_with_fake(tmp_path)
    with pytest.raises(TypeError, match="text must be a string"):
        adapter.predict(cast(str, 1))
    assert factory_calls == []


def test_checkpoint_resolver_receives_pinned_revision(tmp_path: Path) -> None:
    resolved = tmp_path / "resolved-checkpoint"
    resolved.mkdir()
    calls: list[tuple[str, str, Path]] = []

    def resolver(model_id: str, revision: str, cache_root: Path) -> Path:
        calls.append((model_id, revision, cache_root))
        return resolved

    model = FakeTribeModel()
    adapter = RealTribeAdapter(
        cache_root=tmp_path / "cache",
        checkpoint_resolver=resolver,
        model_factory=lambda checkpoint_dir, **kwargs: model,
        device_probe=cuda_probe(),
    )

    adapter.predict("exact text")

    assert calls == [
        (
            TRIBE_MODEL_ID,
            TRIBE_CHECKPOINT_REVISION,
            (tmp_path / "cache").resolve(),
        )
    ]


def test_missing_hf_token_rejects_before_checkpoint_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    resolver_calls: list[tuple[str, str, Path]] = []

    def resolver(model_id: str, revision: str, cache_root: Path) -> Path:
        resolver_calls.append((model_id, revision, cache_root))
        return tmp_path / "never-used"

    adapter = RealTribeAdapter(
        cache_root=tmp_path / "cache",
        checkpoint_resolver=resolver,
        device_probe=cuda_probe(),
    )

    with pytest.raises(RuntimeError, match="HF_TOKEN is required"):
        adapter.predict("exact text")

    assert resolver_calls == []


def test_default_factory_overrides_hard_coded_text_cuda_for_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, object]] = []

    class Model:
        @classmethod
        def from_pretrained(cls, checkpoint_dir: Path, **kwargs: object) -> object:
            del cls, checkpoint_dir
            calls.append(kwargs)
            return object()

    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setattr(
        real_module.importlib,
        "import_module",
        lambda name: SimpleNamespace(TribeModel=Model),
    )

    real_module._default_model_factory(
        tmp_path, cache_folder=tmp_path / "cache", device="cpu"
    )

    assert calls[0]["device"] == "cpu"
    assert calls[0]["config_update"] == {
        "data.text_feature.device": "cpu",
        "data.audio_feature.device": "cpu",
    }


def test_source_tree_and_dependency_lock_pin_upstream() -> None:
    root = Path(__file__).parents[1]
    requirements = (root / "requirements-tribe.lock").read_text(encoding="utf-8")
    dockerfile = (root / "Dockerfile.cuda").read_text(encoding="utf-8")

    assert (
        "git+https://github.com/facebookresearch/tribev2.git@"
        + TRIBE_SOURCE_REVISION
    ) in requirements
    assert "numpy==2.2.6" in requirements
    assert "torch==2.6.0" in requirements
    assert "torchvision==0.21.0" in requirements
    assert "torchaudio==2.6.0" in requirements
    assert "whisperx==3.3.4" in requirements
    assert "pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime@sha256:" in dockerfile
    assert "UV_OFFLINE=1" in dockerfile
