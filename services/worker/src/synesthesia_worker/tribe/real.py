"""Pinned real TRIBE v2 adapter with fail-closed hardware provenance."""

from __future__ import annotations

import copy
import importlib
import math
import os
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import numpy as np

from .alignment import _source_tokens
from .base import TribePrediction

TEXT_INPUT_PROTOCOL = "text-only-1s-word-1.0.0"

TRIBE_SOURCE_REVISION = "af58661791a351a448a489042a28f6c37e1c14b7"
TRIBE_CHECKPOINT_REVISION = "f894e783020944dcd96e5568550afe2aa9743f9f"
TRIBE_MODEL_ID = "facebook/tribev2"
MINIMUM_CUDA_VRAM_BYTES = 40_000_000_000


@dataclass(frozen=True)
class CudaDeviceEvidence:
    """Hardware evidence captured before model loading."""

    requested_device: str
    cuda_available: bool
    device_name: str
    total_vram_bytes: int

    def __post_init__(self) -> None:
        if self.requested_device not in {"cuda", "cpu"}:
            raise ValueError("requested_device must be 'cuda' or 'cpu'")
        if type(self.cuda_available) is not bool:
            raise TypeError("cuda_available must be a boolean")
        if not isinstance(self.device_name, str) or not self.device_name:
            raise ValueError("device_name must be a non-empty string")
        if type(self.total_vram_bytes) is not int or self.total_vram_bytes < 0:
            raise ValueError("total_vram_bytes must be a non-negative integer")


@dataclass(frozen=True)
class RealTribePrediction(TribePrediction):
    """Real prediction plus raw event records and device evidence."""

    events: list[dict[str, object]]
    device: CudaDeviceEvidence
    input_protocol: str = "legacy-tts-asr"

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.events, list) or not all(
            isinstance(event, dict) for event in self.events
        ):
            raise TypeError("events must be a list of dictionaries")
        if not isinstance(self.device, CudaDeviceEvidence):
            raise TypeError("device must be CudaDeviceEvidence")
        object.__setattr__(
            self, "events", [copy.deepcopy(event) for event in self.events]
        )


class EventsFrameLike(Protocol):
    def to_dict(self, orient: str) -> list[dict[str, object]]: ...


class TribeModelLike(Protocol):
    def get_events_dataframe(self, *, text_path: str) -> EventsFrameLike: ...

    def predict(
        self, *, events: EventsFrameLike, verbose: bool
    ) -> tuple[np.ndarray, list[object]]: ...


class ModelFactory(Protocol):
    def __call__(
        self, checkpoint_dir: Path, *, cache_folder: Path, device: str
    ) -> TribeModelLike: ...


class CheckpointResolver(Protocol):
    def __call__(self, model_id: str, revision: str, cache_root: Path) -> Path: ...


class DeviceProbe(Protocol):
    def __call__(self, requested_device: str) -> CudaDeviceEvidence: ...


class _CudaPropertiesLike(Protocol):
    name: object
    total_memory: int


class _CudaLike(Protocol):
    def is_available(self) -> bool: ...

    def get_device_properties(self, index: int) -> _CudaPropertiesLike: ...


class _TorchLike(Protocol):
    cuda: _CudaLike


class RealTribeAdapter:
    """Run a pinned TRIBE source/checkpoint pair on explicit hardware."""

    def __init__(
        self,
        *,
        cache_root: str | Path,
        checkpoint_root: str | Path | None = None,
        device: str = "cuda",
        allow_slow_cpu: bool = False,
        model_factory: ModelFactory | None = None,
        checkpoint_resolver: CheckpointResolver | None = None,
        device_probe: DeviceProbe | None = None,
    ) -> None:
        if device not in {"cuda", "cpu"}:
            raise ValueError("device must be 'cuda' or 'cpu'")
        if type(allow_slow_cpu) is not bool:
            raise TypeError("allow_slow_cpu must be a boolean")
        self.cache_root = Path(cache_root).expanduser().resolve()
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self._checkpoint_root = (
            Path(checkpoint_root).expanduser().resolve()
            if checkpoint_root is not None
            else None
        )
        self.device = device
        self.allow_slow_cpu = allow_slow_cpu
        self._requires_hf_token = model_factory is None
        self._model_factory = model_factory or _default_model_factory
        self._checkpoint_resolver = checkpoint_resolver or _default_checkpoint_resolver
        self._device_probe = device_probe or probe_device
        self._model: TribeModelLike | None = None
        self._model_lock = threading.Lock()
        self._last_prediction: RealTribePrediction | None = None

    @property
    def last_prediction(self) -> RealTribePrediction | None:
        return self._last_prediction

    def predict(self, text: str) -> RealTribePrediction:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not text.strip():
            raise ValueError("text must be non-empty")

        device_evidence = self._validated_device_evidence()
        model = self._get_model()
        events = direct_text_events(text)
        event_records = _event_records(events)
        predictions, raw_segments = model.predict(events=events, verbose=False)

        segments = [_serialize_segment(segment) for segment in raw_segments]
        result = RealTribePrediction(
            predictions=predictions,
            segments=segments,
            source_revision=TRIBE_SOURCE_REVISION,
            checkpoint_revision=f"hf:{TRIBE_CHECKPOINT_REVISION}",
            is_real_inference=True,
            events=event_records,
            device=device_evidence,
            input_protocol=TEXT_INPUT_PROTOCOL,
        )
        self._last_prediction = result
        return result

    def _validated_device_evidence(self) -> CudaDeviceEvidence:
        if self.device == "cpu" and not self.allow_slow_cpu:
            raise RuntimeError("CPU mode requires --allow-slow-cpu")
        evidence = self._device_probe(self.device)
        if not isinstance(evidence, CudaDeviceEvidence):
            raise TypeError("device probe must return CudaDeviceEvidence")
        if self.device == "cuda" and (
            not evidence.cuda_available
            or evidence.total_vram_bytes < MINIMUM_CUDA_VRAM_BYTES
        ):
            raise RuntimeError("CUDA GPU with at least 40 GB VRAM required")
        return evidence

    def _get_model(self) -> TribeModelLike:
        if self._model is not None:
            return self._model
        with self._model_lock:
            if self._model is None:
                if self._requires_hf_token and not os.environ.get("HF_TOKEN"):
                    raise RuntimeError(
                        "HF_TOKEN is required for the gated "
                        "meta-llama/Llama-3.2-3B text encoder"
                    )
                checkpoint_root = self._checkpoint_root
                if checkpoint_root is None:
                    checkpoint_root = self._checkpoint_resolver(
                        TRIBE_MODEL_ID,
                        TRIBE_CHECKPOINT_REVISION,
                        self.cache_root,
                    ).resolve()
                self._model = self._model_factory(
                    checkpoint_root,
                    cache_folder=self.cache_root,
                    device=self.device,
                )
        return self._model


def direct_text_events(text: str) -> EventsFrameLike:
    """Exact contextual Word stimuli, one second each; no network/TTS/ASR.

    This is an explicit experimental stimulus schedule, not measured reading
    time. One model TR per word avoids inventing sub-TR neural resolution.
    The pinned TRIBE model supports missing audio/video via zero modality input.
    """
    import pandas as pd

    words = _source_tokens(text)
    if not words:
        raise ValueError("source must contain at least one word")
    return pd.DataFrame([
        {"type": "Word", "text": word.text, "start": float(i),
         "duration": 1.0, "stop": float(i + 1), "timeline": "default",
         "subject": "default", "language": "english",
         "context": text[:word.end], "sentence": text,
         "sentence_char": word.start, "text_char": word.start,
         "sequence_id": 0}
        for i, word in enumerate(words)
    ])


def probe_device(requested_device: str) -> CudaDeviceEvidence:
    """Read live CUDA availability and device-0 VRAM through pinned torch."""

    if requested_device == "cpu":
        return CudaDeviceEvidence(
            requested_device="cpu",
            cuda_available=False,
            device_name="cpu",
            total_vram_bytes=0,
        )
    if requested_device != "cuda":
        raise ValueError("requested_device must be 'cuda' or 'cpu'")

    torch = cast(_TorchLike, importlib.import_module("torch"))

    if not torch.cuda.is_available():
        return CudaDeviceEvidence(
            requested_device="cuda",
            cuda_available=False,
            device_name="none",
            total_vram_bytes=0,
        )
    properties = torch.cuda.get_device_properties(0)
    return CudaDeviceEvidence(
        requested_device="cuda",
        cuda_available=True,
        device_name=str(properties.name),
        total_vram_bytes=int(properties.total_memory),
    )


def _default_checkpoint_resolver(
    model_id: str, revision: str, cache_root: Path
) -> Path:
    snapshot_download = getattr(
        importlib.import_module("huggingface_hub"), "snapshot_download"
    )

    snapshot = snapshot_download(
        repo_id=model_id,
        revision=revision,
        cache_dir=str(cache_root / "huggingface"),
        allow_patterns=["config.yaml", "best.ckpt", "LICENSE", "README.md"],
        token=os.environ.get("HF_TOKEN") or None,
    )
    return Path(snapshot)


def _default_model_factory(
    checkpoint_dir: Path, *, cache_folder: Path, device: str
) -> TribeModelLike:
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError(
            "HF_TOKEN is required for the gated meta-llama/Llama-3.2-3B text encoder"
        )
    tribe_model = getattr(importlib.import_module("tribev2"), "TribeModel")

    config_update = (
        {
            "data.text_feature.device": "cpu",
            "data.audio_feature.device": "cpu",
        }
        if device == "cpu"
        else None
    )

    return cast(
        TribeModelLike,
        tribe_model.from_pretrained(
            checkpoint_dir,
            cache_folder=cache_folder,
            device=device,
            config_update=config_update,
        ),
    )


def _event_records(events: EventsFrameLike) -> list[dict[str, object]]:
    records = events.to_dict("records")
    if not isinstance(records, list) or not all(
        isinstance(record, dict) for record in records
    ):
        raise TypeError("TRIBE events must serialize to a list of dictionaries")
    normalized: list[dict[str, object]] = []
    for record in records:
        value = _event_json_value(record)
        if not isinstance(value, dict):
            raise TypeError("TRIBE event normalization must preserve objects")
        normalized.append(value)
    return normalized


def _event_json_value(value: object) -> object:
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, (float, np.floating)):
        converted = float(value)
        return converted if math.isfinite(converted) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        normalized: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("TRIBE event keys must be strings")
            normalized[key] = _event_json_value(item)
        return normalized
    if isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    ):
        return [_event_json_value(item) for item in value]
    raise TypeError(f"TRIBE event value is not serializable: {type(value).__name__}")


def _serialize_segment(segment: object) -> dict[str, object]:
    start = _finite_attribute(segment, "start")
    stop = _finite_attribute(segment, "stop")
    if start < 0:
        raise ValueError("TRIBE segment start must be non-negative")
    if stop <= start:
        raise ValueError("TRIBE segment stop must be greater than start")

    raw_events = getattr(segment, "ns_events", None)
    if not isinstance(raw_events, list):
        raise TypeError("TRIBE segment ns_events must be a list")
    words: list[str] = []
    for event in raw_events:
        word = _event_word(event)
        if word is not None:
            words.append(word)
    if not words:
        raise ValueError("TRIBE text segment contains no word events")

    timeline = getattr(segment, "timeline", "")
    if not isinstance(timeline, str) or not timeline:
        raise ValueError("TRIBE segment timeline must be a non-empty string")
    return {
        "start": start,
        "stop": stop,
        "word": " ".join(words),
        "words": words,
        "timeline": timeline,
    }


def _finite_attribute(value: object, name: str) -> float:
    raw = getattr(value, name, None)
    if isinstance(raw, bool) or not isinstance(
        raw, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"TRIBE segment {name} must be finite numeric")
    converted = float(raw)
    if not math.isfinite(converted):
        raise ValueError(f"TRIBE segment {name} must be finite numeric")
    return converted


def _event_word(event: object) -> str | None:
    candidates: tuple[object, ...]
    if isinstance(event, Mapping):
        candidates = (event.get("word"), event.get("text"))
    else:
        candidates = (getattr(event, "word", None), getattr(event, "text", None))
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return None


__all__ = [
    "MINIMUM_CUDA_VRAM_BYTES",
    "TRIBE_CHECKPOINT_REVISION",
    "TRIBE_MODEL_ID",
    "TRIBE_SOURCE_REVISION",
    "CudaDeviceEvidence",
    "RealTribeAdapter",
    "RealTribePrediction",
    "probe_device",
]
