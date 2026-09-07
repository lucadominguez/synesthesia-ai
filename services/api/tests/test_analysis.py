"""Production analysis composition tests."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import pytest

from synesthesia_api.analysis import (
    AnalysisEngine,
    alignment_events_from_prediction,
    resolve_adapter_factory,
)
from synesthesia_api.docker_adapter import DockerTribeAdapter
from synesthesia_worker.device_routing import DeviceRoute
from synesthesia_worker.rendering import CalibratorEvidence
from synesthesia_worker.style_policy import ReadingSignal, ReadingSignals
from synesthesia_worker.tribe.base import TRIBE_CORTICAL_VERTEX_COUNT, TribePrediction
from synesthesia_worker.tribe.real import (
    CudaDeviceEvidence,
    RealTribeAdapter,
    RealTribePrediction,
)


def real_prediction() -> RealTribePrediction:
    return RealTribePrediction(
        predictions=np.stack(
            [
                np.linspace(-1.0, 1.0, TRIBE_CORTICAL_VERTEX_COUNT, dtype=np.float32),
                np.linspace(0.0, 2.0, TRIBE_CORTICAL_VERTEX_COUNT, dtype=np.float32),
            ]
        ),
        segments=[
            {"start": 0.0, "stop": 1.0, "word": "Alpha"},
            {"start": 1.0, "stop": 2.0, "word": "beta"},
        ],
        source_revision="af58661791a351a448a489042a28f6c37e1c14b7",
        checkpoint_revision="hf:f894e783020944dcd96e5568550afe2aa9743f9f",
        is_real_inference=True,
        events=[
            {"word": "Alpha", "start": 0.0, "stop": 0.2},
            {"word": "beta", "start": 1.0, "stop": 1.2},
        ],
        device=CudaDeviceEvidence(
            requested_device="cpu",
            cuda_available=False,
            device_name="cpu",
            total_vram_bytes=0,
        ),
    )


class Adapter:
    def __init__(self, prediction: RealTribePrediction) -> None:
        self.prediction = prediction
        self.received: str | None = None

    def predict(self, text: str) -> RealTribePrediction:
        self.received = text
        return self.prediction


class AdapterFactory:
    def __init__(self, prediction: RealTribePrediction) -> None:
        self.adapter = Adapter(prediction)
        self.kwargs: dict[str, object] = {}

    def __call__(
        self, *, cache_root: str | Path, device: str, allow_slow_cpu: bool
    ) -> Adapter:
        self.kwargs = {
            "cache_root": cache_root,
            "device": device,
            "allow_slow_cpu": allow_slow_cpu,
        }
        return self.adapter


class Signals:
    def predict(self, words: tuple[str, ...]) -> tuple[ReadingSignals, ...]:
        return tuple(
            ReadingSignals(
                attention_risk=ReadingSignal(0.2, 0.1),
                processing_load=ReadingSignal(0.4, 0.2),
                surprisal=ReadingSignal(0.7, 0.2),
                semantic_salience=ReadingSignal(0.6, 0.1),
            )
            for _ in words
        )

    def evidence(self) -> dict[str, CalibratorEvidence]:
        return {
            name: CalibratorEvidence(
                version="reading-text-baselines-0.1.0",
                artifact_sha256="sha256:" + digit * 64,
                training_tier="real-target-text-baseline",
                tribe_enhanced=False,
            )
            for name, digit in zip(
                ("attention", "processing", "surprisal", "salience"),
                ("1", "2", "3", "4"),
                strict=True,
            )
        }


def cpu_route() -> DeviceRoute:
    evidence = CudaDeviceEvidence(
        requested_device="cuda",
        cuda_available=False,
        device_name="unavailable",
        total_vram_bytes=0,
    )
    return DeviceRoute(
        device="cpu",
        allow_slow_cpu=True,
        reason="cuda_unavailable",
        detected=evidence,
    )


def test_richer_features_are_separate_from_base_style_integrity(tmp_path):
    engine = AnalysisEngine(cache_root=tmp_path, adapter_factory=AdapterFactory(real_prediction()), signal_provider=Signals(), route_provider=cpu_route)
    result = engine.analyze('Alpha beta.', motion=False)
    assert 'research_features' in result, 'richer cortical features missing'
    features = result['research_features']
    assert len(features['values']) == 32
    assert np.isfinite(features['values']).all()
    assert features['prediction_sha256'] == result['model']['prediction_sha256']
    assert features['sha256'].startswith('sha256:')
    assert 'not anatomical' in features['interpretation']


def test_repeat_passage_reuses_prediction_but_recomputes_policy(tmp_path) -> None:
    factory = AdapterFactory(real_prediction())
    engine = AnalysisEngine(cache_root=tmp_path, adapter_factory=factory, signal_provider=Signals(), route_provider=cpu_route)
    first = engine.analyze("Alpha beta.", motion=False)
    def forbidden(text):
        raise AssertionError("identical passage must not rerun heavy inference")
    factory.adapter.predict = forbidden
    second = engine.analyze("Alpha beta.", motion=True)
    assert first["model"] == second["model"]
    assert first["cache"]["hit"] is False
    assert second["cache"]["hit"] is True
    assert first["spans"][0]["style"]["motion"]["kind"] == "none"
    assert second["spans"][0]["style"]["motion"]["kind"] == "pulse"


def test_real_analysis_composes_routing_alignment_signals_and_provenance(tmp_path) -> None:
    factory = AdapterFactory(real_prediction())
    engine = AnalysisEngine(
        cache_root=tmp_path,
        adapter_factory=factory,
        signal_provider=Signals(),
        route_provider=cpu_route,
    )

    payload = engine.analyze("Alpha beta.", motion=False)

    assert factory.kwargs["device"] == "cpu"
    assert factory.kwargs["allow_slow_cpu"] is True
    assert factory.adapter.received == "Alpha beta."
    assert payload["model"]["mode"] == "real"
    assert payload["device"]["route_reason"] == "cuda_unavailable"
    assert [span["text"] for span in payload["spans"]] == ["Alpha", "beta"]
    assert all(record["prediction_sha256"] for record in payload["provenance"])


def test_fixture_prediction_cannot_cross_analysis_boundary(tmp_path) -> None:
    fixture = TribePrediction(
        predictions=np.zeros((1, TRIBE_CORTICAL_VERTEX_COUNT), dtype=np.float32),
        segments=[{"start": 0.0, "stop": 1.0, "word": "Alpha"}],
        source_revision="fixture:source:v1",
        checkpoint_revision="fixture:checkpoint:v1",
        is_real_inference=False,
    )
    factory = AdapterFactory(cast(RealTribePrediction, fixture))
    engine = AnalysisEngine(
        cache_root=tmp_path,
        adapter_factory=factory,
        signal_provider=Signals(),
        route_provider=cpu_route,
    )

    with pytest.raises(ValueError, match="real TRIBE"):
        engine.analyze("Alpha", motion=False)


def test_runtime_defaults_to_pinned_docker_and_local_requires_opt_in() -> None:
    assert resolve_adapter_factory(None) is DockerTribeAdapter
    assert resolve_adapter_factory("docker") is DockerTribeAdapter
    assert resolve_adapter_factory("local") is RealTribeAdapter
    with pytest.raises(ValueError, match="RUNTIME"):
        resolve_adapter_factory("fixture")


def test_real_word_events_are_selected_from_multimodal_event_rows() -> None:
    prediction = real_prediction()
    prediction.events[:] = [
        {"type": "Audio", "start": 0.0, "stop": 1.4, "text": None},
        {"type": "Sentence", "start": 0.03, "stop": 1.25, "text": "Alpha beta"},
        {"type": "Word", "start": 0.03, "stop": 0.59, "text": "Alpha"},
        {"type": "Word", "start": 0.65, "stop": 1.25, "text": "Beta"},
    ]

    assert alignment_events_from_prediction(prediction) == [
        {"word": "Alpha", "start": 0.03, "stop": 0.59},
        {"word": "Beta", "start": 0.65, "stop": 1.25},
    ]
