"""Compose real TRIBE inference, reading baselines, and neural typography."""

from __future__ import annotations

import hashlib
import json
import os
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

from synesthesia_research.calibrators import (
    CalibratorBundle,
    load_calibrator,
)
from synesthesia_research.features import TEXT_FEATURE_COLUMNS, extract_text_features
from synesthesia_worker.device_routing import DeviceRoute, auto_device_route
from synesthesia_worker.rendering import CalibratorEvidence, render_neural_words
from synesthesia_worker.style_policy import ReadingSignal, ReadingSignals
from synesthesia_worker.tribe.alignment import (
    align_events_to_source,
    map_prediction_bins_to_source_words,
)
from synesthesia_worker.tribe.base import TribePrediction
from synesthesia_worker.tribe.real import RealTribeAdapter, RealTribePrediction

from .docker_adapter import DockerTribeAdapter


class AdapterLike(Protocol):
    def predict(self, text: str) -> RealTribePrediction: ...


class AdapterFactory(Protocol):
    def __call__(
        self,
        *,
        cache_root: str | Path,
        device: str,
        allow_slow_cpu: bool,
    ) -> AdapterLike: ...


class SignalProvider(Protocol):
    def predict(self, words: tuple[str, ...]) -> tuple[ReadingSignals, ...]: ...

    def evidence(self) -> dict[str, CalibratorEvidence]: ...


class RouteProvider(Protocol):
    def __call__(self) -> DeviceRoute: ...


class BaselineSignalProvider:
    def __init__(
        self,
        *,
        bundles: Mapping[str, CalibratorBundle],
        evidence: Mapping[str, CalibratorEvidence],
    ) -> None:
        required = {"attention", "processing", "surprisal", "salience"}
        if set(bundles) != required or set(evidence) != required:
            raise ValueError("four reading baseline models are required")
        self._bundles = dict(bundles)
        self._evidence = dict(evidence)

    @classmethod
    def from_manifest(
        cls, *, repo_root: str | Path, manifest_path: str | Path
    ) -> "BaselineSignalProvider":
        root = Path(repo_root).expanduser().resolve()
        manifest_file = Path(manifest_path).expanduser().resolve()
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        if (
            manifest.get("real_target_data") is not True
            or manifest.get("release_eligible") is not True
            or manifest.get("training_tier") != "real-target-text-baseline"
            or manifest.get("tribe_enhanced") is not False
        ):
            raise ValueError("reading baseline manifest is not eligible")
        targets = manifest.get("targets")
        if not isinstance(targets, dict):
            raise ValueError("reading baseline manifest lacks targets")
        bundles: dict[str, CalibratorBundle] = {}
        evidence: dict[str, CalibratorEvidence] = {}
        for name in ("attention", "processing", "surprisal", "salience"):
            target = targets.get(name)
            if not isinstance(target, dict):
                raise ValueError(f"reading baseline target is missing: {name}")
            model = target.get("model")
            if not isinstance(model, dict):
                raise ValueError(f"reading baseline model identity is missing: {name}")
            relative_path = model.get("path")
            expected_hash = model.get("sha256")
            if not isinstance(relative_path, str) or not isinstance(expected_hash, str):
                raise ValueError(f"reading baseline model identity is invalid: {name}")
            model_path = (root / relative_path).resolve()
            if not model_path.is_relative_to(root):
                raise ValueError("reading baseline model path escapes repository root")
            if _sha256_file(model_path) != expected_hash:
                raise ValueError(f"reading baseline model checksum mismatch: {name}")
            bundle = load_calibrator(model_path)
            if (
                not bundle.release_eligible
                or bundle.training_tier != "real-target-text-baseline"
                or bundle.tribe_enhanced
                or bundle.feature_columns != TEXT_FEATURE_COLUMNS
            ):
                raise ValueError(f"reading baseline model claims are invalid: {name}")
            bundles[name] = bundle
            evidence[name] = CalibratorEvidence(
                version=str(manifest["artifact_version"]),
                artifact_sha256=expected_hash,
                training_tier=bundle.training_tier,
                tribe_enhanced=bundle.tribe_enhanced,
            )
        return cls(bundles=bundles, evidence=evidence)

    def predict(self, words: tuple[str, ...]) -> tuple[ReadingSignals, ...]:
        frame = extract_text_features(words)
        outputs = {
            name: bundle.predict(frame)
            for name, bundle in self._bundles.items()
        }
        return tuple(
            ReadingSignals(
                attention_risk=ReadingSignal(
                    float(outputs["attention"].mean[index]),
                    self._bundles["attention"].uncertainty_radius,
                ),
                processing_load=ReadingSignal(
                    float(outputs["processing"].mean[index]),
                    self._bundles["processing"].uncertainty_radius,
                ),
                surprisal=ReadingSignal(
                    float(outputs["surprisal"].mean[index]),
                    self._bundles["surprisal"].uncertainty_radius,
                ),
                semantic_salience=ReadingSignal(
                    float(outputs["salience"].mean[index]),
                    self._bundles["salience"].uncertainty_radius,
                ),
            )
            for index in range(len(words))
        )

    def evidence(self) -> dict[str, CalibratorEvidence]:
        return dict(self._evidence)


class AnalysisEngine:
    def __init__(
        self,
        *,
        cache_root: str | Path,
        adapter_factory: AdapterFactory,
        signal_provider: SignalProvider,
        route_provider: RouteProvider = auto_device_route,
    ) -> None:
        self._cache_root = Path(cache_root).expanduser().resolve()
        self._adapter_factory = adapter_factory
        self._signal_provider = signal_provider
        self._route_provider = route_provider
        self._adapter: AdapterLike | None = None
        self._adapter_route: DeviceRoute | None = None
        self._predictions: OrderedDict[str, RealTribePrediction] = OrderedDict()

    @classmethod
    def from_environment(cls) -> "AnalysisEngine":
        repo_root = Path(
            os.environ.get(
                "SYNESTHESIA_REPO_ROOT", Path(__file__).resolve().parents[4]
            )
        ).expanduser().resolve()
        manifest = Path(
            os.environ.get(
                "SYNESTHESIA_BASELINE_MANIFEST",
                repo_root
                / "artifacts/manifests/reading-text-baselines-0.1.0.json",
            )
        )
        provider = BaselineSignalProvider.from_manifest(
            repo_root=repo_root, manifest_path=manifest
        )
        return cls(
            cache_root=os.environ.get(
                "SYNESTHESIA_MODEL_CACHE", str(repo_root / "data/models")
            ),
            adapter_factory=resolve_adapter_factory(
                os.environ.get("SYNESTHESIA_TRIBE_RUNTIME")
            ),
            signal_provider=provider,
        )

    def health(self) -> dict[str, object]:
        route = self._route_provider()
        return {
            "status": "ok",
            "model_loaded": self._adapter is not None,
            "device_route": route.device,
            "device_reason": route.reason,
            "minimum_cuda_vram_bytes": route.minimum_cuda_vram_bytes,
        }

    def analyze(self, text: str, *, motion: bool) -> dict[str, object]:
        route = self._route_provider()
        adapter = self._adapter_for(route)
        cache_hit = text in self._predictions
        prediction = self._predictions[text] if cache_hit else adapter.predict(text)
        if not isinstance(prediction, TribePrediction):
            raise TypeError("adapter must return a RealTribePrediction")
        if not isinstance(prediction, RealTribePrediction) or not prediction.is_real_inference:
            raise ValueError("analysis requires real TRIBE inference")
        self._predictions[text] = prediction
        self._predictions.move_to_end(text)
        while len(self._predictions) > 8:
            self._predictions.popitem(last=False)
        events = alignment_events_from_prediction(prediction)
        alignment = align_events_to_source(text, events)
        words = map_prediction_bins_to_source_words(alignment, prediction)
        signals = self._signal_provider.predict(tuple(word.text for word in words))
        document = render_neural_words(
            source=text,
            prediction=prediction,
            aligned_words=words,
            reading_signals=signals,
            calibrators=self._signal_provider.evidence(),
            motion_enabled=motion,
        )
        payload = json.loads(document.canonical_json())
        payload["model"] = {
            "input_protocol": prediction.input_protocol,
            "mode": "real",
            "source_revision": prediction.source_revision,
            "checkpoint_revision": prediction.checkpoint_revision,
            "prediction_sha256": prediction.prediction_sha256,
        }
        payload["device"] = {
            "requested": prediction.device.requested_device,
            "name": prediction.device.device_name,
            "cuda_available": prediction.device.cuda_available,
            "total_vram_bytes": prediction.device.total_vram_bytes,
            "route_reason": route.reason,
            "minimum_cuda_vram_bytes": route.minimum_cuda_vram_bytes,
        }
        payload["cache"] = {"hit": cache_hit, "scope": "process-memory", "capacity": 8}
        payload["policy_version"] = "tribe-spatial-typography-0.2.0"
        # Ordered cortical geometry survives this fixed projection. No anatomical or
        # memory interpretation is claimed. Separate lineage leaves base hashes intact.
        from scipy.fft import dct
        import numpy as np
        cortical_mean = np.mean(np.stack([word.prediction for word in words]), axis=0)
        projected = dct(cortical_mean.astype(np.float64), type=2, norm='ortho')[:32]
        raw = projected.astype('<f8').tobytes()
        payload['research_features'] = {
            'version': 'ordered-cortex-dct32-1', 'values': projected.tolist(),
            'sha256': 'sha256:' + hashlib.sha256(raw).hexdigest(),
            'prediction_sha256': prediction.prediction_sha256,
            'interpretation': 'Fixed ordered-vertex DCT of mean aligned word predictions; not anatomical ROIs, learned semantic factors or validated retention predictors.'}
        return payload

    def _adapter_for(self, route: DeviceRoute) -> AdapterLike:
        if self._adapter is None or self._adapter_route != route:
            self._predictions.clear()
            self._adapter = self._adapter_factory(
                cache_root=self._cache_root,
                device=route.device,
                allow_slow_cpu=route.allow_slow_cpu,
            )
            self._adapter_route = route
        return self._adapter


def _events_have_words(events: list[dict[str, object]]) -> bool:
    return bool(events) and all(
        isinstance(event.get("word"), str)
        and "start" in event
        and "stop" in event
        for event in events
    )


def alignment_events_from_prediction(
    prediction: RealTribePrediction,
) -> list[dict[str, object]]:
    word_events: list[dict[str, object]] = []
    for event in prediction.events:
        text = event.get("text")
        if (
            event.get("type") != "Word"
            or not isinstance(text, str)
            or not text.strip()
        ):
            continue
        word_events.append(
            {
                "word": text.strip(),
                "start": event.get("start"),
                "stop": event.get("stop"),
            }
        )
    if word_events:
        return word_events
    if _events_have_words(prediction.events):
        return [dict(event) for event in prediction.events]
    return [dict(segment) for segment in prediction.segments]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def resolve_adapter_factory(runtime: str | None) -> AdapterFactory:
    selected = runtime or "docker"
    if selected == "docker":
        return DockerTribeAdapter
    if selected == "local":
        return RealTribeAdapter
    raise ValueError("SYNESTHESIA_TRIBE_RUNTIME must be docker or local")


__all__ = [
    "AnalysisEngine",
    "BaselineSignalProvider",
    "alignment_events_from_prediction",
    "resolve_adapter_factory",
]
