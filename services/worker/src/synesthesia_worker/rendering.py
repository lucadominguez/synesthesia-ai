"""Bind exact source words to neural typography and complete provenance."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from synesthesia_contracts import StyleVector, segment_text

from .cortical_summary import CORTICAL_SUMMARY_VERSION
from .style_policy import (
    POLICY_VERSION,
    ReadingSignals,
    neural_typography,
)
from .tribe.alignment import AlignedWordPrediction
from .tribe.base import TribePrediction, prediction_array_sha256
from .tribe.real import RealTribePrediction

_SHA256 = re.compile(r"^sha256:[0-9a-f]{64}$")
_CALIBRATORS = ("attention", "processing", "surprisal", "salience")
_EXPERIMENTAL_LABEL = "experimental predicted neural typography"


@dataclass(frozen=True)
class CalibratorEvidence:
    version: str
    artifact_sha256: str
    training_tier: str
    tribe_enhanced: bool

    def __post_init__(self) -> None:
        if not self.version.strip() or not self.training_tier.strip():
            raise ValueError("calibrator version and training tier must be non-empty")
        if not _SHA256.fullmatch(self.artifact_sha256):
            raise ValueError("calibrator artifact hash is invalid")
        if type(self.tribe_enhanced) is not bool:
            raise TypeError("tribe_enhanced must be a boolean")


@dataclass(frozen=True)
class RenderedSpan:
    start: int
    end: int
    text: str
    style: StyleVector
    confidence: float
    provenance_id: str


@dataclass(frozen=True)
class SpanProvenance:
    id: str
    start: int
    end: int
    text: str
    source_sha256: str
    prediction_sha256: str
    word_prediction_sha256: str
    tribe_source_revision: str
    tribe_checkpoint_revision: str
    device: dict[str, str | bool | int]
    event_index: int | None
    segment_index: int | None
    alignment_flag: str
    alignment_confidence: float
    summary_version: str
    neural_summary: tuple[float, ...]
    neural_features_sha256: str
    calibrators: dict[str, dict[str, object]]
    policy_version: str
    style_sha256: str
    experimental_label: str


@dataclass(frozen=True)
class RenderedDocument:
    source_sha256: str
    spans: tuple[RenderedSpan, ...]
    provenance: tuple[SpanProvenance, ...]

    def canonical_json(self) -> bytes:
        payload = {
            "source_sha256": self.source_sha256,
            "spans": [
                {
                    "start": span.start,
                    "end": span.end,
                    "text": span.text,
                    "style": span.style.model_dump(mode="json"),
                    "confidence": span.confidence,
                    "provenance_id": span.provenance_id,
                }
                for span in self.spans
            ],
            "provenance": [
                {
                    field: getattr(record, field)
                    for field in record.__dataclass_fields__
                }
                for record in self.provenance
            ],
        }
        return json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")


def render_neural_words(
    *,
    source: str,
    prediction: RealTribePrediction,
    aligned_words: Sequence[AlignedWordPrediction],
    reading_signals: Sequence[ReadingSignals],
    calibrators: Mapping[str, CalibratorEvidence],
    motion_enabled: bool,
) -> RenderedDocument:
    if not isinstance(source, str) or not source:
        raise ValueError("source must be non-empty text")
    if not isinstance(prediction, TribePrediction):
        raise TypeError("prediction must be a RealTribePrediction")
    if not isinstance(prediction, RealTribePrediction) or not prediction.is_real_inference:
        raise ValueError("rendering requires real TRIBE inference")
    if set(calibrators) != set(_CALIBRATORS) or not all(
        isinstance(value, CalibratorEvidence) for value in calibrators.values()
    ):
        raise ValueError("complete calibrator evidence is required")
    if not aligned_words or len(aligned_words) != len(reading_signals):
        raise ValueError("each aligned word requires reading signals")
    if type(motion_enabled) is not bool:
        raise TypeError("motion_enabled must be a boolean")

    boundaries = {0, len(source)}
    for source_span in segment_text(source):
        boundaries.add(source_span.start)
        boundaries.add(source_span.end)
    source_sha256 = _sha256(source.encode("utf-8"))
    spans: list[RenderedSpan] = []
    records: list[SpanProvenance] = []
    previous_end = 0
    for word, signals in zip(aligned_words, reading_signals, strict=True):
        if not isinstance(word, AlignedWordPrediction):
            raise TypeError("aligned words must be AlignedWordPrediction values")
        if word.start < previous_end or word.start not in boundaries or word.end not in boundaries:
            raise ValueError("aligned word offsets are invalid or split a grapheme")
        if source[word.start : word.end] != word.text:
            raise ValueError("aligned word is not an exact source slice")
        if not isinstance(signals, ReadingSignals):
            raise TypeError("reading signals must contain ReadingSignals values")

        summary = _summarize_vector(word.prediction)
        neural_features_sha256 = prediction_array_sha256(summary.reshape(1, 7))
        typography = neural_typography(
            summary,
            signals,
            model_mode="real",
            motion_enabled=motion_enabled,
        )
        calibrator_payload = _calibrator_payload(calibrators, signals)
        device = {
            "requested": prediction.device.requested_device,
            "cuda_available": prediction.device.cuda_available,
            "name": prediction.device.device_name,
            "total_vram_bytes": prediction.device.total_vram_bytes,
        }
        word_prediction_sha256 = prediction_array_sha256(
            word.prediction.reshape(1, -1)
        )
        neural_summary = tuple(float(value) for value in summary)
        lineage: dict[str, object] = {
            "start": word.start,
            "end": word.end,
            "text": word.text,
            "source_sha256": source_sha256,
            "prediction_sha256": prediction.prediction_sha256,
            "word_prediction_sha256": word_prediction_sha256,
            "tribe_source_revision": prediction.source_revision,
            "tribe_checkpoint_revision": prediction.checkpoint_revision,
            "device": device,
            "event_index": word.event_index,
            "segment_index": word.segment_index,
            "alignment_flag": word.provenance_flag,
            "alignment_confidence": word.confidence,
            "summary_version": CORTICAL_SUMMARY_VERSION,
            "neural_summary": neural_summary,
            "neural_features_sha256": neural_features_sha256,
            "calibrators": calibrator_payload,
            "policy_version": POLICY_VERSION,
            "style_sha256": typography.style_sha256,
            "experimental_label": _EXPERIMENTAL_LABEL,
        }
        provenance_id = _sha256(_canonical_json(lineage))
        record = SpanProvenance(
            id=provenance_id,
            start=word.start,
            end=word.end,
            text=word.text,
            source_sha256=source_sha256,
            prediction_sha256=prediction.prediction_sha256,
            word_prediction_sha256=word_prediction_sha256,
            tribe_source_revision=prediction.source_revision,
            tribe_checkpoint_revision=prediction.checkpoint_revision,
            device=device,
            event_index=word.event_index,
            segment_index=word.segment_index,
            alignment_flag=word.provenance_flag,
            alignment_confidence=word.confidence,
            summary_version=CORTICAL_SUMMARY_VERSION,
            neural_summary=neural_summary,
            neural_features_sha256=neural_features_sha256,
            calibrators=calibrator_payload,
            policy_version=POLICY_VERSION,
            style_sha256=typography.style_sha256,
            experimental_label=_EXPERIMENTAL_LABEL,
        )
        confidence = min(max(word.confidence * typography.confidence, 0.0), 1.0)
        spans.append(
            RenderedSpan(
                start=word.start,
                end=word.end,
                text=word.text,
                style=typography.style,
                confidence=confidence,
                provenance_id=provenance_id,
            )
        )
        records.append(record)
        previous_end = word.end
    return RenderedDocument(
        source_sha256=source_sha256,
        spans=tuple(spans),
        provenance=tuple(records),
    )


def _summarize_vector(vector: np.ndarray) -> np.ndarray:
    values = np.asarray(vector)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("word prediction must be a finite vector")
    summary = np.asarray(
        [
            values.mean(),
            values.std(),
            *np.quantile(values, (0.10, 0.25, 0.50, 0.75, 0.90)),
        ],
        dtype=np.float64,
    )
    if not np.isfinite(summary).all():
        raise ValueError("word cortical summary is nonfinite")
    summary.setflags(write=False)
    return summary


def _calibrator_payload(
    evidence: Mapping[str, CalibratorEvidence], signals: ReadingSignals
) -> dict[str, dict[str, object]]:
    signal_values = {
        "attention": signals.attention_risk,
        "processing": signals.processing_load,
        "surprisal": signals.surprisal,
        "salience": signals.semantic_salience,
    }
    return {
        name: {
            "version": evidence[name].version,
            "artifact_sha256": evidence[name].artifact_sha256,
            "training_tier": evidence[name].training_tier,
            "tribe_enhanced": evidence[name].tribe_enhanced,
            "value": signal_values[name].value,
            "uncertainty": signal_values[name].uncertainty,
        }
        for name in _CALIBRATORS
    }


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _sha256(value: bytes) -> str:
    return "sha256:" + hashlib.sha256(value).hexdigest()


__all__ = [
    "CalibratorEvidence",
    "RenderedDocument",
    "RenderedSpan",
    "SpanProvenance",
    "render_neural_words",
]
