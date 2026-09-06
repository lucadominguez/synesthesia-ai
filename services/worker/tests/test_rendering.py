"""Exact styled-span rendering and provenance tests."""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest

from synesthesia_worker.rendering import (
    CalibratorEvidence,
    render_neural_words,
)
from synesthesia_worker.style_policy import ReadingSignal, ReadingSignals
from synesthesia_worker.tribe.alignment import (
    align_events_to_source,
    map_prediction_bins_to_source_words,
)
from synesthesia_worker.tribe.base import TRIBE_CORTICAL_VERTEX_COUNT, TribePrediction
from synesthesia_worker.tribe.real import CudaDeviceEvidence, RealTribePrediction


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


def reading_signals() -> ReadingSignals:
    return ReadingSignals(
        attention_risk=ReadingSignal(0.2, 0.1),
        processing_load=ReadingSignal(0.4, 0.2),
        surprisal=ReadingSignal(0.7, 0.2),
        semantic_salience=ReadingSignal(0.6, 0.1),
    )


def evidence() -> dict[str, CalibratorEvidence]:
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


def aligned_words(source: str, prediction: RealTribePrediction):
    alignment = align_events_to_source(source, prediction.events)
    return map_prediction_bins_to_source_words(alignment, prediction)


def test_every_style_is_an_exact_source_slice_with_complete_provenance() -> None:
    source = "Alpha beta."
    prediction = real_prediction()

    rendered = render_neural_words(
        source=source,
        prediction=prediction,
        aligned_words=aligned_words(source, prediction),
        reading_signals=(reading_signals(), reading_signals()),
        calibrators=evidence(),
        motion_enabled=False,
    )

    assert len(rendered.spans) == len(rendered.provenance) == 2
    assert rendered.source_sha256.startswith("sha256:")
    cursor = 0
    rebuilt = ""
    for span in rendered.spans:
        rebuilt += source[cursor : span.start] + span.text
        cursor = span.end
        assert source[span.start : span.end] == span.text
        assert span.provenance_id in {record.id for record in rendered.provenance}
    rebuilt += source[cursor:]
    assert rebuilt == source

    for record in rendered.provenance:
        assert record.source_sha256 == rendered.source_sha256
        assert record.prediction_sha256 == prediction.prediction_sha256
        assert record.tribe_source_revision == prediction.source_revision
        assert record.tribe_checkpoint_revision == prediction.checkpoint_revision
        assert record.device["requested"] == "cpu"
        assert record.summary_version == "tribe-spatial-dct-0.2.0"
        assert record.policy_version == "tribe-spatial-typography-0.2.0"
        assert set(record.calibrators) == set(evidence())
        assert record.experimental_label == "experimental predicted neural typography"
        assert record.style_sha256.startswith("sha256:")
        assert record.neural_features_sha256.startswith("sha256:")


def test_spatially_different_vectors_do_not_collapse_to_identical_styles() -> None:
    from dataclasses import replace
    # Same histogram, different cortical locations. Global quantiles lose this.
    v = np.repeat(np.array([-0.1, 0.1], dtype=np.float32), TRIBE_CORTICAL_VERTEX_COUNT // 2)
    prediction = replace(real_prediction(), predictions=np.stack([v, v[::-1]]))
    rendered = render_neural_words(
        source="Alpha beta", prediction=prediction,
        aligned_words=aligned_words("Alpha beta", prediction),
        reading_signals=(reading_signals(), reading_signals()),
        calibrators=evidence(), motion_enabled=False,
    )
    a, b = [span.style for span in rendered.spans]
    def lab(style):
        l, c, h = style.oklch
        return np.array([l, c*np.cos(np.deg2rad(h)), c*np.sin(np.deg2rad(h))])
    assert np.linalg.norm(lab(a)-lab(b)) >= 0.05
    assert rendered.provenance[0].neural_summary != rendered.provenance[1].neural_summary


def test_rendering_is_byte_deterministic() -> None:
    source = "Alpha beta."
    prediction = real_prediction()
    arguments = {
        "source": source,
        "prediction": prediction,
        "aligned_words": aligned_words(source, prediction),
        "reading_signals": (reading_signals(), reading_signals()),
        "calibrators": evidence(),
        "motion_enabled": False,
    }

    first = render_neural_words(**arguments)
    second = render_neural_words(**arguments)

    assert first.canonical_json() == second.canonical_json()


def test_fixture_and_missing_calibrator_lineage_fail_closed() -> None:
    source = "Alpha"
    fixture = TribePrediction(
        predictions=np.zeros((1, TRIBE_CORTICAL_VERTEX_COUNT), dtype=np.float32),
        segments=[{"start": 0.0, "stop": 1.0, "word": "Alpha"}],
        source_revision="fixture:source:v1",
        checkpoint_revision="fixture:checkpoint:v1",
        is_real_inference=False,
    )
    fixture_alignment = align_events_to_source(
        source, [{"word": "Alpha", "start": 0.0, "stop": 0.2}]
    )
    fixture_words = map_prediction_bins_to_source_words(fixture_alignment, fixture)

    with pytest.raises(ValueError, match="real TRIBE"):
        render_neural_words(
            source=source,
            prediction=cast(RealTribePrediction, fixture),
            aligned_words=fixture_words,
            reading_signals=(reading_signals(),),
            calibrators=evidence(),
            motion_enabled=False,
        )

    real = real_prediction()
    with pytest.raises(ValueError, match="calibrator evidence"):
        render_neural_words(
            source="Alpha beta",
            prediction=real,
            aligned_words=aligned_words("Alpha beta", real),
            reading_signals=(reading_signals(), reading_signals()),
            calibrators={"attention": evidence()["attention"]},
            motion_enabled=False,
        )
