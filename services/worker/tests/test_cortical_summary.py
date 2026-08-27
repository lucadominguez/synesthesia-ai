"""Real TRIBE cortical summary tests."""

from __future__ import annotations

import numpy as np
import pytest
from typing import cast

from synesthesia_worker.cortical_summary import (
    CORTICAL_SUMMARY_VERSION,
    summarize_real_prediction,
)
from synesthesia_worker.tribe.base import TRIBE_CORTICAL_VERTEX_COUNT, TribePrediction
from synesthesia_worker.tribe.real import CudaDeviceEvidence, RealTribePrediction


def real_prediction() -> RealTribePrediction:
    first = np.linspace(-2.0, 2.0, TRIBE_CORTICAL_VERTEX_COUNT, dtype=np.float32)
    second = np.linspace(1.0, 5.0, TRIBE_CORTICAL_VERTEX_COUNT, dtype=np.float32)
    return RealTribePrediction(
        predictions=np.stack([first, second]),
        segments=[
            {"start": 0.0, "stop": 1.0, "word": "one"},
            {"start": 1.0, "stop": 2.0, "word": "two"},
        ],
        source_revision="af58661791a351a448a489042a28f6c37e1c14b7",
        checkpoint_revision="hf:f894e783020944dcd96e5568550afe2aa9743f9f",
        is_real_inference=True,
        events=[{"start": 0.0}, {"start": 1.0}],
        device=CudaDeviceEvidence(
            requested_device="cpu",
            cuda_available=False,
            device_name="cpu",
            total_vram_bytes=0,
        ),
    )


def test_real_prediction_produces_exact_versioned_statistics() -> None:
    prediction = real_prediction()

    summary = summarize_real_prediction(prediction)

    expected = np.column_stack(
        [
            prediction.predictions.mean(axis=1),
            prediction.predictions.std(axis=1),
            *[
                np.quantile(prediction.predictions, quantile, axis=1)
                for quantile in (0.10, 0.25, 0.50, 0.75, 0.90)
            ],
        ]
    )
    assert CORTICAL_SUMMARY_VERSION == "tribe-cortical-summary-0.1.0"
    assert summary.values.shape == (2, 7)
    assert np.array_equal(summary.values, expected)
    assert summary.values.dtype == np.float64
    assert summary.values.flags.writeable is False
    assert summary.prediction_sha256 == prediction.prediction_sha256
    assert summary.summary_sha256.startswith("sha256:")
    assert summarize_real_prediction(prediction).summary_sha256 == summary.summary_sha256


def test_fixture_prediction_cannot_produce_a_summary() -> None:
    fixture = TribePrediction(
        predictions=np.zeros((1, TRIBE_CORTICAL_VERTEX_COUNT), dtype=np.float32),
        segments=[{"start": 0.0, "stop": 1.0, "word": "fixture"}],
        source_revision="fixture:source:v1",
        checkpoint_revision="fixture:checkpoint:v1",
        is_real_inference=False,
    )

    with pytest.raises(ValueError, match="real TRIBE"):
        summarize_real_prediction(cast(RealTribePrediction, fixture))


def test_non_prediction_input_is_rejected() -> None:
    with pytest.raises(TypeError, match="RealTribePrediction"):
        summarize_real_prediction(
            cast(RealTribePrediction, np.zeros((1, 7)))
        )
