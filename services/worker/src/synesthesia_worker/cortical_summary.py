"""Deterministic summaries of real TRIBE cortical predictions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .tribe.base import TribePrediction, prediction_array_sha256
from .tribe.real import RealTribePrediction

CORTICAL_SUMMARY_VERSION = "tribe-cortical-summary-0.1.0"
SPATIAL_FINGERPRINT_VERSION = "tribe-spatial-dct-0.2.0"


def spatial_fingerprint(vector: np.ndarray) -> np.ndarray:
    """Seven fixed cosine projections of ordered cortical vertices.

    Unlike histogram statistics, these retain vertex location. This is a
    mathematical visualization basis, NOT anatomical ROI labels or fitted PCA.
    No word hashes, randomness or document-dependent fitting. Gain lives in the
    versioned display policy; values here retain model response units.
    """
    values = np.asarray(vector, dtype=np.float64)
    if values.shape != (20484,) or not np.isfinite(values).all():
        raise ValueError("spatial fingerprint requires 20,484 finite cortical values")
    indices = np.arange(values.size, dtype=np.float64) + 0.5
    basis = np.cos(np.pi * np.arange(1, 8)[:, None] * indices / values.size)
    result = (2.0 / values.size) * (basis @ values)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class CorticalSummary:
    values: np.ndarray
    prediction_sha256: str
    summary_sha256: str
    version: str = CORTICAL_SUMMARY_VERSION


def summarize_real_prediction(prediction: RealTribePrediction) -> CorticalSummary:
    if not isinstance(prediction, TribePrediction):
        raise TypeError("prediction must be a RealTribePrediction")
    if not isinstance(prediction, RealTribePrediction) or not prediction.is_real_inference:
        raise ValueError("cortical summaries require real TRIBE inference")

    values = prediction.predictions
    summary = np.column_stack(
        [
            values.mean(axis=1),
            values.std(axis=1),
            *[
                np.quantile(values, quantile, axis=1)
                for quantile in (0.10, 0.25, 0.50, 0.75, 0.90)
            ],
        ]
    ).astype(np.float64, copy=False)
    if summary.shape != (values.shape[0], 7) or not np.isfinite(summary).all():
        raise ValueError("cortical summary is malformed or nonfinite")
    owned = np.array(summary, dtype=np.float64, copy=True, order="C")
    owned.setflags(write=False)
    return CorticalSummary(
        values=owned,
        prediction_sha256=prediction.prediction_sha256,
        summary_sha256=prediction_array_sha256(owned),
    )


__all__ = [
    "CORTICAL_SUMMARY_VERSION",
    "CorticalSummary",
    "summarize_real_prediction",
]
