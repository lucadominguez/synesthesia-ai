"""Deterministic summaries of real TRIBE cortical predictions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .tribe.base import TribePrediction, prediction_array_sha256
from .tribe.real import RealTribePrediction

CORTICAL_SUMMARY_VERSION = "tribe-cortical-summary-0.1.0"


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
