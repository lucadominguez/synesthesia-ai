"""Fail-closed contract shared by fixture and real TRIBE adapters."""

from __future__ import annotations

import hashlib
import io
import math
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

TRIBE_CORTICAL_VERTEX_COUNT = 20_484
_FIXTURE_MARKER = "fixture"
_REAL_MODEL_NAME = "facebook/tribev2"


@dataclass(frozen=True)
class TribePrediction:
    """Validated TRIBE-shaped output with explicit inference provenance.

    Arrays are copied into contract-owned memory and frozen. This prevents a
    caller from mutating a validated prediction through its original ndarray.
    Fixture outputs can never be relabelled as real inference.
    """

    predictions: np.ndarray
    segments: list[dict[str, object]]
    source_revision: str
    checkpoint_revision: str
    is_real_inference: bool
    prediction_sha256: str = field(init=False)

    def __post_init__(self) -> None:
        predictions = self._validated_predictions(self.predictions)
        segments = self._validated_segments(self.segments, predictions.shape[0])
        source_revision = self._validated_revision(
            "source_revision", self.source_revision
        )
        checkpoint_revision = self._validated_revision(
            "checkpoint_revision", self.checkpoint_revision
        )
        if type(self.is_real_inference) is not bool:
            raise TypeError("is_real_inference must be a boolean")

        source_lower = source_revision.lower()
        checkpoint_lower = checkpoint_revision.lower()
        source_is_fixture = _FIXTURE_MARKER in source_lower
        checkpoint_is_fixture = _FIXTURE_MARKER in checkpoint_lower
        names_real_model = (
            _REAL_MODEL_NAME in source_lower or _REAL_MODEL_NAME in checkpoint_lower
        )

        if names_real_model and (source_is_fixture or checkpoint_is_fixture):
            raise ValueError("fixture revisions must not name facebook/tribev2")
        if self.is_real_inference and (source_is_fixture or checkpoint_is_fixture):
            raise ValueError("fixture provenance cannot be marked as real inference")
        if not self.is_real_inference and not (
            source_is_fixture and checkpoint_is_fixture
        ):
            raise ValueError(
                "non-real predictions require explicit fixture revisions"
            )

        object.__setattr__(self, "predictions", predictions)
        object.__setattr__(self, "segments", segments)
        object.__setattr__(self, "source_revision", source_revision)
        object.__setattr__(self, "checkpoint_revision", checkpoint_revision)
        object.__setattr__(
            self, "prediction_sha256", prediction_array_sha256(predictions)
        )

    @staticmethod
    def _validated_predictions(value: object) -> np.ndarray:
        if not isinstance(value, np.ndarray):
            raise TypeError("predictions must be a NumPy ndarray")
        if value.ndim != 2:
            raise ValueError("predictions must be two-dimensional")
        if value.shape[0] < 1:
            raise ValueError("predictions must contain at least one row")
        if value.shape[1] != TRIBE_CORTICAL_VERTEX_COUNT:
            raise ValueError("predictions must have exactly 20,484 columns")
        if not np.issubdtype(value.dtype, np.floating):
            raise TypeError("predictions must use a floating dtype")
        if not np.isfinite(value).all():
            raise ValueError("predictions must contain only finite values")

        owned = np.array(value, copy=True, order="C")
        owned.setflags(write=False)
        return owned

    @staticmethod
    def _validated_segments(
        value: object, prediction_rows: int
    ) -> list[dict[str, object]]:
        if not isinstance(value, list):
            raise TypeError("segments must be a list")
        if len(value) != prediction_rows:
            raise ValueError("segments must contain one segment per prediction row")

        validated: list[dict[str, object]] = []
        previous_start = -math.inf
        for index, segment in enumerate(value):
            if not isinstance(segment, dict):
                raise TypeError(f"segment {index} must be a dictionary")
            start = TribePrediction._finite_time(segment.get("start"), index, "start")
            stop = TribePrediction._finite_time(segment.get("stop"), index, "stop")
            if start < 0:
                raise ValueError(f"segment {index} start must be non-negative")
            if stop <= start:
                raise ValueError(
                    f"segment {index} stop must be greater than start"
                )
            if start < previous_start:
                raise ValueError("segments must be ordered by start time")
            word = segment.get("word")
            if not isinstance(word, str) or not word.strip():
                raise ValueError(f"segment {index} must have a non-empty string word")
            validated.append(dict(segment))
            previous_start = start
        return validated

    @staticmethod
    def _finite_time(value: object, index: int, field: str) -> float:
        if isinstance(value, bool) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise TypeError(f"segment {index} must have a finite numeric {field}")
        converted = float(value)
        if not math.isfinite(converted):
            raise ValueError(f"segment {index} must have a finite numeric {field}")
        return converted

    @staticmethod
    def _validated_revision(field: str, value: object) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be a non-empty string")
        return value.strip()


@runtime_checkable
class TribeAdapter(Protocol):
    """Prediction boundary implemented by fixture and real adapters."""

    def predict(self, text: str) -> TribePrediction:
        """Predict TRIBE-shaped activity for exactly ``text``."""
        ...


def prediction_array_npy_bytes(predictions: np.ndarray) -> bytes:
    """Return deterministic, pickle-free ``.npy`` bytes for a prediction array."""

    buffer = io.BytesIO()
    np.save(buffer, predictions, allow_pickle=False)
    return buffer.getvalue()


def prediction_array_sha256(predictions: np.ndarray) -> str:
    """Hash canonical ``.npy`` bytes so dtype and shape are provenance-bound."""

    digest = hashlib.sha256(prediction_array_npy_bytes(predictions)).hexdigest()
    return f"sha256:{digest}"


__all__ = [
    "TRIBE_CORTICAL_VERTEX_COUNT",
    "TribeAdapter",
    "TribePrediction",
    "prediction_array_npy_bytes",
    "prediction_array_sha256",
]
