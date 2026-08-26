"""Explicit synthetic TRIBE fixture adapter for CPU tests."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import cast

import numpy as np

from .base import TribePrediction

_METADATA_FILENAME = "frankenstein_events.json"
_PREDICTIONS_FILENAME = "frankenstein_predictions.npy"


class FixtureTribeAdapter:
    """Load one recorded synthetic fixture without claiming neural inference."""

    def __init__(self, fixture_root: str | Path | None = None) -> None:
        default_root = Path(__file__).resolve().parents[3] / "tests" / "fixtures"
        self._fixture_root = (
            Path(fixture_root).expanduser().resolve()
            if fixture_root is not None
            else default_root
        )

    def predict(self, text: str) -> TribePrediction:
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        metadata = self._load_metadata()
        source_text = metadata.get("source_text")
        if not isinstance(source_text, str) or not source_text:
            raise ValueError("fixture metadata must contain non-empty source_text")
        if text != source_text:
            raise ValueError("text must equal the exact recorded source text")

        predictions = self._load_predictions()
        segments = metadata.get("segments")
        if not isinstance(segments, list):
            raise ValueError("fixture metadata must contain a segments list")

        source_revision = metadata.get("source_revision")
        checkpoint_revision = metadata.get("checkpoint_revision")
        if not isinstance(source_revision, str):
            raise ValueError("fixture metadata must contain source_revision")
        if not isinstance(checkpoint_revision, str):
            raise ValueError("fixture metadata must contain checkpoint_revision")
        if metadata.get("is_real_inference") is not False:
            raise ValueError("fixture metadata must declare is_real_inference false")

        return TribePrediction(
            predictions=predictions,
            segments=copy.deepcopy(cast(list[dict[str, object]], segments)),
            source_revision=source_revision,
            checkpoint_revision=checkpoint_revision,
            is_real_inference=False,
        )

    def _load_metadata(self) -> dict[str, object]:
        path = self._fixture_root / _METADATA_FILENAME
        if not path.is_file():
            raise FileNotFoundError(f"fixture metadata not found: {path}")
        try:
            parsed = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"fixture metadata is not valid JSON: {path}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("fixture metadata root must be a JSON object")
        return parsed

    def _load_predictions(self) -> np.ndarray:
        path = self._fixture_root / _PREDICTIONS_FILENAME
        if not path.is_file():
            raise FileNotFoundError(f"fixture predictions not found: {path}")
        try:
            return np.load(path, allow_pickle=False)
        except (OSError, ValueError, EOFError) as exc:
            raise ValueError(
                f"fixture predictions are not a valid NumPy array: {path}"
            ) from exc


__all__ = ["FixtureTribeAdapter"]
