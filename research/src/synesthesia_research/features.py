"""Runtime-available text and TRIBE basis features."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

TRIBE_COMPONENT_COUNT = 7
TEXT_FEATURE_COLUMNS = (
    "text_length",
    "letter_ratio",
    "uppercase_ratio",
    "digit_ratio",
    "punctuation_ratio",
)
TRIBE_FEATURE_COLUMNS = tuple(
    f"tribe_{index}" for index in range(TRIBE_COMPONENT_COUNT)
)
RUNTIME_FEATURE_COLUMNS = TEXT_FEATURE_COLUMNS + TRIBE_FEATURE_COLUMNS


def extract_text_features(texts: Sequence[str]) -> pd.DataFrame:
    if not texts or any(not isinstance(text, str) or not text for text in texts):
        raise ValueError("texts must contain non-empty strings")
    rows: list[dict[str, float | int]] = []
    for text in texts:
        length = len(text)
        row: dict[str, float | int] = {
            "text_length": length,
            "letter_ratio": sum(char.isalpha() for char in text) / length,
            "uppercase_ratio": sum(char.isupper() for char in text) / length,
            "digit_ratio": sum(char.isdigit() for char in text) / length,
            "punctuation_ratio": sum(
                not char.isalnum() and not char.isspace() for char in text
            )
            / length,
        }
        rows.append(row)
    return pd.DataFrame(rows, columns=list(TEXT_FEATURE_COLUMNS))


def combine_runtime_features(
    text_features: pd.DataFrame, tribe_components: np.ndarray
) -> pd.DataFrame:
    if list(text_features.columns) != list(TEXT_FEATURE_COLUMNS):
        raise ValueError("text feature columns do not match the versioned schema")
    components = np.asarray(tribe_components, dtype=np.float64)
    if components.shape != (len(text_features), TRIBE_COMPONENT_COUNT):
        raise ValueError("TRIBE components must have shape (rows, 7)")
    if not np.isfinite(components).all():
        raise ValueError("TRIBE components must be finite")
    tribe_frame = pd.DataFrame(components, columns=list(TRIBE_FEATURE_COLUMNS))
    return pd.concat([text_features.reset_index(drop=True), tribe_frame], axis=1)


def extract_runtime_features(
    texts: Sequence[str], tribe_components: np.ndarray
) -> pd.DataFrame:
    return combine_runtime_features(extract_text_features(texts), tribe_components)


__all__ = [
    "RUNTIME_FEATURE_COLUMNS",
    "TEXT_FEATURE_COLUMNS",
    "TRIBE_COMPONENT_COUNT",
    "TRIBE_FEATURE_COLUMNS",
    "combine_runtime_features",
    "extract_runtime_features",
    "extract_text_features",
]
