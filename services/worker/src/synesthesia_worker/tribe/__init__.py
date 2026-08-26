"""TRIBE prediction contracts and adapters."""

from .base import TRIBE_CORTICAL_VERTEX_COUNT, TribeAdapter, TribePrediction
from .fixture import FixtureTribeAdapter
from .alignment import (
    AlignedSourceWord,
    AlignedWordPrediction,
    AlignmentQualityError,
    AlignmentResult,
    align_events_to_source,
    map_prediction_bins_to_source_words,
)

__all__ = [
    "TRIBE_CORTICAL_VERTEX_COUNT",
    "AlignedSourceWord",
    "AlignedWordPrediction",
    "AlignmentQualityError",
    "AlignmentResult",
    "FixtureTribeAdapter",
    "TribeAdapter",
    "TribePrediction",
    "align_events_to_source",
    "map_prediction_bins_to_source_words",
]
