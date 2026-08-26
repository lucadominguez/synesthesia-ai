"""TRIBE prediction contracts and adapters."""

from .base import (
    TRIBE_CORTICAL_VERTEX_COUNT,
    TribeAdapter,
    TribePrediction,
    prediction_array_npy_bytes,
    prediction_array_sha256,
)
from .fixture import FixtureTribeAdapter
from .real import (
    MINIMUM_CUDA_VRAM_BYTES,
    TRIBE_CHECKPOINT_REVISION,
    TRIBE_MODEL_ID,
    TRIBE_SOURCE_REVISION,
    CudaDeviceEvidence,
    RealTribeAdapter,
    RealTribePrediction,
)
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
    "CudaDeviceEvidence",
    "FixtureTribeAdapter",
    "MINIMUM_CUDA_VRAM_BYTES",
    "RealTribeAdapter",
    "RealTribePrediction",
    "TRIBE_CHECKPOINT_REVISION",
    "TRIBE_MODEL_ID",
    "TRIBE_SOURCE_REVISION",
    "TribeAdapter",
    "TribePrediction",
    "align_events_to_source",
    "map_prediction_bins_to_source_words",
    "prediction_array_npy_bytes",
    "prediction_array_sha256",
]
