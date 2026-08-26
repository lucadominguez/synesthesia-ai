"""Align mutable ASR comparison tokens back to immutable source offsets.

Only comparison tokens are normalized. Every public source word keeps the exact
half-open Unicode code-point offsets and text slice from the input source.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, overload

import numpy as np

from synesthesia_contracts import TextSpan, segment_text

from .base import TRIBE_CORTICAL_VERTEX_COUNT, TribePrediction

_COMPARABLE_CATEGORIES = frozenset({"L", "N", "M"})
_APOSTROPHES = frozenset({"'", "’"})
_MAX_SIMILAR_TOKEN_DISTANCE = 0.25
_INSERT_DELETE_COST = 1.0
_REJECTED_SUBSTITUTION_COST = 2.1


@dataclass(frozen=True)
class _SourceToken:
    start: int
    end: int
    text: str
    normalized: str


@dataclass(frozen=True)
class TranscriptEvent:
    index: int
    word: str
    normalized: str
    start: float
    stop: float


@dataclass(frozen=True)
class AlignedSourceWord:
    """One exact source token, optionally matched to a transcript event."""

    source_index: int
    start: int
    end: int
    text: str
    event_index: int | None
    event_word: str | None
    event_onset: float | None
    confidence: float


@dataclass(frozen=True)
class AlignmentResult:
    """Full source alignment; sequence operations expose matched words only."""

    source_words: tuple[AlignedSourceWord, ...]
    events: tuple[TranscriptEvent, ...]
    unmatched_event_indices: tuple[int, ...]
    unmatched_ratio: float

    @property
    def matched_words(self) -> tuple[AlignedSourceWord, ...]:
        return tuple(word for word in self.source_words if word.event_index is not None)

    @property
    def unmatched_source_words(self) -> list[str]:
        return [word.text for word in self.source_words if word.event_index is None]

    @property
    def unmatched_event_words(self) -> list[str]:
        return [self.events[index].word for index in self.unmatched_event_indices]

    def __len__(self) -> int:
        return len(self.matched_words)

    def __iter__(self) -> Iterator[AlignedSourceWord]:
        return iter(self.matched_words)

    @overload
    def __getitem__(self, index: int) -> AlignedSourceWord: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[AlignedSourceWord, ...]: ...

    def __getitem__(
        self, index: int | slice
    ) -> AlignedSourceWord | tuple[AlignedSourceWord, ...]:
        return self.matched_words[index]


class AlignmentQualityError(ValueError):
    """Raised when transcript/source mismatch exceeds the configured threshold."""

    def __init__(self, result: AlignmentResult, threshold: float) -> None:
        self.result = result
        self.unmatched_ratio = result.unmatched_ratio
        self.threshold = threshold
        self.unmatched_source_words = result.unmatched_source_words
        self.unmatched_event_words = result.unmatched_event_words
        super().__init__(
            "transcript alignment unmatched ratio "
            f"{result.unmatched_ratio:.4f} exceeds threshold {threshold:.4f}"
        )


PredictionProvenanceFlag = Literal[
    "matched_event", "interpolated_unmatched_source"
]


@dataclass(frozen=True)
class AlignedWordPrediction:
    """Read-only prediction vector attached to one immutable source word."""

    start: int
    end: int
    text: str
    prediction: np.ndarray
    confidence: float
    provenance_flag: PredictionProvenanceFlag
    event_index: int | None
    segment_index: int | None

    def __post_init__(self) -> None:
        if not isinstance(self.prediction, np.ndarray):
            raise TypeError("prediction must be a NumPy ndarray")
        if self.prediction.shape != (TRIBE_CORTICAL_VERTEX_COUNT,):
            raise ValueError("word prediction must have exactly 20,484 values")
        if not np.issubdtype(self.prediction.dtype, np.floating):
            raise TypeError("word prediction must use a floating dtype")
        if not np.isfinite(self.prediction).all():
            raise ValueError("word prediction must contain only finite values")
        owned = np.array(self.prediction, copy=True, order="C")
        owned.setflags(write=False)
        object.__setattr__(self, "prediction", owned)


def align_events_to_source(
    source: str,
    events: Sequence[Mapping[str, object]],
    *,
    max_unmatched_ratio: float = 0.05,
) -> AlignmentResult:
    """Align transcript events to exact source words with weighted DP.

    Minor comparison-token spelling differences use a weighted substitution.
    Source deletions and ASR insertions remain explicitly unmatched. No source
    text is normalized, rewritten, or replaced by transcript text.
    """

    if not isinstance(source, str):
        raise TypeError("source must be a string")
    threshold = _validate_threshold(max_unmatched_ratio)
    source_tokens = _source_tokens(source)
    if not source_tokens:
        raise ValueError("source must contain at least one word")
    event_tokens = _event_tokens(events)
    if not event_tokens:
        raise ValueError("events must contain at least one transcript event")

    operations = _weighted_sequence_alignment(
        source_tokens, event_tokens, max_unmatched_ratio=threshold
    )
    event_for_source: dict[int, tuple[int, float]] = {}
    unmatched_event_indices: list[int] = []
    unmatched_source_indices: list[int] = []

    for operation, source_index, event_index, confidence in operations:
        if operation == "match":
            if source_index is None or event_index is None:
                raise RuntimeError("invalid internal match operation")
            event_for_source[source_index] = (event_index, confidence)
        elif operation == "delete_source":
            if source_index is None:
                raise RuntimeError("invalid internal source deletion")
            unmatched_source_indices.append(source_index)
        elif operation == "insert_event":
            if event_index is None:
                raise RuntimeError("invalid internal event insertion")
            unmatched_event_indices.append(event_index)
        else:
            raise RuntimeError(f"unknown internal alignment operation: {operation}")

    aligned_words: list[AlignedSourceWord] = []
    for source_index, token in enumerate(source_tokens):
        matched = event_for_source.get(source_index)
        if matched is None:
            aligned_words.append(
                AlignedSourceWord(
                    source_index=source_index,
                    start=token.start,
                    end=token.end,
                    text=token.text,
                    event_index=None,
                    event_word=None,
                    event_onset=None,
                    confidence=0.0,
                )
            )
            continue
        event_index, confidence = matched
        event = event_tokens[event_index]
        aligned_words.append(
            AlignedSourceWord(
                source_index=source_index,
                start=token.start,
                end=token.end,
                text=token.text,
                event_index=event.index,
                event_word=event.word,
                event_onset=event.start,
                confidence=confidence,
            )
        )

    error_count = len(unmatched_source_indices) + len(unmatched_event_indices)
    unmatched_ratio = error_count / max(len(source_tokens), len(event_tokens))
    result = AlignmentResult(
        source_words=tuple(aligned_words),
        events=tuple(event_tokens),
        unmatched_event_indices=tuple(sorted(unmatched_event_indices)),
        unmatched_ratio=unmatched_ratio,
    )
    if result.unmatched_ratio > threshold:
        raise AlignmentQualityError(result, threshold)
    return result


def map_prediction_bins_to_source_words(
    alignment: AlignmentResult,
    prediction: TribePrediction,
    *,
    interpolation_confidence_scale: float = 0.5,
) -> tuple[AlignedWordPrediction, ...]:
    """Map event onsets to TR bins and interpolate unmatched source words."""

    if not isinstance(alignment, AlignmentResult):
        raise TypeError("alignment must be an AlignmentResult")
    if not isinstance(prediction, TribePrediction):
        raise TypeError("prediction must be a TribePrediction")
    if isinstance(interpolation_confidence_scale, bool) or not isinstance(
        interpolation_confidence_scale, (int, float)
    ):
        raise TypeError("interpolation_confidence_scale must be numeric")
    scale = float(interpolation_confidence_scale)
    if not math.isfinite(scale) or not 0.0 <= scale <= 1.0:
        raise ValueError("interpolation_confidence_scale must be between 0 and 1")

    directly_mapped: dict[int, tuple[np.ndarray, int, float, int]] = {}
    for word in alignment.source_words:
        if word.event_index is None or word.event_onset is None:
            continue
        segment_index = _segment_index_for_onset(
            word.event_onset, prediction.segments
        )
        directly_mapped[word.source_index] = (
            prediction.predictions[segment_index],
            segment_index,
            word.confidence,
            word.event_index,
        )

    if not directly_mapped:
        raise ValueError("cannot interpolate source words without a matched event")

    output: list[AlignedWordPrediction] = []
    for word in alignment.source_words:
        direct = directly_mapped.get(word.source_index)
        if direct is not None:
            vector, segment_index, confidence, event_index = direct
            output.append(
                AlignedWordPrediction(
                    start=word.start,
                    end=word.end,
                    text=word.text,
                    prediction=vector,
                    confidence=confidence,
                    provenance_flag="matched_event",
                    event_index=event_index,
                    segment_index=segment_index,
                )
            )
            continue

        previous_index = max(
            (index for index in directly_mapped if index < word.source_index),
            default=None,
        )
        next_index = min(
            (index for index in directly_mapped if index > word.source_index),
            default=None,
        )
        neighbors = [
            directly_mapped[index]
            for index in (previous_index, next_index)
            if index is not None
        ]
        if not neighbors:
            raise ValueError("cannot interpolate source word without adjacent bins")
        if len(neighbors) == 2:
            vector = (neighbors[0][0] + neighbors[1][0]) / np.float32(2.0)
        else:
            vector = neighbors[0][0]
        confidence = min(neighbor[2] for neighbor in neighbors) * scale
        output.append(
            AlignedWordPrediction(
                start=word.start,
                end=word.end,
                text=word.text,
                prediction=vector,
                confidence=confidence,
                provenance_flag="interpolated_unmatched_source",
                event_index=None,
                segment_index=None,
            )
        )
    return tuple(output)


def _source_tokens(source: str) -> list[_SourceToken]:
    spans = segment_text(source)
    tokens: list[_SourceToken] = []
    index = 0
    while index < len(spans):
        span = spans[index]
        if span.kind != "word":
            index += 1
            continue
        start = span.start
        end = span.end
        index += 1
        while index + 1 < len(spans):
            punctuation = spans[index]
            next_word = spans[index + 1]
            if not _is_apostrophe_bridge(punctuation, next_word):
                break
            end = next_word.end
            index += 2
        text = source[start:end]
        normalized = _normalize_comparison_token(text)
        if normalized:
            tokens.append(
                _SourceToken(
                    start=start,
                    end=end,
                    text=text,
                    normalized=normalized,
                )
            )
    return tokens


def _is_apostrophe_bridge(punctuation: TextSpan, next_word: TextSpan) -> bool:
    return (
        punctuation.kind == "punctuation"
        and bool(punctuation.text)
        and set(punctuation.text).issubset(_APOSTROPHES)
        and next_word.kind == "word"
    )


def _normalize_comparison_token(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return "".join(
        character
        for character in normalized
        if character == "_"
        or unicodedata.category(character)[:1] in _COMPARABLE_CATEGORIES
    )


def _event_tokens(
    events: Sequence[Mapping[str, object]],
) -> list[TranscriptEvent]:
    if isinstance(events, (str, bytes, bytearray)) or not isinstance(events, Sequence):
        raise TypeError("events must be a sequence of mappings")
    output: list[TranscriptEvent] = []
    previous_start = -math.inf
    for index, raw in enumerate(events):
        if not isinstance(raw, Mapping):
            raise TypeError(f"event {index} must be a mapping")
        word = raw.get("word")
        if not isinstance(word, str) or not word.strip():
            raise ValueError(f"event {index} must have a non-empty string word")
        normalized = _normalize_comparison_token(word)
        if not normalized:
            raise ValueError(f"event {index} word has no comparable characters")
        start = _finite_event_time(raw.get("start"), index, "start")
        stop = _finite_event_time(raw.get("stop"), index, "stop")
        if start < 0:
            raise ValueError(f"event {index} start must be non-negative")
        if stop <= start:
            raise ValueError(f"event {index} stop must be greater than start")
        if start < previous_start:
            raise ValueError("events must be ordered by start time")
        output.append(
            TranscriptEvent(
                index=index,
                word=word,
                normalized=normalized,
                start=start,
                stop=stop,
            )
        )
        previous_start = start
    return output


def _finite_event_time(value: object, index: int, field: str) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"event {index} must have a finite numeric {field}")
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"event {index} must have a finite numeric {field}")
    return converted


def _validate_threshold(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("max_unmatched_ratio must be numeric")
    converted = float(value)
    if not math.isfinite(converted) or not 0.0 <= converted <= 1.0:
        raise ValueError("max_unmatched_ratio must be between 0 and 1")
    return converted


AlignmentOperation = tuple[
    Literal["match", "delete_source", "insert_event"],
    int | None,
    int | None,
    float,
]


def _weighted_sequence_alignment(
    source: Sequence[_SourceToken],
    events: Sequence[TranscriptEvent],
    *,
    max_unmatched_ratio: float,
) -> list[AlignmentOperation]:
    rows = len(source) + 1
    columns = len(events) + 1
    maximum_length = max(len(source), len(events))
    band_width = max(
        abs(len(source) - len(events)),
        math.ceil(maximum_length * max_unmatched_ratio),
    ) + 2
    costs: list[dict[int, float]] = [dict() for _ in range(rows)]
    back: list[dict[int, str]] = [dict() for _ in range(rows)]
    costs[0][0] = 0.0
    for source_index in range(1, min(rows, band_width + 1)):
        costs[source_index][0] = source_index * _INSERT_DELETE_COST
        back[source_index][0] = "delete_source"
    for event_index in range(1, min(columns, band_width + 1)):
        costs[0][event_index] = event_index * _INSERT_DELETE_COST
        back[0][event_index] = "insert_event"

    for source_index in range(1, rows):
        minimum_event_index = max(1, source_index - band_width)
        maximum_event_index = min(len(events), source_index + band_width)
        for event_index in range(minimum_event_index, maximum_event_index + 1):
            similarity = _token_similarity(
                source[source_index - 1].normalized,
                events[event_index - 1].normalized,
            )
            if similarity == 1.0:
                substitution_cost = 0.0
                substitution_priority = 0
            elif 1.0 - similarity <= _MAX_SIMILAR_TOKEN_DISTANCE:
                substitution_cost = 0.5 + (1.0 - similarity)
                substitution_priority = 1
            else:
                substitution_cost = _REJECTED_SUBSTITUTION_COST
                substitution_priority = 4
            candidates = [
                (
                    costs[source_index - 1].get(event_index - 1, math.inf)
                    + substitution_cost,
                    substitution_priority,
                    "match",
                ),
                (
                    costs[source_index - 1].get(event_index, math.inf)
                    + _INSERT_DELETE_COST,
                    2,
                    "delete_source",
                ),
                (
                    costs[source_index].get(event_index - 1, math.inf)
                    + _INSERT_DELETE_COST,
                    3,
                    "insert_event",
                ),
            ]
            best_cost, _, operation = min(candidates, key=lambda item: (item[0], item[1]))
            if math.isfinite(best_cost):
                costs[source_index][event_index] = best_cost
                back[source_index][event_index] = operation

    operations: list[AlignmentOperation] = []
    source_index = len(source)
    event_index = len(events)
    while source_index > 0 or event_index > 0:
        operation = back[source_index].get(event_index)
        if operation == "match":
            similarity = _token_similarity(
                source[source_index - 1].normalized,
                events[event_index - 1].normalized,
            )
            operations.append(
                ("match", source_index - 1, event_index - 1, similarity)
            )
            source_index -= 1
            event_index -= 1
        elif operation == "delete_source":
            operations.append(("delete_source", source_index - 1, None, 0.0))
            source_index -= 1
        elif operation == "insert_event":
            operations.append(("insert_event", None, event_index - 1, 0.0))
            event_index -= 1
        else:
            raise RuntimeError("alignment backtrace is incomplete")
    operations.reverse()
    return operations


def _token_similarity(left: str, right: str) -> float:
    if left == right:
        return 1.0
    distance = _levenshtein_distance(left, right)
    return 1.0 - distance / max(len(left), len(right), 1)


def _levenshtein_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for left_index, left_character in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_character in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1]
                    + (left_character != right_character),
                )
            )
        previous = current
    return previous[-1]


def _segment_index_for_onset(
    onset: float, segments: Sequence[Mapping[str, object]]
) -> int:
    matching_indices: list[int] = []
    for index, segment in enumerate(segments):
        start_value = segment.get("start")
        stop_value = segment.get("stop")
        if isinstance(start_value, bool) or not isinstance(
            start_value, (int, float, np.integer, np.floating)
        ):
            raise RuntimeError("validated prediction segment has invalid start")
        if isinstance(stop_value, bool) or not isinstance(
            stop_value, (int, float, np.integer, np.floating)
        ):
            raise RuntimeError("validated prediction segment has invalid stop")
        start = float(start_value)
        stop = float(stop_value)
        if start <= onset < stop:
            matching_indices.append(index)
    if len(matching_indices) == 1:
        return matching_indices[0]
    if len(matching_indices) > 1:
        raise ValueError(
            f"multiple prediction segments cover event onset {onset}"
        )
    raise ValueError(f"no prediction segment covers event onset {onset}")


__all__ = [
    "AlignedSourceWord",
    "AlignedWordPrediction",
    "AlignmentQualityError",
    "AlignmentResult",
    "TranscriptEvent",
    "align_events_to_source",
    "map_prediction_bins_to_source_words",
]
