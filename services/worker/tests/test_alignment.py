"""Exact source-to-TRIBE transcript alignment and prediction-bin mapping tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from synesthesia_worker.tribe.alignment import (
    AlignmentQualityError,
    AlignmentResult,
    align_events_to_source,
    map_prediction_bins_to_source_words,
)
from synesthesia_worker.tribe.base import (
    TRIBE_CORTICAL_VERTEX_COUNT,
    TribePrediction,
)


VARIANTS_PATH = Path(__file__).parent / "fixtures" / "tribe_transcript_variants.json"


def word_event(word: object, start: object, stop: object | None = None) -> dict[str, object]:
    if stop is None and isinstance(start, (int, float)):
        stop = float(start) + 0.2
    return {"word": word, "start": start, "stop": stop}


def fixture_prediction(rows: int) -> TribePrediction:
    predictions = np.stack(
        [
            np.full(TRIBE_CORTICAL_VERTEX_COUNT, float(index), dtype=np.float32)
            for index in range(rows)
        ]
    )
    segments = [
        {
            "word": f"bin-{index}",
            "start": float(index),
            "stop": float(index + 1),
        }
        for index in range(rows)
    ]
    return TribePrediction(
        predictions=predictions,
        segments=segments,
        source_revision="fixture:source:alignment-v1",
        checkpoint_revision="fixture:checkpoint:alignment-v1",
        is_real_inference=False,
    )


def test_alignment_keeps_original_offsets_when_asr_drops_word() -> None:
    source = "the dull yellow eye opened"
    events = [
        word_event("the", 0.0),
        word_event("yellow", 0.5),
        word_event("eye", 1.0),
        word_event("opened", 1.5),
    ]

    aligned = align_events_to_source(source, events, max_unmatched_ratio=0.25)

    assert source[aligned[1].start : aligned[1].end] == "yellow"
    assert aligned.unmatched_source_words == ["dull"]
    assert aligned.unmatched_event_words == []
    assert aligned[1].event_index == 1


def test_alignment_normalizes_only_comparison_tokens() -> None:
    source = "“I don’t know,” she said."
    events = [
        word_event("I", 0.0),
        word_event("dont", 0.3),
        word_event("know", 0.7),
        word_event("she", 1.1),
        word_event("said", 1.4),
    ]

    result = align_events_to_source(source, events)

    assert [word.text for word in result.source_words] == [
        "I",
        "don’t",
        "know",
        "she",
        "said",
    ]
    assert [source[word.start : word.end] for word in result.source_words] == [
        "I",
        "don’t",
        "know",
        "she",
        "said",
    ]
    assert result.unmatched_source_words == []
    assert result.unmatched_event_words == []


def test_repeated_words_align_to_distinct_source_offsets() -> None:
    source = "go go now go"
    result = align_events_to_source(
        source,
        [
            word_event("go", 0.0),
            word_event("go", 0.3),
            word_event("now", 0.6),
            word_event("go", 0.9),
        ],
    )

    assert [word.text for word in result] == ["go", "go", "now", "go"]
    assert [word.start for word in result] == [0, 3, 6, 10]
    assert [word.event_index for word in result] == [0, 1, 2, 3]


def test_minor_asr_spelling_variant_uses_weighted_substitution() -> None:
    result = align_events_to_source(
        "the colour changed",
        [word_event("the", 0.0), word_event("color", 0.3), word_event("changed", 0.7)],
    )

    assert result.unmatched_source_words == []
    assert result[1].text == "colour"
    assert 0.0 < result[1].confidence < 1.0


def test_distant_short_tokens_are_not_fuzzy_matched() -> None:
    with pytest.raises(AlignmentQualityError) as caught:
        align_events_to_source("cat", [word_event("bat", 0.0)])

    assert caught.value.unmatched_source_words == ["cat"]
    assert caught.value.unmatched_event_words == ["bat"]


def test_recorded_transcript_variants_stay_under_default_threshold() -> None:
    variants = json.loads(VARIANTS_PATH.read_text(encoding="utf-8"))
    expected_source_unmatched = {"one_missing_source_word": ["dull"]}
    expected_event_unmatched = {"one_inserted_asr_word": ["uh"]}

    for variant in variants:
        result = align_events_to_source(variant["source"], variant["events"])
        assert result.unmatched_ratio <= 0.05, variant["name"]
        assert result.unmatched_source_words == expected_source_unmatched.get(
            variant["name"], []
        )
        assert result.unmatched_event_words == expected_event_unmatched.get(
            variant["name"], []
        )
        for word in result.source_words:
            assert variant["source"][word.start : word.end] == word.text


def test_alignment_raises_typed_failure_above_threshold() -> None:
    source = "one two three four five six"
    events = [word_event("one", 0.0), word_event("unrelated", 0.3)]

    with pytest.raises(AlignmentQualityError) as caught:
        align_events_to_source(source, events)

    assert caught.value.unmatched_ratio > caught.value.threshold == 0.05
    assert caught.value.unmatched_source_words
    assert caught.value.unmatched_event_words == ["unrelated"]


def test_alignment_result_indexes_only_matched_words() -> None:
    result = align_events_to_source(
        "alpha missing omega",
        [word_event("alpha", 0.0), word_event("omega", 0.5)],
        max_unmatched_ratio=0.5,
    )

    assert isinstance(result, AlignmentResult)
    assert len(result) == 2
    assert [word.text for word in result] == ["alpha", "omega"]
    assert [word.text for word in result.source_words] == ["alpha", "missing", "omega"]


@pytest.mark.parametrize(
    "source,events,match",
    [
        ("", [], "source must contain at least one word"),
        ("...", [], "source must contain at least one word"),
        (cast(str, 1), [], "source must be a string"),
        ("word", [], "at least one transcript event"),
        ("word", cast(list[dict[str, object]], "bad"), "events must be a sequence"),
    ],
)
def test_alignment_rejects_invalid_envelopes(
    source: str, events: list[dict[str, object]], match: str
) -> None:
    with pytest.raises((TypeError, ValueError), match=match):
        align_events_to_source(source, events)


@pytest.mark.parametrize(
    "event,match",
    [
        (word_event("", 0.0), "non-empty string word"),
        (word_event(1, 0.0), "non-empty string word"),
        (word_event("word", "0"), "finite numeric start"),
        (word_event("word", True), "finite numeric start"),
        (word_event("word", np.nan), "finite numeric start"),
        (word_event("word", -0.1, 0.1), "start must be non-negative"),
        (word_event("word", 0.2, 0.2), "stop must be greater"),
        (word_event("word", 0.2, np.inf), "finite numeric stop"),
    ],
)
def test_alignment_rejects_malformed_events(
    event: dict[str, object], match: str
) -> None:
    with pytest.raises((TypeError, ValueError), match=match):
        align_events_to_source("word", [event], max_unmatched_ratio=1.0)


@pytest.mark.parametrize("threshold", [-0.1, 1.1, np.nan, True])
def test_alignment_rejects_invalid_threshold(threshold: object) -> None:
    with pytest.raises((TypeError, ValueError), match="max_unmatched_ratio"):
        align_events_to_source(
            "word",
            [word_event("word", 0.0)],
            max_unmatched_ratio=cast(float, threshold),
        )


def test_prediction_bins_map_by_event_onset() -> None:
    source = "alpha beta gamma"
    alignment = align_events_to_source(
        source,
        [word_event("alpha", 0.2), word_event("beta", 1.2), word_event("gamma", 2.2)],
    )

    mapped = map_prediction_bins_to_source_words(alignment, fixture_prediction(3))

    assert [float(item.prediction[0]) for item in mapped] == [0.0, 1.0, 2.0]
    assert [item.segment_index for item in mapped] == [0, 1, 2]
    assert [item.provenance_flag for item in mapped] == ["matched_event"] * 3
    assert [source[item.start : item.end] for item in mapped] == [
        "alpha",
        "beta",
        "gamma",
    ]
    assert all(item.prediction.flags.writeable is False for item in mapped)


def test_unmatched_source_word_interpolates_adjacent_bins() -> None:
    source = "alpha missing gamma"
    alignment = align_events_to_source(
        source,
        [word_event("alpha", 0.2), word_event("gamma", 1.2)],
        max_unmatched_ratio=0.5,
    )

    mapped = map_prediction_bins_to_source_words(alignment, fixture_prediction(2))

    assert float(mapped[0].prediction[0]) == 0.0
    assert float(mapped[1].prediction[0]) == pytest.approx(0.5)
    assert float(mapped[2].prediction[0]) == 1.0
    assert mapped[1].event_index is None
    assert mapped[1].segment_index is None
    assert mapped[1].confidence == pytest.approx(0.5)
    assert mapped[1].provenance_flag == "interpolated_unmatched_source"


def test_edge_unmatched_word_uses_nearest_bin_with_reduced_confidence() -> None:
    alignment = align_events_to_source(
        "missing alpha beta",
        [word_event("alpha", 0.2), word_event("beta", 1.2)],
        max_unmatched_ratio=0.5,
    )

    mapped = map_prediction_bins_to_source_words(alignment, fixture_prediction(2))

    assert float(mapped[0].prediction[0]) == 0.0
    assert mapped[0].confidence == pytest.approx(0.5)
    assert mapped[0].provenance_flag == "interpolated_unmatched_source"


def test_mapping_rejects_event_onset_outside_prediction_segments() -> None:
    alignment = align_events_to_source("word", [word_event("word", 5.0)])

    with pytest.raises(ValueError, match="no prediction segment covers event onset"):
        map_prediction_bins_to_source_words(alignment, fixture_prediction(1))


def test_mapping_rejects_event_onset_covered_by_overlapping_segments() -> None:
    alignment = align_events_to_source("word", [word_event("word", 1.5, 1.7)])
    prediction = TribePrediction(
        predictions=np.zeros((2, TRIBE_CORTICAL_VERTEX_COUNT), dtype=np.float32),
        segments=[
            {"word": "first", "start": 0.0, "stop": 2.0},
            {"word": "second", "start": 1.0, "stop": 3.0},
        ],
        source_revision="fixture:source:overlap-v1",
        checkpoint_revision="fixture:checkpoint:overlap-v1",
        is_real_inference=False,
    )

    with pytest.raises(ValueError, match="multiple prediction segments cover event onset"):
        map_prediction_bins_to_source_words(alignment, prediction)


def test_mapped_predictions_do_not_alias_contract_matrix() -> None:
    alignment = align_events_to_source("word", [word_event("word", 0.2)])
    prediction = fixture_prediction(1)
    mapped = map_prediction_bins_to_source_words(alignment, prediction)

    assert mapped[0].prediction is not prediction.predictions[0]
    with pytest.raises(ValueError, match="read-only"):
        mapped[0].prediction[0] = 4.0
