"""Contract tests for the explicit, non-neural TRIBE prediction fixture."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import cast

import pytest

from synesthesia_worker.tribe.base import (
    TRIBE_CORTICAL_VERTEX_COUNT,
    TribeAdapter,
    TribePrediction,
)
from synesthesia_worker.tribe.fixture import FixtureTribeAdapter

import numpy as np


FIXTURE_ROOT = Path(__file__).parent / "fixtures"
FIXTURE_TEXT = "It was on a dreary night"
FIXTURE_WORDS = ["It", "was", "on", "a", "dreary", "night"]


def prediction_matrix(rows: int = 6, columns: int = TRIBE_CORTICAL_VERTEX_COUNT) -> np.ndarray:
    return np.arange(rows * columns, dtype=np.float32).reshape(rows, columns)


def valid_segments() -> list[dict[str, object]]:
    return [
        {"start": float(index) * 0.4, "stop": float(index + 1) * 0.4, "word": word}
        for index, word in enumerate(FIXTURE_WORDS)
    ]


def make_prediction(**overrides: object) -> TribePrediction:
    values: dict[str, object] = {
        "predictions": prediction_matrix(),
        "segments": valid_segments(),
        "source_revision": "fixture:source:frankenstein-v1",
        "checkpoint_revision": "fixture:checkpoint:tribe-contract-v1",
        "is_real_inference": False,
    }
    values.update(overrides)
    return TribePrediction(
        predictions=cast(np.ndarray, values["predictions"]),
        segments=cast(list[dict[str, object]], values["segments"]),
        source_revision=cast(str, values["source_revision"]),
        checkpoint_revision=cast(str, values["checkpoint_revision"]),
        is_real_inference=cast(bool, values["is_real_inference"]),
    )


def write_metadata(root: Path, **overrides: object) -> dict[str, object]:
    root.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, object] = {
        "fixture_format_version": 1,
        "source_text": FIXTURE_TEXT,
        "source_revision": "fixture:source:frankenstein-v1",
        "checkpoint_revision": "fixture:checkpoint:tribe-contract-v1",
        "is_real_inference": False,
        "generation": {
            "kind": "synthetic_fixture",
            "method": "deterministic test helper",
        },
        "segments": valid_segments(),
    }
    metadata.update(overrides)
    (root / "frankenstein_events.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )
    return metadata


def test_fixture_is_explicitly_non_neural() -> None:
    result = FixtureTribeAdapter(FIXTURE_ROOT).predict(FIXTURE_TEXT)

    assert result.is_real_inference is False
    assert result.predictions.shape == (6, TRIBE_CORTICAL_VERTEX_COUNT)
    assert result.predictions.ndim == 2
    assert result.predictions.dtype == np.float32
    assert np.isfinite(result.predictions).all()
    assert np.ptp(result.predictions) > 0
    assert np.ptp(result.predictions, axis=1).min() > 0
    assert np.ptp(result.predictions, axis=0).max() > 0
    assert "fixture" in result.source_revision.lower()
    assert "fixture" in result.checkpoint_revision.lower()
    assert "facebook/tribev2" not in result.source_revision.lower()
    assert "facebook/tribev2" not in result.checkpoint_revision.lower()


def test_recorded_fixture_hash_size_and_metadata_are_pinned() -> None:
    prediction_path = FIXTURE_ROOT / "frankenstein_predictions.npy"
    payload = prediction_path.read_bytes()
    metadata = json.loads(
        (FIXTURE_ROOT / "frankenstein_events.json").read_text(encoding="utf-8")
    )

    assert len(payload) == 491_744
    assert hashlib.sha256(payload).hexdigest() == (
        "4c05318464ece9b9c77b945206176736651c7685c7229c0982ebaf25ffc17ede"
    )
    assert metadata["generation"]["kind"] == "synthetic_fixture"
    assert metadata["generation"]["neural_output"] is False


def test_fixture_segments_match_prediction_rows_and_are_ordered() -> None:
    result = FixtureTribeAdapter(FIXTURE_ROOT).predict(FIXTURE_TEXT)

    assert len(result.segments) == result.predictions.shape[0] == 6
    assert [segment["word"] for segment in result.segments] == FIXTURE_WORDS
    assert [segment["start"] for segment in result.segments] == sorted(
        cast(float, segment["start"]) for segment in result.segments
    )


def test_fixture_predictions_are_read_only() -> None:
    result = FixtureTribeAdapter(FIXTURE_ROOT).predict(FIXTURE_TEXT)

    assert result.predictions.flags.writeable is False
    with pytest.raises(ValueError, match="read-only"):
        result.predictions[0, 0] = 0.0


def test_fixture_calls_isolate_segment_dictionaries() -> None:
    adapter = FixtureTribeAdapter(FIXTURE_ROOT)
    first = adapter.predict(FIXTURE_TEXT)
    first.segments[0]["word"] = "mutated"

    second = adapter.predict(FIXTURE_TEXT)
    assert second.segments[0]["word"] == "It"


@pytest.mark.parametrize("text", ["", "It was a bright night", " it was on a dreary night"])
def test_fixture_rejects_text_not_bound_to_recording(text: str) -> None:
    with pytest.raises(ValueError, match="exact recorded source text"):
        FixtureTribeAdapter(FIXTURE_ROOT).predict(text)


@pytest.mark.parametrize("text", [None, 1, True, b"It was on a dreary night"])
def test_fixture_rejects_non_string_text(text: object) -> None:
    with pytest.raises(TypeError, match="text must be a string"):
        FixtureTribeAdapter(FIXTURE_ROOT).predict(cast(str, text))


def test_fixture_root_is_independent_of_current_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    result = FixtureTribeAdapter(FIXTURE_ROOT).predict(FIXTURE_TEXT)
    assert result.predictions.shape == (6, TRIBE_CORTICAL_VERTEX_COUNT)


def test_default_fixture_root_resolves_from_module_not_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    result = FixtureTribeAdapter().predict(FIXTURE_TEXT)
    assert result.predictions.shape == (6, TRIBE_CORTICAL_VERTEX_COUNT)


def test_missing_fixture_files_fail_clearly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="fixture metadata"):
        FixtureTribeAdapter(tmp_path).predict(FIXTURE_TEXT)


def test_malformed_json_fails_clearly(tmp_path: Path) -> None:
    (tmp_path / "frankenstein_events.json").write_text("{broken", encoding="utf-8")
    np.save(tmp_path / "frankenstein_predictions.npy", prediction_matrix())

    with pytest.raises(ValueError, match="fixture metadata is not valid JSON"):
        FixtureTribeAdapter(tmp_path).predict(FIXTURE_TEXT)


def test_missing_prediction_file_fails_clearly(tmp_path: Path) -> None:
    write_metadata(tmp_path)
    with pytest.raises(FileNotFoundError, match="fixture predictions"):
        FixtureTribeAdapter(tmp_path).predict(FIXTURE_TEXT)


def test_malformed_npy_fails_clearly(tmp_path: Path) -> None:
    write_metadata(tmp_path)
    (tmp_path / "frankenstein_predictions.npy").write_bytes(b"not a numpy file")

    with pytest.raises(ValueError, match="fixture predictions are not a valid NumPy array"):
        FixtureTribeAdapter(tmp_path).predict(FIXTURE_TEXT)


def test_object_array_fixture_is_rejected_without_pickle(tmp_path: Path) -> None:
    write_metadata(tmp_path)
    object_array = np.empty((6, TRIBE_CORTICAL_VERTEX_COUNT), dtype=object)
    object_array.fill("unsafe")
    np.save(tmp_path / "frankenstein_predictions.npy", object_array, allow_pickle=True)

    with pytest.raises(ValueError, match="fixture predictions are not a valid NumPy array"):
        FixtureTribeAdapter(tmp_path).predict(FIXTURE_TEXT)


@pytest.mark.parametrize(
    "bad_predictions,match",
    [
        ([[0.0]], "NumPy ndarray"),
        (np.zeros(TRIBE_CORTICAL_VERTEX_COUNT, dtype=np.float32), "two-dimensional"),
        (
            np.zeros((0, TRIBE_CORTICAL_VERTEX_COUNT), dtype=np.float32),
            "at least one row",
        ),
        (np.zeros((1, 10), dtype=np.float32), "20,484 columns"),
        (
            np.zeros((1, TRIBE_CORTICAL_VERTEX_COUNT), dtype=np.int32),
            "floating dtype",
        ),
    ],
)
def test_prediction_rejects_invalid_array_contract(
    bad_predictions: object, match: str
) -> None:
    with pytest.raises((TypeError, ValueError), match=match):
        make_prediction(predictions=bad_predictions)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_prediction_rejects_non_finite_values(bad_value: float) -> None:
    values = prediction_matrix()
    values[0, 0] = bad_value
    with pytest.raises(ValueError, match="finite"):
        make_prediction(predictions=values)


def test_prediction_copies_array_before_freezing() -> None:
    source = prediction_matrix()
    result = make_prediction(predictions=source)
    source[0, 0] = -999.0

    assert result.predictions[0, 0] != -999.0
    assert result.predictions.flags.writeable is False


def test_prediction_rejects_segment_count_mismatch() -> None:
    with pytest.raises(ValueError, match="one segment per prediction row"):
        make_prediction(segments=valid_segments()[:-1])


@pytest.mark.parametrize(
    "segments,match",
    [
        (tuple(valid_segments()), "segments must be a list"),
        (["not a mapping"] * 6, "segment 0 must be a dictionary"),
        (
            [{"start": 0.0, "stop": 0.0, "word": "It"}] * 6,
            "stop must be greater",
        ),
        (
            [{"start": -0.1, "stop": 0.1, "word": "It"}] * 6,
            "start must be non-negative",
        ),
        (
            [{"start": np.nan, "stop": 0.2, "word": "It"}] * 6,
            "finite numeric start",
        ),
        (
            [{"start": 0.0, "stop": np.inf, "word": "It"}] * 6,
            "finite numeric stop",
        ),
        (
            [{"start": 0.0, "stop": 0.2, "word": ""}] * 6,
            "non-empty string word",
        ),
        (
            [{"start": 0.0, "stop": 0.2, "word": 1}] * 6,
            "non-empty string word",
        ),
    ],
)
def test_prediction_rejects_malformed_segments(
    segments: object, match: str
) -> None:
    with pytest.raises((TypeError, ValueError), match=match):
        make_prediction(segments=segments)


@pytest.mark.parametrize("field", ["source_revision", "checkpoint_revision"])
def test_prediction_rejects_empty_revisions(field: str) -> None:
    with pytest.raises(ValueError, match=field):
        make_prediction(**{field: "  "})


def test_fixture_revisions_cannot_be_marked_real() -> None:
    with pytest.raises(ValueError, match="fixture provenance cannot be marked as real"):
        make_prediction(is_real_inference=True)


def test_non_real_prediction_requires_explicit_fixture_revisions() -> None:
    with pytest.raises(ValueError, match="non-real predictions require explicit fixture revisions"):
        make_prediction(
            source_revision="af58661791a351a448a489042a28f6c37e1c14b7",
            checkpoint_revision="hf:checkpoint-sha",
        )


def test_fixture_revision_must_not_name_real_model() -> None:
    with pytest.raises(ValueError, match="must not name facebook/tribev2"):
        make_prediction(source_revision="fixture:facebook/tribev2")


def test_real_prediction_with_non_fixture_revisions_is_valid() -> None:
    result = make_prediction(
        source_revision="af58661791a351a448a489042a28f6c37e1c14b7",
        checkpoint_revision="hf:checkpoint-sha",
        is_real_inference=True,
    )
    assert result.is_real_inference is True


def test_real_inference_flag_is_strict_boolean() -> None:
    with pytest.raises(TypeError, match="is_real_inference must be a boolean"):
        make_prediction(is_real_inference=1)


def test_fixture_adapter_satisfies_runtime_protocol() -> None:
    assert isinstance(FixtureTribeAdapter(FIXTURE_ROOT), TribeAdapter)
