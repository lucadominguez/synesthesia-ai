"""Reading calibrator leakage, determinism, and persistence tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from synesthesia_research.calibrators import (
    evaluate_calibrator,
    load_calibrator,
    save_calibrator,
    train_attention_calibrator,
    train_regression_calibrator,
    validate_release_training_frame,
)
from synesthesia_research.features import (
    combine_runtime_features,
    extract_runtime_features,
    extract_text_features,
)

FEATURES = ("text_length", "tribe_0", "tribe_1")


def frame() -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(7)
    for split, subjects in (
        ("train", ["s1", "s2", "s3", "s4"]),
        ("validation", ["s5"]),
        ("test", ["s6"]),
    ):
        for subject_index, subject in enumerate(subjects):
            for item in range(12):
                x0 = float(item + subject_index)
                x1 = float(rng.normal())
                x2 = float(rng.normal())
                rows.append(
                    {
                        "subject_id": subject,
                        "split": split,
                        "text_length": x0,
                        "tribe_0": x1,
                        "tribe_1": x2,
                        "regression_target": float(np.clip((x0 + x1) / 16, 0, 1)),
                        "attention_target": int((item + subject_index) % 3 == 0),
                        "is_real_inference": False,
                        "provenance_kind": "unit:synthetic",
                        "prediction_artifact_sha256": "sha256:" + "a" * 64,
                    }
                )
    return pd.DataFrame(rows)


def test_subject_leakage_is_rejected() -> None:
    data = frame()
    data.loc[data.index[-1], "subject_id"] = "s1"

    with pytest.raises(ValueError, match="subject leakage"):
        train_regression_calibrator(
            data,
            feature_columns=FEATURES,
            target_column="regression_target",
            random_seed=17,
            release=False,
        )


def test_release_training_rejects_synthetic_or_fixture_provenance() -> None:
    data = frame()

    with pytest.raises(ValueError, match="real TRIBE inference"):
        validate_release_training_frame(data)

    data["is_real_inference"] = True
    data["provenance_kind"] = "fixture:recorded"
    with pytest.raises(ValueError, match="fixture"):
        validate_release_training_frame(data)


def test_real_target_text_baseline_is_release_eligible_without_tribe_claim() -> None:
    data = frame()
    data["training_tier"] = "real-target-text-baseline"
    data["tribe_enhanced"] = False
    data["provenance_kind"] = "real:target"
    data["target_manifest_sha256"] = "sha256:" + "b" * 64

    validate_release_training_frame(data)
    bundle = train_regression_calibrator(
        data,
        feature_columns=FEATURES,
        target_column="regression_target",
        random_seed=17,
        release=True,
    )
    assert bundle.release_eligible is True
    assert bundle.training_tier == "real-target-text-baseline"
    assert bundle.tribe_enhanced is False


def test_regression_training_is_deterministic_and_bounded() -> None:
    data = frame()

    first = train_regression_calibrator(
        data,
        feature_columns=FEATURES,
        target_column="regression_target",
        random_seed=17,
        release=False,
    )
    second = train_regression_calibrator(
        data,
        feature_columns=FEATURES,
        target_column="regression_target",
        random_seed=17,
        release=False,
    )
    inputs = data.loc[data.split == "test", list(FEATURES)]
    one = first.predict(inputs)
    two = second.predict(inputs)

    assert np.array_equal(one.mean, two.mean)
    assert np.array_equal(one.lower, two.lower)
    assert np.array_equal(one.upper, two.upper)
    assert np.all((0 <= one.lower) & (one.lower <= one.mean))
    assert np.all((one.mean <= one.upper) & (one.upper <= 1))
    assert first.release_eligible is False


def test_attention_outputs_probability_and_uncertainty() -> None:
    data = frame()
    bundle = train_attention_calibrator(
        data,
        feature_columns=FEATURES,
        target_column="attention_target",
        random_seed=17,
        release=False,
    )

    prediction = bundle.predict(data.loc[data.split == "test", list(FEATURES)])

    assert np.all((0 <= prediction.mean) & (prediction.mean <= 1))
    assert np.all((0 <= prediction.lower) & (prediction.lower <= prediction.mean))
    assert np.all((prediction.mean <= prediction.upper) & (prediction.upper <= 1))


def test_saved_model_reload_has_exact_prediction_parity(tmp_path) -> None:
    data = frame()
    bundle = train_regression_calibrator(
        data,
        feature_columns=FEATURES,
        target_column="regression_target",
        random_seed=17,
        release=False,
    )
    path = tmp_path / "calibrator.joblib"
    inputs = data.loc[data.split == "test", list(FEATURES)]

    save_calibrator(bundle, path)
    restored = load_calibrator(path)

    original = bundle.predict(inputs)
    loaded = restored.predict(inputs)
    assert np.array_equal(original.mean, loaded.mean)
    assert np.array_equal(original.lower, loaded.lower)
    assert np.array_equal(original.upper, loaded.upper)


def test_runtime_features_use_only_text_and_seven_tribe_components() -> None:
    result = extract_runtime_features(
        ["Alpha!", "beta 2"],
        np.arange(14, dtype=np.float64).reshape(2, 7),
    )

    assert list(result.columns) == [
        "text_length",
        "letter_ratio",
        "uppercase_ratio",
        "digit_ratio",
        "punctuation_ratio",
        "tribe_0",
        "tribe_1",
        "tribe_2",
        "tribe_3",
        "tribe_4",
        "tribe_5",
        "tribe_6",
    ]
    assert result.loc[0, "text_length"] == 6
    assert result.loc[0, "uppercase_ratio"] == pytest.approx(1 / 6)
    assert result.loc[1, "digit_ratio"] == pytest.approx(1 / 6)
    assert result.loc[1, "tribe_6"] == 13


def test_text_features_are_separate_from_optional_tribe_features() -> None:
    text = extract_text_features(["Alpha!", "beta 2"])

    assert list(text.columns) == [
        "text_length",
        "letter_ratio",
        "uppercase_ratio",
        "digit_ratio",
        "punctuation_ratio",
    ]
    assert not any(column.startswith("tribe_") for column in text.columns)

    full = combine_runtime_features(
        text, np.arange(14, dtype=np.float64).reshape(2, 7)
    )
    assert list(full.columns[-7:]) == [f"tribe_{index}" for index in range(7)]


def test_evaluation_uses_held_out_rows_and_reports_kind_specific_metrics() -> None:
    data = frame()
    regression = train_regression_calibrator(
        data,
        feature_columns=FEATURES,
        target_column="regression_target",
        random_seed=17,
        release=False,
    )
    attention = train_attention_calibrator(
        data,
        feature_columns=FEATURES,
        target_column="attention_target",
        random_seed=17,
        release=False,
    )

    regression_report = evaluate_calibrator(
        regression, data, target_column="regression_target"
    )
    attention_report = evaluate_calibrator(
        attention, data, target_column="attention_target"
    )

    assert regression_report["split"] == "test"
    assert regression_report["rows"] == 12
    assert regression_report["subjects"] == 1
    assert set(regression_report["metrics"]) == {"mae", "r2"}
    assert set(attention_report["metrics"]) == {
        "auroc",
        "average_precision",
        "brier",
        "calibration_error",
    }
