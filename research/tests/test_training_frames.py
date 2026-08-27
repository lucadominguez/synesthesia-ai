"""Real ROAMM, ZuCo, and DERCo training-frame tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from synesthesia_research.training_frames import (
    build_training_frames,
    verify_manifest_output,
)

HASHES = {
    "roamm": "sha256:" + "1" * 64,
    "zuco": "sha256:" + "2" * 64,
    "derco": "sha256:" + "3" * 64,
}


def split_rows() -> list[tuple[str, str]]:
    return [
        ("train-a", "train"),
        ("train-b", "train"),
        ("valid", "validation"),
        ("test", "test"),
    ]


def tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    roamm = pd.DataFrame(
        [
            {"subject_id": subject, "split": split, "text": f"word-{index}", "mind_wandering": index % 2 == 0}
            for index, (subject, split) in enumerate(split_rows())
        ]
    )
    zuco = pd.DataFrame(
        [
            {"subject_id": subject, "split": split, "text": f"read-{index}", "total_reading_time": value}
            for index, ((subject, split), value) in enumerate(zip(split_rows(), [100.0, 300.0, 10000.0, np.nan], strict=True))
        ]
    )
    derco_rows = []
    for index, (subject, split) in enumerate(split_rows()):
        derco_rows.append(
            {
                "subject_id": subject,
                "split": split,
                "text": f"story-{index}",
                "cloze_probability": [0.1, 0.9, 0.5, np.nan][index],
                "n400_value": [-2.0, 2.0, -200.0, 200.0][index],
            }
        )
    return roamm, zuco, pd.DataFrame(derco_rows)


def test_builds_four_bounded_real_target_frames() -> None:
    roamm, zuco, derco = tables()

    result = build_training_frames(
        roamm=roamm,
        zuco=zuco,
        derco=derco,
        source_manifest_hashes=HASHES,
    )

    assert set(result.frames) == {"attention", "processing", "surprisal", "salience"}
    assert result.frames["attention"].attention_target.tolist() == [1, 0, 1, 0]
    assert result.frames["surprisal"].surprisal_target.tolist() == pytest.approx([0.9, 0.1, 0.5])
    for frame in result.frames.values():
        assert frame.training_tier.eq("real-target-text-baseline").all()
        assert frame.tribe_enhanced.eq(False).all()
        assert frame.provenance_kind.eq("real:target").all()
        target = [column for column in frame.columns if column.endswith("_target")][0]
        assert frame[target].between(0, 1).all()
        assert not any(
            column.startswith("tribe_") and column.removeprefix("tribe_").isdigit()
            for column in frame.columns
        )


def test_scalers_fit_train_rows_only_and_clip_held_out_outliers() -> None:
    roamm, zuco, derco = tables()

    result = build_training_frames(
        roamm=roamm,
        zuco=zuco,
        derco=derco,
        source_manifest_hashes=HASHES,
    )

    processing = result.frames["processing"]
    validation_value = processing.loc[processing.split == "validation", "processing_target"].iloc[0]
    assert validation_value == 1.0
    salience = result.frames["salience"]
    assert salience.loc[salience.split == "validation", "salience_target"].iloc[0] == 1.0
    assert salience.loc[salience.split == "test", "salience_target"].iloc[0] == 0.0


def test_missing_targets_are_dropped_and_counted() -> None:
    roamm, zuco, derco = tables()

    result = build_training_frames(
        roamm=roamm,
        zuco=zuco,
        derco=derco,
        source_manifest_hashes=HASHES,
    )

    assert result.dropped == {"processing": 1, "surprisal": 1}


def test_invalid_source_manifest_hash_is_rejected() -> None:
    roamm, zuco, derco = tables()
    invalid = dict(HASHES)
    invalid["zuco"] = "not-a-hash"

    with pytest.raises(ValueError, match="manifest hash"):
        build_training_frames(
            roamm=roamm,
            zuco=zuco,
            derco=derco,
            source_manifest_hashes=invalid,
        )


def test_manifest_output_verification_rejects_byte_drift(tmp_path) -> None:
    artifact = tmp_path / "targets.parquet"
    artifact.write_bytes(b"verified-targets")
    manifest = {
        "real_data": True,
        "output": {
            "bytes": len(b"verified-targets"),
            "sha256": "sha256:0b6c1885201dbbc0147bae547042e3130e745b0e3c57179c9fd8633fc33eb458",
        },
    }

    verify_manifest_output(artifact, manifest)
    artifact.write_bytes(b"tampered-targets")
    with pytest.raises(ValueError, match="checksum"):
        verify_manifest_output(artifact, manifest)
