"""ROAMM synchronized-frame conversion tests."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from synesthesia_research.datasets.roamm_conversion import (
    SourceVerificationError,
    collapse_fixation_samples,
    convert_verified_pickle,
)


def sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "fix_R_fixed_word_key": ["key-a", "key-a", "key-b", None],
            "fix_R_fixed_word": ["Alpha", "Alpha", "beta.", None],
            "fix_R_tStart": [1.0, 1.0, 2.0, np.nan],
            "fix_R_tEnd": [1.2, 1.2, 2.4, np.nan],
            "is_mw": [np.nan, True, np.nan, np.nan],
            "page_num": [0.0, 0.0, 0.0, np.nan],
            "story_name": ["story", "story", "story", "story"],
            "run_num": [1, 1, 1, 1],
        }
    )


def test_collapse_emits_one_row_per_fixation_and_boolean_label() -> None:
    result = collapse_fixation_samples(sample_frame())

    assert list(result.columns) == [
        "fix_R_fixed_word_key",
        "fix_R_fixed_word",
        "story_name",
        "page_num",
        "fix_R_tStart",
        "fix_R_tEnd",
        "mind_wandering",
        "run_num",
    ]
    assert len(result) == 2
    assert result["fix_R_fixed_word_key"].tolist() == ["key-a", "key-b"]
    assert result["mind_wandering"].tolist() == [True, False]
    assert result["page_num"].tolist() == [0, 0]


def test_collapse_rejects_conflicting_word_within_fixation() -> None:
    frame = sample_frame()
    frame.loc[1, "fix_R_fixed_word"] = "different"

    with pytest.raises(ValueError, match="conflicting fix_R_fixed_word"):
        collapse_fixation_samples(frame)


def test_collapse_rejects_missing_required_column() -> None:
    frame = sample_frame().drop(columns=["story_name"])

    with pytest.raises(ValueError, match="missing required columns.*story_name"):
        collapse_fixation_samples(frame)


def test_collapse_drops_rows_without_exact_word_key_or_valid_time() -> None:
    frame = sample_frame()
    frame.loc[2, "fix_R_tEnd"] = 1.5

    result = collapse_fixation_samples(frame)

    assert result["fix_R_fixed_word_key"].tolist() == ["key-a"]


def test_convert_verifies_pickle_before_writing_parquet(tmp_path: Path) -> None:
    source = tmp_path / "source.pkl"
    output = tmp_path / "fixations.parquet"
    sample_frame().to_pickle(source, protocol=5)
    payload = source.read_bytes()

    report = convert_verified_pickle(
        source,
        output,
        expected_bytes=len(payload),
        expected_sha256="sha256:" + hashlib.sha256(payload).hexdigest(),
    )

    converted = pd.read_parquet(output)
    assert len(converted) == 2
    assert report["source_rows"] == 4
    assert report["fixation_rows"] == 2
    assert report["output_sha256"].startswith("sha256:")


def test_convert_rejects_hash_mismatch_before_unpickle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.pkl"
    output = tmp_path / "fixations.parquet"
    source.write_bytes(b"not a pickle")
    called = False

    def forbidden_read_pickle(path: Path) -> pd.DataFrame:
        nonlocal called
        called = True
        raise AssertionError("unpickle must not run")

    monkeypatch.setattr(pd, "read_pickle", forbidden_read_pickle)
    with pytest.raises(SourceVerificationError, match="checksum mismatch"):
        convert_verified_pickle(
            source,
            output,
            expected_bytes=len(b"not a pickle"),
            expected_sha256="sha256:" + "0" * 64,
        )

    assert called is False
    assert not output.exists()
