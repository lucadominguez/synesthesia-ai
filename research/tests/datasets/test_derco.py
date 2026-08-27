"""DERCo article/epoch/behavior adapter tests."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from synesthesia_research.datasets.derco import (
    adapt_derco_epochs,
    assign_derco_subject_splits,
    compute_comprehension_scores,
    compute_n400_values,
    verify_cloze_join,
    write_derco_artifact,
)


def metadata() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "word": ["once_0_0", "upon_0_1", "a_0_2", "time_0_3"],
            "WordID": ["", "", "topic-0-00001", "topic-0-00002"],
            "p_cloze": [np.nan, np.nan, 0.94, 0.27],
        }
    )


def test_adapter_emits_exact_source_cloze_n400_and_comprehension() -> None:
    result = adapt_derco_epochs(
        metadata=metadata(),
        n400_values=np.array([-1.1, -2.2, -3.3, -4.4]),
        article_text="Once upon a time.",
        subject_id="ACB71",
        article_id=0,
        comprehension_score=0.8,
        split="train",
    )

    assert len(result.rows) == 4
    assert list(result.rows[0]) == [
        "subject_id",
        "article_id",
        "document_id",
        "word_index",
        "word_id",
        "start",
        "end",
        "text",
        "cloze_probability",
        "n400_value",
        "comprehension_score",
        "split",
    ]
    assert [(row["start"], row["end"], row["text"]) for row in result.rows] == [
        (0, 4, "Once"),
        (5, 9, "upon"),
        (10, 11, "a"),
        (12, 16, "time"),
    ]
    assert result.rows[0]["cloze_probability"] is None
    assert result.rows[2]["cloze_probability"] == pytest.approx(0.94)
    assert result.rows[3]["n400_value"] == pytest.approx(-4.4)
    assert all(row["comprehension_score"] == 0.8 for row in result.rows)
    assert result.audit["dropped_count"] == 0
    document = dict(result.documents)[result.rows[0]["document_id"]]
    for row in result.rows:
        assert document[row["start"] : row["end"]] == row["text"]


def test_adapter_rejects_token_mismatch_without_positional_fallback() -> None:
    frame = metadata()
    frame.loc[2, "word"] = "wrong_0_2"

    result = adapt_derco_epochs(
        metadata=frame,
        n400_values=np.array([-1.0, -2.0, -3.0, -4.0]),
        article_text="Once upon a time.",
        subject_id="ACB71",
        article_id=0,
        comprehension_score=0.8,
        split="train",
    )

    assert len(result.rows) == 3
    assert result.audit["dropped_by_reason"] == {"source_token_mismatch": 1}
    assert all(row["word_index"] != 2 for row in result.rows)


def test_adapter_rejects_word_id_mismatch() -> None:
    frame = metadata()
    frame.loc[3, "WordID"] = "topic-0-99999"

    result = adapt_derco_epochs(
        metadata=frame,
        n400_values=np.array([-1.0, -2.0, -3.0, -4.0]),
        article_text="Once upon a time.",
        subject_id="ACB71",
        article_id=0,
        comprehension_score=0.8,
        split="train",
    )

    assert result.audit["dropped_by_reason"] == {"word_id_mismatch": 1}
    assert all(row["word_index"] != 3 for row in result.rows)


def test_adapter_audits_out_of_range_index_and_nonfinite_n400() -> None:
    frame = pd.DataFrame(
        {
            "word": ["once_0_0", "ghost_0_99"],
            "WordID": ["", "topic-0-00098"],
            "p_cloze": [np.nan, 0.2],
        }
    )

    result = adapt_derco_epochs(
        metadata=frame,
        n400_values=np.array([np.nan, -2.0]),
        article_text="Once.",
        subject_id="ACB71",
        article_id=0,
        comprehension_score=1.0,
        split="test",
    )

    assert result.rows == ()
    assert result.audit["dropped_by_reason"] == {
        "nonfinite_n400": 1,
        "word_index_out_of_range": 1,
    }


@pytest.mark.parametrize(
    "field,value",
    [
        ("article_id", 5),
        ("comprehension_score", -0.1),
        ("comprehension_score", 1.1),
        ("split", "dev"),
    ],
)
def test_adapter_rejects_invalid_contract_values(field: str, value: object) -> None:
    values = {
        "metadata": metadata(),
        "n400_values": np.array([-1.0, -2.0, -3.0, -4.0]),
        "article_text": "Once upon a time.",
        "subject_id": "ACB71",
        "article_id": 0,
        "comprehension_score": 0.8,
        "split": "train",
    }
    values[field] = value

    with pytest.raises(ValueError):
        adapt_derco_epochs(**values)


def test_subject_splits_are_deterministic_and_disjoint() -> None:
    subjects = [f"S{i:02d}" for i in range(22)]

    mapping = assign_derco_subject_splits(subjects)

    assert mapping == assign_derco_subject_splits(reversed(subjects))
    assert set(mapping) == set(subjects)
    assert sum(split == "train" for split in mapping.values()) == 18
    assert sum(split == "validation" for split in mapping.values()) == 2
    assert sum(split == "test" for split in mapping.values()) == 2


def test_n400_uses_four_midline_channels_and_300_to_500_ms() -> None:
    times = np.array([0.2, 0.3, 0.4, 0.5, 0.6])
    channel_names = ["Fz", "Cz", "Pz", "Oz", "F4"]
    data = np.zeros((2, 5, 5), dtype=np.float64)
    data[0, :4, 1:4] = -2e-6
    data[1, :4, 1:4] = 3e-6
    data[:, 4, 1:4] = 999e-6

    result = compute_n400_values(data, times, channel_names)

    assert result.tolist() == pytest.approx([-2.0, 3.0])


def test_comprehension_scores_use_official_five_question_keys() -> None:
    answers = pd.DataFrame(
        {
            "Subject ID": ["ACB71", "DGR11"],
            "Q1_1": ["B", "A"],
            "Q1_2": ["C", "C"],
            "Q1_3": ["B", "B"],
            "Q1_4": ["C", "A"],
            "Q1_5": ["B", "B"],
            "Q2_1": ["C", "C"],
            "Q2_2": ["D", "D"],
            "Q2_3": ["B", "B"],
            "Q2_4": ["B", "B"],
            "Q2_5": ["C", "C"],
        }
    )

    scores = compute_comprehension_scores(answers, article_ids=[0, 1])

    assert scores[("ACB71", 0)] == 1.0
    assert scores[("DGR11", 0)] == 0.6
    assert scores[("ACB71", 1)] == 1.0
    assert scores[("DGR11", 1)] == 1.0


def test_artifact_writer_preserves_identity_and_subject_splits(tmp_path) -> None:
    train = adapt_derco_epochs(
        metadata=metadata(),
        n400_values=np.array([-1.0, -2.0, -3.0, -4.0]),
        article_text="Once upon a time.",
        subject_id="ACB71",
        article_id=0,
        comprehension_score=0.8,
        split="train",
    )
    test = adapt_derco_epochs(
        metadata=metadata(),
        n400_values=np.array([1.0, 2.0, 3.0, 4.0]),
        article_text="Once upon a time.",
        subject_id="DGR11",
        article_id=0,
        comprehension_score=1.0,
        split="test",
    )

    artifact = write_derco_artifact([train, test], tmp_path / "prepared")

    table = pd.read_parquet(artifact.parquet_path)
    documents = json.loads(artifact.documents_path.read_text(encoding="utf-8"))
    audit = json.loads(artifact.audit_path.read_text(encoding="utf-8"))
    assert len(table) == 8
    assert audit["subject_splits"] == {"test": 1, "train": 1}
    assert audit["source_identity_failures"] == 0
    assert audit["output_sha256"] == "sha256:" + hashlib.sha256(
        artifact.parquet_path.read_bytes()
    ).hexdigest()
    for row in table.to_dict("records"):
        source = documents[row["document_id"]]
        assert source[row["start"] : row["end"]] == row["text"]


def test_cloze_join_requires_exact_word_id_word_and_probability() -> None:
    cloze = pd.DataFrame(
        {
            "word_id": ["topic-0-00001", "topic-0-00002"],
            "correct_word": ["a", "time"],
            "p_cloze": [0.94, 0.27],
        }
    )

    assert verify_cloze_join(metadata(), cloze, article_id=0) == 2

    lexical_drift = cloze.copy()
    lexical_drift.loc[0, "correct_word"] = "different"
    assert verify_cloze_join(metadata(), lexical_drift, article_id=0) == 1

    drifted = cloze.copy()
    drifted.loc[1, "p_cloze"] = 0.99
    with pytest.raises(ValueError, match="cloze probability mismatch"):
        verify_cloze_join(metadata(), drifted, article_id=0)
