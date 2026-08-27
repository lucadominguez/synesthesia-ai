"""ROAMM exact-span adapter and provenance tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from synesthesia_research.datasets.roamm import (
    ROAMM_DATASET_ID,
    ROAMM_VERSION,
    ManifestIntegrityError,
    adapt_fixations,
    assign_subject_split,
    assign_subject_splits,
    build_story_document,
    load_coordinate_rows,
    load_roamm_manifest,
    prepare_training_table,
)


def coordinate_rows() -> list[dict[str, object]]:
    return [
        {
            "words": "Alpha",
            "page": "0",
            "word_key": "key-alpha",
            "sentence_id": "story_0",
            "sentence": "Alpha beta.",
        },
        {
            "words": "beta.",
            "page": "0",
            "word_key": "key-beta",
            "sentence_id": "story_0",
            "sentence": "Alpha beta.",
        },
        {
            "words": "Gamma",
            "page": "1",
            "word_key": "key-gamma",
            "sentence_id": "story_1",
            "sentence": "Gamma beta gamma.",
        },
        {
            "words": "beta",
            "page": "1",
            "word_key": "key-beta-2",
            "sentence_id": "story_1",
            "sentence": "Gamma beta gamma.",
        },
        {
            "words": "gamma.",
            "page": "1",
            "word_key": "key-gamma-2",
            "sentence_id": "story_1",
            "sentence": "Gamma beta gamma.",
        },
    ]


def fixation(
    *,
    key: str = "key-beta",
    word: str = "beta.",
    story: str = "story",
    mind_wandering: bool = True,
    onset: float = 1.0,
    offset: float = 1.25,
) -> dict[str, object]:
    return {
        "fix_R_fixed_word_key": key,
        "fix_R_fixed_word": word,
        "story_name": story,
        "page_num": 0,
        "fix_R_tStart": onset,
        "fix_R_tEnd": offset,
        "mind_wandering": mind_wandering,
        "run_num": 1,
    }


def test_story_document_preserves_exact_sentences_and_offsets() -> None:
    document = build_story_document("story", coordinate_rows())

    assert document.text == "Alpha beta.\nGamma beta gamma."
    assert document.words["key-alpha"].start == 0
    assert document.words["key-alpha"].end == 5
    assert document.words["key-beta"].start == 6
    assert document.words["key-beta"].end == 11
    assert document.words["key-beta-2"].start == 18
    assert document.words["key-gamma-2"].start == 23
    for word in document.words.values():
        assert document.text[word.start : word.end] == word.text


def test_story_document_rejects_token_not_found_in_sentence() -> None:
    rows = coordinate_rows()
    rows[1] = {**rows[1], "words": "missing"}

    with pytest.raises(ValueError, match="cannot map word key-beta"):
        build_story_document("story", rows)


def test_story_document_rejects_duplicate_word_key() -> None:
    rows = coordinate_rows()
    rows[1] = {**rows[1], "word_key": "key-alpha"}

    with pytest.raises(ValueError, match="duplicate word key"):
        build_story_document("story", rows)


def test_story_document_preserves_source_whitespace_when_coordinate_token_differs() -> None:
    rows = [
        {
            "words": "Go",
            "page": "0",
            "word_key": "go",
            "sentence_id": "s0",
            "sentence": "Go ( 1912), now.",
        },
        {
            "words": "(1912),",
            "page": "0",
            "word_key": "year",
            "sentence_id": "s0",
            "sentence": "Go ( 1912), now.",
        },
        {
            "words": "now.",
            "page": "0",
            "word_key": "now",
            "sentence_id": "s0",
            "sentence": "Go ( 1912), now.",
        },
    ]

    document = build_story_document("story", rows)
    result = adapt_fixations(
        [fixation(key="year", word="(1912),")],
        subject_id="sub-10014",
        documents={"story": document},
    )

    assert document.words["year"].coordinate_text == "(1912),"
    assert document.words["year"].text == "( 1912),"
    assert result.rows[0]["text"] == "( 1912),"
    assert document.text[result.rows[0]["start"] : result.rows[0]["end"]] == "( 1912),"


def test_story_document_ignores_coordinate_only_leading_parenthesis() -> None:
    rows = [
        {
            "words": "(Pluto's",
            "page": "0",
            "word_key": "pluto",
            "sentence_id": "s0",
            "sentence": "Pluto's reflectance.",
        },
        {
            "words": "reflectance.",
            "page": "0",
            "word_key": "reflectance",
            "sentence_id": "s0",
            "sentence": "Pluto's reflectance.",
        },
    ]

    document = build_story_document("pluto", rows)

    assert document.words["pluto"].coordinate_text == "(Pluto's"
    assert document.words["pluto"].text == "Pluto's"
    assert document.text[
        document.words["pluto"].start : document.words["pluto"].end
    ] == "Pluto's"


def test_coordinate_loader_preserves_literal_none_token(tmp_path: Path) -> None:
    path = tmp_path / "story_coordinates.csv"
    path.write_text(
        "words,page,word_key,sentence_id,sentence\n"
        "None,0,key-none,s0,None remain.\n"
        "remain.,0,key-remain,s0,None remain.\n",
        encoding="utf-8",
    )

    rows = load_coordinate_rows(path)

    assert rows[0]["words"] == "None"
    assert rows[0]["sentence"] == "None remain."
    assert build_story_document("story", rows).text == "None remain."


def test_story_document_skips_blank_coordinate_without_inventing_text() -> None:
    rows = [
        {
            "words": "",
            "page": "0",
            "word_key": "blank-key",
            "sentence_id": "s0",
            "sentence": "of the many hypotheses.",
        },
        {
            "words": "of",
            "page": "0",
            "word_key": "of-key",
            "sentence_id": "s0",
            "sentence": "of the many hypotheses.",
        },
    ]

    document = build_story_document("story", rows)

    assert document.text == "of the many hypotheses."
    assert "blank-key" not in document.words
    assert document.words["of-key"].text == "of"


def test_adapter_emits_required_exact_span_and_null_comprehension() -> None:
    document = build_story_document("story", coordinate_rows())

    result = adapt_fixations(
        [fixation()],
        subject_id="sub-10014",
        documents={"story": document},
    )

    assert len(result.rows) == 1
    row = result.rows[0]
    assert list(row) == [
        "subject_id",
        "document_id",
        "start",
        "end",
        "text",
        "mind_wandering",
        "comprehension_score",
        "split",
        "run_num",
        "page_num",
        "word_key",
        "fixation_onset",
        "fixation_offset",
    ]
    assert row["subject_id"] == "sub-10014"
    assert row["document_id"] == "story"
    assert row["text"] == "beta."
    assert document.text[row["start"] : row["end"]] == row["text"]
    assert row["mind_wandering"] is True
    assert row["comprehension_score"] is None
    assert row["split"] == assign_subject_split("sub-10014")
    assert result.audit["comprehension_source"] == "unavailable_in_ds007629_v1.1.0"


def test_adapter_preserves_repeated_fixations_as_separate_observations() -> None:
    document = build_story_document("story", coordinate_rows())
    rows = [
        fixation(onset=1.0, offset=1.2),
        fixation(onset=3.0, offset=3.4, mind_wandering=False),
    ]

    result = adapt_fixations(rows, subject_id="sub-10014", documents={"story": document})

    assert len(result.rows) == 2
    assert [row["mind_wandering"] for row in result.rows] == [True, False]
    assert [row["fixation_onset"] for row in result.rows] == [1.0, 3.0]


@pytest.mark.parametrize(
    "bad,reason",
    [
        (fixation(key="unknown"), "unknown_word_key"),
        (fixation(word="wrong"), "fixation_text_mismatch"),
        (fixation(onset=2.0, offset=1.0), "invalid_fixation_time"),
        (fixation(story="unknown"), "unknown_story"),
    ],
)
def test_adapter_drops_unverifiable_rows_with_reason(
    bad: dict[str, object], reason: str
) -> None:
    document = build_story_document("story", coordinate_rows())

    result = adapt_fixations([bad], subject_id="sub-10014", documents={"story": document})

    assert result.rows == ()
    assert result.audit["dropped_by_reason"] == {reason: 1}


def test_subject_split_is_stable_and_subject_safe() -> None:
    subjects = [f"sub-{index:05d}" for index in range(10014, 10064)]
    first = {subject: assign_subject_split(subject) for subject in subjects}
    second = {subject: assign_subject_split(subject) for subject in reversed(subjects)}

    assert first == second
    assert set(first.values()) == {"train", "validation", "test"}
    for subject, split in first.items():
        assert second[subject] == split


def test_cohort_split_holds_out_four_validation_and_four_test_subjects() -> None:
    subjects = [f"sub-{index:05d}" for index in range(44)]

    mapping = assign_subject_splits(subjects)

    counts = {
        split: sum(value == split for value in mapping.values())
        for split in ("train", "validation", "test")
    }
    assert counts == {"train": 36, "validation": 4, "test": 4}
    assert mapping == assign_subject_splits(reversed(subjects))
    assert set(mapping) == set(subjects)


def write_manifest(tmp_path: Path) -> tuple[Path, Path]:
    raw = tmp_path / "raw"
    raw.mkdir()
    payload = b"verified source"
    (raw / "sample.bin").write_bytes(payload)
    manifest = {
        "manifest_version": 1,
        "dataset_id": ROAMM_DATASET_ID,
        "dataset_version": ROAMM_VERSION,
        "doi": "10.18112/openneuro.ds007629.v1.1.0",
        "license": "CC0-1.0",
        "datalad_revision": "43f5de7f91b2258b656fc8a15d47ffbe6efc6832",
        "git_annex_revision": "c213127804996144a96c74fbf0224828cbd836cb",
        "code_revision": "77702115a8ff31f659363619b1baf2d9dae1a533",
        "source_files": [
            {
                "path": "sample.bin",
                "bytes": len(payload),
                "sha256": "sha256:" + hashlib.sha256(payload).hexdigest(),
                "role": "synchronized_run",
            }
        ],
        "known_missing_targets": ["comprehension_score"],
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path, raw


def test_manifest_verifies_version_license_revisions_and_file_hashes(
    tmp_path: Path,
) -> None:
    path, raw = write_manifest(tmp_path)

    manifest = load_roamm_manifest(path, raw_root=raw)

    assert manifest.dataset_id == ROAMM_DATASET_ID
    assert manifest.dataset_version == ROAMM_VERSION
    assert manifest.source_file_count == 1
    assert manifest.total_bytes == len(b"verified source")


def test_manifest_rejects_checksum_mismatch(tmp_path: Path) -> None:
    path, raw = write_manifest(tmp_path)
    (raw / "sample.bin").write_bytes(b"tampered source")

    with pytest.raises(ManifestIntegrityError, match="checksum mismatch"):
        load_roamm_manifest(path, raw_root=raw)


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("dataset_version", "latest", "dataset version"),
        ("license", "unknown", "CC0"),
        ("datalad_revision", "main", "40 lowercase hex"),
        ("code_revision", "main", "40 lowercase hex"),
        ("known_missing_targets", [], "comprehension_score"),
    ],
)
def test_manifest_rejects_unpinned_or_incomplete_metadata(
    tmp_path: Path, field: str, value: object, match: str
) -> None:
    path, raw = write_manifest(tmp_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest[field] = value
    path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ManifestIntegrityError, match=match):
        load_roamm_manifest(path, raw_root=raw)


def test_manifest_rejects_path_traversal(tmp_path: Path) -> None:
    path, raw = write_manifest(tmp_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["source_files"][0]["path"] = "../escape"
    path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ManifestIntegrityError, match="unsafe source path"):
        load_roamm_manifest(path, raw_root=raw)


def test_prepare_training_table_writes_parquet_documents_and_audit(
    tmp_path: Path,
) -> None:
    coordinates = tmp_path / "coordinates"
    converted = tmp_path / "converted"
    output = tmp_path / "output"
    coordinates.mkdir()
    pd.DataFrame(coordinate_rows()).to_csv(
        coordinates / "story_coordinates.csv", index=False
    )
    for subject, onset in (("sub-10014", 1.0), ("sub-10015", 2.0)):
        subject_root = converted / subject
        subject_root.mkdir(parents=True)
        pd.DataFrame([fixation(onset=onset, offset=onset + 0.25)]).to_parquet(
            subject_root / "run-01.parquet", index=False
        )

    audit = prepare_training_table(
        converted_root=converted,
        coordinates_root=coordinates,
        output_root=output,
    )

    table = pd.read_parquet(output / "roamm_training.parquet")
    assert len(table) == 2
    assert set(table["subject_id"]) == {"sub-10014", "sub-10015"}
    assert table["comprehension_score"].isna().all()
    assert (output / "documents" / "story.txt").read_text(encoding="utf-8") == (
        "Alpha beta.\nGamma beta gamma."
    )
    assert audit["row_count"] == 2
    assert audit["subject_count"] == 2
    assert audit["output_sha256"].startswith("sha256:")
    split_subjects = audit["split_subjects"]
    flattened = [subject for subjects in split_subjects.values() for subject in subjects]
    assert sorted(flattened) == ["sub-10014", "sub-10015"]
    assert len(flattened) == len(set(flattened))
    persisted = json.loads((output / "audit.json").read_text(encoding="utf-8"))
    assert persisted == audit
