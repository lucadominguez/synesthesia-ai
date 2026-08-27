"""ZuCo 1.0/2.0 word-level adapter and manifest tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import pytest

from synesthesia_research.datasets.zuco import (
    ZucoAdaptation,
    ZucoManifestError,
    adapt_sentence_words,
    adapt_zuco1_sentences,
    adapt_zuco2_file,
    assign_zuco_subject_splits,
    load_zuco_manifest,
    write_zuco_artifact,
)


def word(
    text: str,
    *,
    gd: object = 120.0,
    trt: object = 180.0,
    ffd: object = 90.0,
    fixations: object = 2,
) -> dict[str, object]:
    return {
        "content": text,
        "GD": gd,
        "TRT": trt,
        "FFD": ffd,
        "nFixations": fixations,
        "TRT_t1": np.array([1.0, 3.0]),
        "TRT_t2": np.array([5.0, 7.0]),
        "TRT_a1": np.array([2.0, 4.0]),
        "TRT_a2": np.array([6.0, 8.0]),
        "TRT_b1": np.array([10.0, 14.0]),
        "TRT_b2": np.array([18.0, 22.0]),
    }


def test_adapter_emits_exact_source_spans_and_required_features() -> None:
    result = adapt_sentence_words(
        subject_id="zuco1:ZDN",
        dataset_version="1.0",
        task="SR",
        sentence_id="0",
        sentence_text="Alpha beta beta.",
        words=[word("Alpha"), word("beta"), word("beta.")],
        split="train",
    )

    assert len(result.rows) == 3
    expected_columns = [
        "subject_id",
        "dataset_version",
        "task",
        "document_id",
        "sentence_id",
        "start",
        "end",
        "text",
        "gaze_duration",
        "total_reading_time",
        "first_fixation_duration",
        "fixation_count",
        "theta_feature",
        "alpha_feature",
        "beta_feature",
        "split",
    ]
    assert list(result.rows[0]) == expected_columns
    assert [(row["start"], row["end"]) for row in result.rows] == [
        (0, 5),
        (6, 10),
        (11, 16),
    ]
    for row in result.rows:
        assert "Alpha beta beta."[row["start"] : row["end"]] == row["text"]
    digest = hashlib.sha256(b"Alpha beta beta.").hexdigest()
    assert dict(result.documents) == {
        f"zuco-1.0:SR:sha256:{digest}": "Alpha beta beta."
    }
    first = result.rows[0]
    assert first["gaze_duration"] == 120.0
    assert first["total_reading_time"] == 180.0
    assert first["first_fixation_duration"] == 90.0
    assert first["fixation_count"] == 2
    assert first["theta_feature"] == pytest.approx(4.0)
    assert first["alpha_feature"] == pytest.approx(5.0)
    assert first["beta_feature"] == pytest.approx(16.0)


def test_adapter_preserves_missing_measurements_as_null_not_zero() -> None:
    missing = word("Alpha", gd=np.array([]), trt=np.nan, ffd=None, fixations=0)
    for field in ("TRT_t1", "TRT_t2", "TRT_a1", "TRT_a2", "TRT_b1", "TRT_b2"):
        missing[field] = np.array([])

    result = adapt_sentence_words(
        subject_id="zuco2:YAC",
        dataset_version="2.0",
        task="NR",
        sentence_id="1",
        sentence_text="Alpha",
        words=[missing],
        split="test",
    )

    row = result.rows[0]
    assert row["gaze_duration"] is None
    assert row["total_reading_time"] is None
    assert row["first_fixation_duration"] is None
    assert row["fixation_count"] == 0
    assert row["theta_feature"] is None
    assert row["alpha_feature"] is None
    assert row["beta_feature"] is None


def test_adapter_drops_sentence_if_any_word_cannot_map_exactly() -> None:
    result = adapt_sentence_words(
        subject_id="zuco1:ZDN",
        dataset_version="1.0",
        task="SR",
        sentence_id="2",
        sentence_text="Alpha beta.",
        words=[word("Alpha"), word("wrong")],
        split="validation",
    )

    assert result.rows == ()
    assert result.audit["dropped_by_reason"] == {"source_text_mismatch": 2}


def test_adapter_rejects_word_boundary_inside_grapheme_cluster() -> None:
    result = adapt_sentence_words(
        subject_id="zuco1:ZDN",
        dataset_version="1.0",
        task="SR",
        sentence_id="3",
        sentence_text="e\u0301",
        words=[word("e")],
        split="train",
    )

    assert result.rows == ()
    assert result.audit["dropped_by_reason"] == {"noncanonical_source_span": 1}


def test_adapter_rejects_unknown_version_task_or_split() -> None:
    base = {
        "subject_id": "zuco1:ZDN",
        "dataset_version": "1.0",
        "task": "SR",
        "sentence_id": "0",
        "sentence_text": "Alpha",
        "words": [word("Alpha")],
        "split": "train",
    }
    for field, value in (
        ("dataset_version", "latest"),
        ("task", "unknown"),
        ("split", "dev"),
    ):
        values = dict(base)
        values[field] = value
        with pytest.raises(ValueError):
            adapt_sentence_words(**values)


def test_subject_splits_are_versioned_disjoint_and_balanced() -> None:
    subjects = [f"zuco1:S{i:02d}" for i in range(12)] + [
        f"zuco2:S{i:02d}" for i in range(18)
    ]

    mapping = assign_zuco_subject_splits(subjects)

    assert set(mapping) == set(subjects)
    assert mapping == assign_zuco_subject_splits(reversed(subjects))
    assert set(mapping.values()) == {"train", "validation", "test"}
    assert sum(value == "validation" for value in mapping.values()) == 3
    assert sum(value == "test" for value in mapping.values()) == 3


def test_zuco1_sentence_structs_feed_the_common_adapter() -> None:
    first = SimpleNamespace(**word("Alpha"))
    second = SimpleNamespace(**word("beta."))
    sentence = SimpleNamespace(content="Alpha beta.", word=np.array([first, second]))

    result = adapt_zuco1_sentences(
        [sentence],
        subject_id="zuco1:ZDN",
        task="SR",
        split="train",
    )

    assert len(result.rows) == 2
    assert result.rows[0]["text"] == "Alpha"
    assert result.rows[1]["text"] == "beta."
    assert result.audit["sentence_count"] == 1
    assert result.audit["row_count"] == 2


def test_zuco2_hdf5_references_feed_the_common_adapter(tmp_path: Path) -> None:
    path = tmp_path / "resultsYAC_NR.mat"
    with h5py.File(path, "w") as handle:
        refs = handle.create_group("#refs#")
        sentence_data = handle.create_group("sentenceData")
        sentence_text = refs.create_dataset(
            "sentence_text",
            data=np.array([[ord(char)] for char in "Alpha beta."], dtype=np.uint16),
        )
        sentence_text.attrs["MATLAB_class"] = np.bytes_(b"char")
        sentence_content = sentence_data.create_dataset(
            "content", shape=(1, 1), dtype=h5py.ref_dtype
        )
        sentence_content[0, 0] = sentence_text.ref

        words = refs.create_group("words")
        field_names = (
            "content",
            "GD",
            "TRT",
            "FFD",
            "nFixations",
            "TRT_t1",
            "TRT_t2",
            "TRT_a1",
            "TRT_a2",
            "TRT_b1",
            "TRT_b2",
        )
        field_datasets = {
            field: words.create_dataset(field, shape=(2, 1), dtype=h5py.ref_dtype)
            for field in field_names
        }
        for index, source in enumerate((word("Alpha"), word("beta."))):
            for field in field_names:
                value = source[field]
                if field == "content":
                    payload = np.array(
                        [[ord(char)] for char in str(value)], dtype=np.uint16
                    )
                    dataset = refs.create_dataset(f"{field}_{index}", data=payload)
                    dataset.attrs["MATLAB_class"] = np.bytes_(b"char")
                else:
                    dataset = refs.create_dataset(
                        f"{field}_{index}", data=np.atleast_2d(value)
                    )
                field_datasets[field][index, 0] = dataset.ref
        sentence_word = sentence_data.create_dataset(
            "word", shape=(1, 1), dtype=h5py.ref_dtype
        )
        sentence_word[0, 0] = words.ref

    result = adapt_zuco2_file(
        path,
        subject_id="zuco2:YAC",
        task="NR",
        split="test",
    )

    assert len(result.rows) == 2
    assert [row["text"] for row in result.rows] == ["Alpha", "beta."]
    assert result.rows[0]["theta_feature"] == pytest.approx(4.0)
    assert result.audit["sentence_count"] == 1
    assert result.audit["row_count"] == 2


def test_artifact_writer_preserves_identity_and_subject_splits(tmp_path: Path) -> None:
    train = adapt_sentence_words(
        subject_id="zuco1:ZDN",
        dataset_version="1.0",
        task="SR",
        sentence_id="0",
        sentence_text="Alpha beta.",
        words=[word("Alpha"), word("beta.")],
        split="train",
    )
    test = adapt_sentence_words(
        subject_id="zuco2:YAC",
        dataset_version="2.0",
        task="NR",
        sentence_id="0",
        sentence_text="Gamma delta.",
        words=[word("Gamma"), word("delta.")],
        split="test",
    )

    artifact = write_zuco_artifact([train, test], tmp_path / "prepared")

    table = pd.read_parquet(artifact.parquet_path)
    documents = json.loads(artifact.documents_path.read_text(encoding="utf-8"))
    audit = json.loads(artifact.audit_path.read_text(encoding="utf-8"))
    assert len(table) == 4
    assert audit["subject_splits"] == {"test": 1, "train": 1}
    assert audit["source_identity_failures"] == 0
    assert audit["output_sha256"] == "sha256:" + hashlib.sha256(
        artifact.parquet_path.read_bytes()
    ).hexdigest()
    for row in table.to_dict("records"):
        source = documents[row["document_id"]]
        assert source[row["start"] : row["end"]] == row["text"]


def test_artifact_writer_rejects_document_conflict(tmp_path: Path) -> None:
    first = adapt_sentence_words(
        subject_id="zuco1:ZDN",
        dataset_version="1.0",
        task="SR",
        sentence_id="0",
        sentence_text="Alpha",
        words=[word("Alpha")],
        split="train",
    )
    second = adapt_sentence_words(
        subject_id="zuco1:ZAB",
        dataset_version="1.0",
        task="SR",
        sentence_id="0",
        sentence_text="Gamma",
        words=[word("Gamma")],
        split="test",
    )

    conflicting = ZucoAdaptation(
        rows=second.rows,
        audit=second.audit,
        documents=((first.documents[0][0], "Gamma"),),
    )
    with pytest.raises(ValueError, match="document text conflict"):
        write_zuco_artifact([first, conflicting], tmp_path / "prepared")


def test_document_identity_survives_subject_sentence_order_corruption() -> None:
    first = adapt_sentence_words(
        subject_id="zuco1:ZAB",
        dataset_version="1.0",
        task="TSR",
        sentence_id="314",
        sentence_text="Henry Bolte was born in Ballarat.",
        words=[word("Henry"), word("Bolte"), word("was"), word("born"), word("in"), word("Ballarat.")],
        split="train",
    )
    corrupted = adapt_sentence_words(
        subject_id="zuco1:ZKB",
        dataset_version="1.0",
        task="TSR",
        sentence_id="314",
        sentence_text="He married Carolyn Bessette in 1996.",
        words=[word("He"), word("married"), word("Carolyn"), word("Bessette"), word("in"), word("1996.")],
        split="test",
    )

    assert first.rows[0]["document_id"] != corrupted.rows[0]["document_id"]
    assert first.rows[0]["sentence_id"] == "314"
    assert corrupted.rows[0]["sentence_id"] == "314"


def write_manifest(tmp_path: Path) -> tuple[Path, Path]:
    raw = tmp_path / "raw"
    raw.mkdir()
    payloads = {"zuco1/sample.mat": b"v1", "zuco2/sample.mat": b"v2"}
    files = []
    for index, (path, payload) in enumerate(payloads.items(), start=1):
        target = raw / path
        target.parent.mkdir()
        target.write_bytes(payload)
        files.append(
            {
                "release": path.split("/")[0],
                "osf_node": "q3zws" if "zuco1" in path else "2urht",
                "osf_file_id": f"file-{index}",
                "path": path,
                "bytes": len(payload),
                "sha256": "sha256:" + hashlib.sha256(payload).hexdigest(),
                "download_url": f"https://osf.io/download/file-{index}/",
                "role": "matlab_word_features",
            }
        )
    manifest = {
        "manifest_version": 1,
        "releases": {
            "zuco1": {"osf_node": "q3zws", "version": "1.0"},
            "zuco2": {"osf_node": "2urht", "version": "2.0"},
        },
        "license": "CC-BY-4.0",
        "source_files": files,
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path, raw


def test_manifest_verifies_osf_ids_hashes_and_both_releases(tmp_path: Path) -> None:
    path, raw = write_manifest(tmp_path)

    manifest = load_zuco_manifest(path, raw_root=raw)

    assert manifest.file_count == 2
    assert manifest.releases == ("zuco1", "zuco2")
    assert manifest.total_bytes == 4


def test_manifest_rejects_hash_mismatch(tmp_path: Path) -> None:
    path, raw = write_manifest(tmp_path)
    (raw / "zuco1/sample.mat").write_bytes(b"x1")

    with pytest.raises(ZucoManifestError, match="checksum mismatch"):
        load_zuco_manifest(path, raw_root=raw)


@pytest.mark.parametrize(
    "mutation,match",
    [
        (("license", "unknown"), "CC-BY-4.0"),
        (("release_version", "latest"), "release versions"),
        (("file_id", ""), "OSF file ID"),
        (("download_url", "http://example.com"), "download URL"),
        (("path", "../escape"), "unsafe source path"),
    ],
)
def test_manifest_rejects_unpinned_metadata(
    tmp_path: Path, mutation: tuple[str, str], match: str
) -> None:
    path, raw = write_manifest(tmp_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    field, value = mutation
    if field == "license":
        manifest["license"] = value
    elif field == "release_version":
        manifest["releases"]["zuco2"]["version"] = value
    elif field == "file_id":
        manifest["source_files"][0]["osf_file_id"] = value
    elif field == "download_url":
        manifest["source_files"][0]["download_url"] = value
    else:
        manifest["source_files"][0]["path"] = value
    path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ZucoManifestError, match=match):
        load_zuco_manifest(path, raw_root=raw)
