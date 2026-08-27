"""Deterministic global neural-style basis and corpus provenance tests."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
import synesthesia_research

from synesthesia_research.basis import (
    BASIS_VERSION,
    CorpusIntegrityError,
    TRIBE_CHECKPOINT_REVISION,
    TRIBE_SOURCE_REVISION,
    PredictionBatch,
    ReleaseEligibilityError,
    build_basis,
    discover_prediction_batches,
    validate_corpus_manifest,
    write_basis_artifact,
)


def test_package_root_preserves_lazy_basis_exports() -> None:
    assert synesthesia_research.build_basis is build_basis
    assert synesthesia_research.BASIS_VERSION == BASIS_VERSION


def batch(
    values: np.ndarray,
    *,
    real: bool,
    suffix: str = "a",
) -> PredictionBatch:
    return PredictionBatch(
        predictions=values,
        prediction_sha256=array_hash(values),
        source_revision=(TRIBE_SOURCE_REVISION if real else "fixture:source:v1"),
        checkpoint_revision=(
            TRIBE_CHECKPOINT_REVISION if real else "fixture:checkpoint:v1"
        ),
        is_real_inference=real,
        artifact_path=f"artifact-{suffix}",
    )


def array_hash(values: np.ndarray) -> str:
    buffer = io.BytesIO()
    np.save(buffer, values, allow_pickle=False)
    return "sha256:" + hashlib.sha256(buffer.getvalue()).hexdigest()


def random_values(seed: int = 3, rows: int = 12, columns: int = 32) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(rows, columns)).astype(np.float32)


def test_pca_basis_is_byte_deterministic() -> None:
    fixture = batch(random_values(), real=False)

    first = build_basis([fixture], seed=0, allow_fixture=True)
    second = build_basis([fixture], seed=0, allow_fixture=True)

    np.testing.assert_array_equal(first.components, second.components)
    np.testing.assert_array_equal(first.scaler_mean, second.scaler_mean)
    np.testing.assert_array_equal(first.scaler_scale, second.scaler_scale)
    np.testing.assert_array_equal(first.explained_variance, second.explained_variance)
    assert first.input_sha256 == second.input_sha256
    assert first.release_eligible is False
    assert first.fixture_padding_rows == 0


def test_basis_has_seven_orthonormal_components() -> None:
    result = build_basis(
        [batch(random_values(columns=20_484), real=True)], seed=0
    )

    assert result.components.shape == (7, 20_484)
    identity = result.components @ result.components.T
    np.testing.assert_allclose(identity, np.eye(7), atol=1e-6)
    assert result.explained_variance.shape == (7,)
    assert np.all(result.explained_variance >= 0)
    assert result.release_eligible is True


def test_release_basis_rejects_fixture_predictions() -> None:
    with pytest.raises(ReleaseEligibilityError, match="fixture predictions"):
        build_basis([batch(random_values(), real=False)])


def test_release_basis_rejects_mixed_real_and_fixture_inputs() -> None:
    with pytest.raises(ReleaseEligibilityError, match="fixture predictions"):
        build_basis(
            [
                batch(random_values(seed=1), real=True, suffix="a"),
                batch(random_values(seed=2), real=False, suffix="b"),
            ]
        )


def test_prediction_batch_rejects_fixture_revision_marked_real() -> None:
    values = random_values()
    with pytest.raises(ValueError, match="fixture provenance cannot be real"):
        PredictionBatch(
            predictions=values,
            prediction_sha256=array_hash(values),
            source_revision="fixture:source:v1",
            checkpoint_revision="fixture:checkpoint:v1",
            is_real_inference=True,
            artifact_path="bad-real",
        )


def test_prediction_batch_rejects_non_real_without_fixture_revisions() -> None:
    values = random_values()
    with pytest.raises(ValueError, match="non-real predictions require fixture"):
        PredictionBatch(
            predictions=values,
            prediction_sha256=array_hash(values),
            source_revision="real-source",
            checkpoint_revision="real-checkpoint",
            is_real_inference=False,
            artifact_path="bad-fixture",
        )


def test_release_basis_rejects_mixed_model_revisions() -> None:
    first = batch(random_values(columns=20_484), real=True, suffix="a")
    second_values = random_values(seed=4, columns=20_484)
    second = PredictionBatch(
        predictions=second_values,
        prediction_sha256=array_hash(second_values),
        source_revision="different-real-source",
        checkpoint_revision=first.checkpoint_revision,
        is_real_inference=True,
        artifact_path="different-revision",
    )

    with pytest.raises(ReleaseEligibilityError, match="one source and checkpoint revision"):
        build_basis([first, second])


def test_release_basis_requires_fsaverage5_feature_count() -> None:
    with pytest.raises(ReleaseEligibilityError, match="20,484 cortical features"):
        build_basis([batch(random_values(columns=32), real=True)])


def test_release_basis_requires_pinned_tribe_revisions() -> None:
    values = random_values(columns=20_484)
    unpinned = PredictionBatch(
        predictions=values,
        prediction_sha256=array_hash(values),
        source_revision="some-other-real-source",
        checkpoint_revision=TRIBE_CHECKPOINT_REVISION,
        is_real_inference=True,
        artifact_path="unpinned",
    )

    with pytest.raises(ReleaseEligibilityError, match="pinned TRIBE revisions"):
        build_basis([unpinned])


def test_explicit_fixture_basis_is_never_release_eligible() -> None:
    result = build_basis(
        [
            batch(random_values(seed=1), real=True, suffix="a"),
            batch(random_values(seed=2), real=False, suffix="b"),
        ],
        allow_fixture=True,
    )

    assert result.release_eligible is False
    assert result.model_modes == ("real", "fixture")


def test_fixture_basis_pads_fewer_than_seven_rows_deterministically() -> None:
    values = random_values(rows=6)

    result = build_basis([batch(values, real=False)], allow_fixture=True)

    assert result.components.shape == (7, values.shape[1])
    assert result.fixture_padding_rows == 1
    assert result.release_eligible is False


def test_real_basis_rejects_fewer_than_seven_rows() -> None:
    with pytest.raises(ReleaseEligibilityError, match="at least 7 real prediction rows"):
        build_basis([batch(random_values(rows=6), real=True)])


@pytest.mark.parametrize(
    "values,match",
    [
        (np.zeros(32, dtype=np.float32), "two-dimensional"),
        (np.zeros((0, 32), dtype=np.float32), "non-empty"),
        (np.zeros((8, 0), dtype=np.float32), "non-empty"),
        (np.zeros((8, 32), dtype=np.int32), "floating dtype"),
    ],
)
def test_prediction_batch_rejects_invalid_arrays(
    values: np.ndarray, match: str
) -> None:
    with pytest.raises((TypeError, ValueError), match=match):
        batch(values, real=False)


def test_prediction_batch_rejects_non_finite_values() -> None:
    values = random_values()
    values[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        batch(values, real=False)


def test_prediction_batch_rejects_hash_that_does_not_match_array() -> None:
    with pytest.raises(ValueError, match="prediction checksum mismatch"):
        PredictionBatch(
            predictions=random_values(),
            prediction_sha256="sha256:" + "0" * 64,
            source_revision="fixture:source:v1",
            checkpoint_revision="fixture:checkpoint:v1",
            is_real_inference=False,
            artifact_path="mismatch",
        )


def test_write_basis_artifact_emits_checksummed_arrays_and_manifest(
    tmp_path: Path,
) -> None:
    basis = build_basis([batch(random_values(), real=False)], allow_fixture=True)

    manifest = write_basis_artifact(
        basis,
        output_root=tmp_path,
        corpus_manifest_sha256="sha256:" + "c" * 64,
    )

    required = {
        "components.npy",
        "scaler_mean.npy",
        "scaler_scale.npy",
        "explained_variance.npy",
        "manifest.json",
        "checksums.json",
    }
    assert {path.name for path in tmp_path.iterdir()} == required
    assert manifest["basis_version"] == BASIS_VERSION
    assert manifest["release_eligible"] is False
    assert manifest["model_modes"] == ["fixture"]
    checksums = json.loads(
        (tmp_path / "checksums.json").read_text(encoding="utf-8")
    )
    for filename, expected in checksums.items():
        actual = "sha256:" + hashlib.sha256((tmp_path / filename).read_bytes()).hexdigest()
        assert actual == expected
    np.testing.assert_array_equal(
        np.load(tmp_path / "components.npy", allow_pickle=False), basis.components
    )


def write_corpus(tmp_path: Path, *, public_domain: bool = True) -> Path:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    text = "Exact public-domain source text.\n"
    (corpus / "book.txt").write_text(text, encoding="utf-8")
    digest = "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()
    manifest = {
        "manifest_version": 1,
        "passage_segmentation_version": "unicode-grapheme-v1",
        "documents": [
            {
                "document_id": "book",
                "title": "Book",
                "file": "book.txt",
                "source_url": "https://www.gutenberg.org/ebooks/1",
                "public_domain": public_domain,
                "license": "Public domain in the USA",
                "language": "en",
                "sha256": digest,
            }
        ],
    }
    path = corpus / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_corpus_manifest_validation_returns_canonical_hash(tmp_path: Path) -> None:
    path = write_corpus(tmp_path)

    validated = validate_corpus_manifest(path)

    assert validated.document_ids == ("book",)
    assert validated.passage_segmentation_version == "unicode-grapheme-v1"
    assert validated.manifest_sha256.startswith("sha256:")


def test_corpus_manifest_rejects_hash_mismatch(tmp_path: Path) -> None:
    path = write_corpus(tmp_path)
    (path.parent / "book.txt").write_text("tampered", encoding="utf-8")

    with pytest.raises(CorpusIntegrityError, match="checksum mismatch"):
        validate_corpus_manifest(path)


def test_corpus_manifest_rejects_non_public_domain_source(tmp_path: Path) -> None:
    path = write_corpus(tmp_path, public_domain=False)

    with pytest.raises(CorpusIntegrityError, match="public domain"):
        validate_corpus_manifest(path)


def test_corpus_manifest_rejects_unsafe_file_path(tmp_path: Path) -> None:
    path = write_corpus(tmp_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["documents"][0]["file"] = "../escape.txt"
    path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(CorpusIntegrityError, match="unsafe file path"):
        validate_corpus_manifest(path)


def test_discover_fixture_prediction_requires_explicit_allow_flag(
    tmp_path: Path,
) -> None:
    root = tmp_path / "predictions"
    root.mkdir()
    values = random_values(rows=8, columns=20_484)
    np.save(root / "frankenstein_predictions.npy", values, allow_pickle=False)

    with pytest.raises(ReleaseEligibilityError, match="fixture prediction file"):
        discover_prediction_batches(root)

    batches = discover_prediction_batches(root, allow_fixture=True)
    assert len(batches) == 1
    assert batches[0].is_real_inference is False
    assert batches[0].predictions.shape == (8, 20_484)
