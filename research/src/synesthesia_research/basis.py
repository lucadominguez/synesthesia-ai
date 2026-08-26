"""Deterministic seven-component neural-style PCA basis tooling."""

from __future__ import annotations

import hashlib
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import cast
from urllib.parse import urlparse

import numpy as np
import sklearn
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

BASIS_VERSION = "neural-style-pca-1.0.0"
TRIBE_SOURCE_REVISION = "af58661791a351a448a489042a28f6c37e1c14b7"
TRIBE_CHECKPOINT_REVISION = "hf:f894e783020944dcd96e5568550afe2aa9743f9f"
_SHA256_PREFIX = "sha256:"


class ReleaseEligibilityError(ValueError):
    """Raised when fixture or insufficient data is used for a release basis."""


class CorpusIntegrityError(ValueError):
    """Raised when public-domain corpus provenance does not verify."""


@dataclass(frozen=True)
class PredictionBatch:
    predictions: np.ndarray
    prediction_sha256: str
    source_revision: str
    checkpoint_revision: str
    is_real_inference: bool
    artifact_path: str

    def __post_init__(self) -> None:
        if not isinstance(self.predictions, np.ndarray):
            raise TypeError("predictions must be a NumPy ndarray")
        if self.predictions.ndim != 2:
            raise ValueError("predictions must be two-dimensional")
        if self.predictions.shape[0] < 1 or self.predictions.shape[1] < 1:
            raise ValueError("predictions must be non-empty")
        if not np.issubdtype(self.predictions.dtype, np.floating):
            raise TypeError("predictions must use a floating dtype")
        if not np.isfinite(self.predictions).all():
            raise ValueError("predictions must contain only finite values")
        _validate_sha256("prediction_sha256", self.prediction_sha256)
        if _sha256(_npy_bytes(self.predictions)) != self.prediction_sha256:
            raise ValueError("prediction checksum mismatch")
        for field_name in (
            "source_revision",
            "checkpoint_revision",
            "artifact_path",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
        if type(self.is_real_inference) is not bool:
            raise TypeError("is_real_inference must be a boolean")
        source_is_fixture = "fixture" in self.source_revision.lower()
        checkpoint_is_fixture = "fixture" in self.checkpoint_revision.lower()
        if self.is_real_inference and (source_is_fixture or checkpoint_is_fixture):
            raise ValueError("fixture provenance cannot be real inference")
        if not self.is_real_inference and not (
            source_is_fixture and checkpoint_is_fixture
        ):
            raise ValueError("non-real predictions require fixture revisions")
        owned = np.array(self.predictions, copy=True, order="C")
        owned.setflags(write=False)
        object.__setattr__(self, "predictions", owned)


@dataclass(frozen=True)
class NeuralStyleBasis:
    components: np.ndarray
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    explained_variance: np.ndarray
    input_sha256: str
    release_eligible: bool
    model_modes: tuple[str, ...]
    fixture_padding_rows: int
    seed: int
    sample_count: int
    feature_count: int


@dataclass(frozen=True)
class ValidatedCorpus:
    manifest_path: Path
    manifest_sha256: str
    document_ids: tuple[str, ...]
    passage_segmentation_version: str


def build_basis(
    batches: list[PredictionBatch] | tuple[PredictionBatch, ...],
    *,
    seed: int = 0,
    allow_fixture: bool = False,
) -> NeuralStyleBasis:
    """Fit a deterministic seven-component standardized PCA basis."""

    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    if type(allow_fixture) is not bool:
        raise TypeError("allow_fixture must be a boolean")
    if not isinstance(batches, (list, tuple)) or not batches:
        raise ValueError("at least one prediction batch is required")
    if not all(isinstance(item, PredictionBatch) for item in batches):
        raise TypeError("all batches must be PredictionBatch instances")

    model_modes = tuple(
        dict.fromkeys("real" if item.is_real_inference else "fixture" for item in batches)
    )
    has_fixture = any(not item.is_real_inference for item in batches)
    if has_fixture and not allow_fixture:
        raise ReleaseEligibilityError(
            "release basis rejects fixture predictions; pass allow_fixture only for tests"
        )

    ordered = sorted(
        batches,
        key=lambda item: (item.artifact_path, item.prediction_sha256),
    )
    feature_counts = {item.predictions.shape[1] for item in ordered}
    if len(feature_counts) != 1:
        raise ValueError("prediction batches must share one feature count")
    matrix = np.concatenate([item.predictions for item in ordered], axis=0).astype(
        np.float64, copy=False
    )
    original_rows = matrix.shape[0]
    fixture_padding_rows = 0
    if not has_fixture and original_rows < 7:
        raise ReleaseEligibilityError(
            "release basis requires at least 7 real prediction rows"
        )
    if not has_fixture and matrix.shape[1] != 20_484:
        raise ReleaseEligibilityError(
            "release basis requires exactly 20,484 cortical features"
        )
    if not has_fixture and (
        len({item.source_revision for item in ordered}) != 1
        or len({item.checkpoint_revision for item in ordered}) != 1
    ):
        raise ReleaseEligibilityError(
            "release basis requires one source and checkpoint revision"
        )
    if not has_fixture and (
        ordered[0].source_revision != TRIBE_SOURCE_REVISION
        or ordered[0].checkpoint_revision != TRIBE_CHECKPOINT_REVISION
    ):
        raise ReleaseEligibilityError(
            "release basis requires the pinned TRIBE revisions"
        )
    if original_rows < 7:
        if not allow_fixture or not has_fixture:
            raise ReleaseEligibilityError(
                "release basis requires at least 7 real prediction rows"
            )
        fixture_padding_rows = 7 - original_rows
        ramp = np.linspace(-1.0, 1.0, matrix.shape[1], dtype=np.float64)
        mean = matrix.mean(axis=0)
        padding = np.stack(
            [mean + (index + 1) * 1e-6 * ramp for index in range(fixture_padding_rows)]
        )
        matrix = np.concatenate([matrix, padding], axis=0)

    scaler = StandardScaler(copy=True, with_mean=True, with_std=True)
    standardized = scaler.fit_transform(matrix)
    pca = PCA(n_components=7, svd_solver="full", random_state=seed)
    pca.fit(standardized)
    components = np.array(pca.components_, dtype=np.float64, copy=True, order="C")
    for index, component in enumerate(components):
        anchor = int(np.argmax(np.abs(component)))
        if component[anchor] < 0:
            components[index] *= -1.0

    input_descriptor = [
        {
            "artifact_path": item.artifact_path,
            "prediction_sha256": item.prediction_sha256,
            "source_revision": item.source_revision,
            "checkpoint_revision": item.checkpoint_revision,
            "is_real_inference": item.is_real_inference,
            "shape": list(item.predictions.shape),
            "dtype": str(item.predictions.dtype),
        }
        for item in ordered
    ]
    input_sha256 = _sha256(_json_bytes(input_descriptor))
    release_eligible = not has_fixture and fixture_padding_rows == 0
    return NeuralStyleBasis(
        components=_readonly(components),
        scaler_mean=_readonly(np.asarray(scaler.mean_, dtype=np.float64)),
        scaler_scale=_readonly(np.asarray(scaler.scale_, dtype=np.float64)),
        explained_variance=_readonly(
            np.asarray(pca.explained_variance_, dtype=np.float64)
        ),
        input_sha256=input_sha256,
        release_eligible=release_eligible,
        model_modes=model_modes,
        fixture_padding_rows=fixture_padding_rows,
        seed=seed,
        sample_count=original_rows,
        feature_count=matrix.shape[1],
    )


def write_basis_artifact(
    basis: NeuralStyleBasis,
    *,
    output_root: str | Path,
    corpus_manifest_sha256: str,
) -> dict[str, object]:
    if not isinstance(basis, NeuralStyleBasis):
        raise TypeError("basis must be NeuralStyleBasis")
    _validate_sha256("corpus_manifest_sha256", corpus_manifest_sha256)
    root = Path(output_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    arrays = {
        "components.npy": _npy_bytes(basis.components),
        "scaler_mean.npy": _npy_bytes(basis.scaler_mean),
        "scaler_scale.npy": _npy_bytes(basis.scaler_scale),
        "explained_variance.npy": _npy_bytes(basis.explained_variance),
    }
    manifest: dict[str, object] = {
        "artifact_format_version": 1,
        "basis_version": BASIS_VERSION,
        "release_eligible": basis.release_eligible,
        "model_modes": list(basis.model_modes),
        "fixture_padding_rows": basis.fixture_padding_rows,
        "seed": basis.seed,
        "sample_count": basis.sample_count,
        "feature_count": basis.feature_count,
        "input_sha256": basis.input_sha256,
        "corpus_manifest_sha256": corpus_manifest_sha256,
        "numpy_version": np.__version__,
        "scikit_learn_version": sklearn.__version__,
        "arrays": {
            filename: {"sha256": _sha256(payload), "bytes": len(payload)}
            for filename, payload in arrays.items()
        },
    }
    payloads = dict(arrays)
    payloads["manifest.json"] = _json_bytes(manifest)
    for filename, payload in payloads.items():
        (root / filename).write_bytes(payload)
    checksums = {filename: _sha256(payload) for filename, payload in payloads.items()}
    (root / "checksums.json").write_bytes(_json_bytes(checksums))
    return manifest


def validate_corpus_manifest(path: str | Path) -> ValidatedCorpus:
    manifest_path = Path(path).expanduser().resolve()
    try:
        raw = manifest_path.read_bytes()
        manifest = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CorpusIntegrityError("corpus manifest is not valid JSON") from exc
    if not isinstance(manifest, dict):
        raise CorpusIntegrityError("corpus manifest root must be an object")
    segmentation_version = manifest.get("passage_segmentation_version")
    if not isinstance(segmentation_version, str) or not segmentation_version:
        raise CorpusIntegrityError("passage segmentation version is required")
    documents = manifest.get("documents")
    if not isinstance(documents, list) or not documents:
        raise CorpusIntegrityError("corpus manifest requires documents")

    document_ids: list[str] = []
    seen: set[str] = set()
    for index, document in enumerate(documents):
        if not isinstance(document, dict):
            raise CorpusIntegrityError(f"document {index} must be an object")
        document_id = document.get("document_id")
        if not isinstance(document_id, str) or not document_id or document_id in seen:
            raise CorpusIntegrityError("document IDs must be non-empty and unique")
        seen.add(document_id)
        document_ids.append(document_id)
        file_value = document.get("file")
        if not isinstance(file_value, str):
            raise CorpusIntegrityError("document file must be a string")
        pure = PurePosixPath(file_value)
        if pure.is_absolute() or ".." in pure.parts or pure.name != file_value:
            raise CorpusIntegrityError("document has unsafe file path")
        source_url = document.get("source_url")
        if (
            not isinstance(source_url, str)
            or urlparse(source_url).scheme != "https"
            or not urlparse(source_url).netloc
        ):
            raise CorpusIntegrityError("document source URL must be HTTPS")
        if document.get("public_domain") is not True:
            raise CorpusIntegrityError("all corpus documents must be public domain")
        for required in ("title", "license", "language"):
            value = document.get(required)
            if not isinstance(value, str) or not value:
                raise CorpusIntegrityError(f"document {required} is required")
        expected_hash = document.get("sha256")
        if not isinstance(expected_hash, str):
            raise CorpusIntegrityError("document sha256 is required")
        _validate_sha256("document sha256", expected_hash, CorpusIntegrityError)
        document_path = manifest_path.parent / file_value
        try:
            content = document_path.read_bytes()
            decoded = content.decode("utf-8")
        except (OSError, UnicodeError) as exc:
            raise CorpusIntegrityError(f"cannot read corpus file: {file_value}") from exc
        if not decoded:
            raise CorpusIntegrityError(f"corpus file is empty: {file_value}")
        if _sha256(content) != expected_hash:
            raise CorpusIntegrityError(f"checksum mismatch: {file_value}")

    return ValidatedCorpus(
        manifest_path=manifest_path,
        manifest_sha256=_sha256(raw),
        document_ids=tuple(document_ids),
        passage_segmentation_version=segmentation_version,
    )


def discover_prediction_batches(
    root: str | Path, *, allow_fixture: bool = False
) -> list[PredictionBatch]:
    prediction_root = Path(root).expanduser().resolve()
    if not prediction_root.is_dir():
        raise FileNotFoundError(f"prediction root not found: {prediction_root}")
    batches: list[PredictionBatch] = []
    for manifest_path in sorted(prediction_root.rglob("manifest.json")):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if not isinstance(manifest, dict) or manifest.get("format_version") != "prediction-artifact-v1":
            continue
        prediction_path = manifest_path.parent / "predictions.npy"
        payload = prediction_path.read_bytes()
        files = manifest.get("files")
        if not isinstance(files, dict):
            raise ValueError(f"prediction manifest lacks files: {manifest_path}")
        metadata = files.get("predictions.npy")
        if not isinstance(metadata, dict) or metadata.get("sha256") != _sha256(payload):
            raise ValueError(f"prediction checksum mismatch: {prediction_path}")
        is_real = manifest.get("is_real_inference")
        if type(is_real) is not bool:
            raise ValueError(f"prediction manifest has invalid model mode: {manifest_path}")
        if not is_real and not allow_fixture:
            raise ReleaseEligibilityError(f"fixture prediction file rejected: {prediction_path}")
        values = _load_prediction_array(prediction_path)
        batches.append(
            PredictionBatch(
                predictions=values,
                prediction_sha256=cast(str, manifest.get("prediction_sha256")),
                source_revision=cast(str, manifest.get("tribe_source_revision")),
                checkpoint_revision=cast(str, manifest.get("checkpoint_revision")),
                is_real_inference=is_real,
                artifact_path=str(manifest_path.parent),
            )
        )

    if not batches:
        for prediction_path in sorted(prediction_root.glob("*_predictions.npy")):
            if not allow_fixture:
                raise ReleaseEligibilityError(
                    f"fixture prediction file rejected: {prediction_path}"
                )
            payload = prediction_path.read_bytes()
            batches.append(
                PredictionBatch(
                    predictions=_load_prediction_array(prediction_path),
                    prediction_sha256=_sha256(payload),
                    source_revision="fixture:legacy-prediction:v1",
                    checkpoint_revision="fixture:legacy-checkpoint:v1",
                    is_real_inference=False,
                    artifact_path=str(prediction_path),
                )
            )
    if not batches:
        raise FileNotFoundError(f"no prediction artifacts found: {prediction_root}")
    return batches


def _load_prediction_array(path: Path) -> np.ndarray:
    try:
        values = np.load(path, allow_pickle=False)
    except (OSError, ValueError, EOFError) as exc:
        raise ValueError(f"invalid pickle-free prediction array: {path}") from exc
    return values


def _readonly(values: np.ndarray) -> np.ndarray:
    owned = np.array(values, copy=True, order="C")
    owned.setflags(write=False)
    return owned


def _npy_bytes(values: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, values, allow_pickle=False)
    return buffer.getvalue()


def _json_bytes(value: object) -> bytes:
    return (
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")


def _sha256(payload: bytes) -> str:
    return _SHA256_PREFIX + hashlib.sha256(payload).hexdigest()


def _validate_sha256(
    field_name: str,
    value: object,
    error_type: type[ValueError] = ValueError,
) -> None:
    if (
        not isinstance(value, str)
        or not value.startswith(_SHA256_PREFIX)
        or len(value) != len(_SHA256_PREFIX) + 64
        or any(character not in "0123456789abcdef" for character in value[7:])
    ):
        raise error_type(f"{field_name} must use sha256:<64 lowercase hex>")


__all__ = [
    "BASIS_VERSION",
    "TRIBE_CHECKPOINT_REVISION",
    "TRIBE_SOURCE_REVISION",
    "CorpusIntegrityError",
    "NeuralStyleBasis",
    "PredictionBatch",
    "ReleaseEligibilityError",
    "ValidatedCorpus",
    "build_basis",
    "discover_prediction_batches",
    "validate_corpus_manifest",
    "write_basis_artifact",
]
