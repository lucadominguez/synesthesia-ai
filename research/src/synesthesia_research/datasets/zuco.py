"""Pinned ZuCo 1.0/2.0 manifests and word-level feature adaptation."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

import h5py
import numpy as np
import pandas as pd
from synesthesia_contracts.segmentation import (
    TextSpan,
    assert_text_identity,
    spans_with_gaps,
)

from .roamm import assign_subject_splits

_ZUCO_RELEASES = {"zuco1": ("q3zws", "1.0"), "zuco2": ("2urht", "2.0")}
_ALLOWED_TASKS = {"1.0": {"SR", "NR", "TSR"}, "2.0": {"NR", "TSR"}}
_SHA256_PATTERN = re.compile(r"^sha256:[0-9a-f]{64}$")


class ZucoManifestError(ValueError):
    """Raised when a ZuCo OSF manifest or source payload is not pinned."""


@dataclass(frozen=True)
class ZucoSourceFile:
    release: str
    osf_node: str
    osf_file_id: str
    path: str
    bytes: int
    sha256: str
    download_url: str
    role: str


@dataclass(frozen=True)
class ZucoManifest:
    source_files: tuple[ZucoSourceFile, ...]

    @property
    def file_count(self) -> int:
        return len(self.source_files)

    @property
    def total_bytes(self) -> int:
        return sum(source.bytes for source in self.source_files)

    @property
    def releases(self) -> tuple[str, ...]:
        return tuple(sorted({source.release for source in self.source_files}))


@dataclass(frozen=True)
class ZucoAdaptation:
    rows: tuple[dict[str, object], ...]
    audit: dict[str, object]
    documents: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class ZucoPreparedArtifact:
    parquet_path: Path
    documents_path: Path
    audit_path: Path


def assign_zuco_subject_splits(subject_ids: Iterable[str]) -> dict[str, str]:
    return assign_subject_splits(subject_ids)


def adapt_sentence_words(
    *,
    subject_id: str,
    dataset_version: str,
    task: str,
    sentence_id: str,
    sentence_text: str,
    words: Sequence[Mapping[str, object]],
    split: str,
) -> ZucoAdaptation:
    if not isinstance(subject_id, str) or not subject_id:
        raise ValueError("subject_id must be non-empty")
    if dataset_version not in _ALLOWED_TASKS:
        raise ValueError("dataset_version must be 1.0 or 2.0")
    if task not in _ALLOWED_TASKS[dataset_version]:
        raise ValueError("task is invalid for this ZuCo release")
    if split not in {"train", "validation", "test"}:
        raise ValueError("split must be train, validation, or test")
    if not isinstance(sentence_id, str) or not sentence_id:
        raise ValueError("sentence_id must be non-empty")
    if not isinstance(sentence_text, str) or not sentence_text:
        raise ValueError("sentence_text must be non-empty")
    if not isinstance(words, Sequence) or not words:
        raise ValueError("words must be a non-empty sequence")

    spans: list[tuple[int, int, str, Mapping[str, object]]] = []
    cursor = 0
    for source in words:
        if not isinstance(source, Mapping):
            return _mismatch_result(len(words), "invalid_word_record")
        text = source.get("content")
        if not isinstance(text, str) or not text:
            return _mismatch_result(len(words), "invalid_word_text")
        start = sentence_text.find(text, cursor)
        if start < 0:
            return _mismatch_result(len(words), "source_text_mismatch")
        end = start + len(text)
        spans.append((start, end, text, source))
        cursor = end

    canonical_spans = [
        TextSpan(start=start, end=end, kind="word", text=text)
        for start, end, text, _source in spans
    ]
    try:
        assert_text_identity(
            sentence_text, spans_with_gaps(sentence_text, canonical_spans)
        )
    except ValueError:
        return _mismatch_result(len(words), "noncanonical_source_span")

    source_digest = hashlib.sha256(sentence_text.encode("utf-8")).hexdigest()
    document_id = f"zuco-{dataset_version}:{task}:sha256:{source_digest}"
    output: list[dict[str, object]] = []
    for start, end, text, source in spans:
        output.append(
            {
                "subject_id": subject_id,
                "dataset_version": dataset_version,
                "task": task,
                "document_id": document_id,
                "sentence_id": sentence_id,
                "start": start,
                "end": end,
                "text": text,
                "gaze_duration": _optional_scalar(source.get("GD")),
                "total_reading_time": _optional_scalar(source.get("TRT")),
                "first_fixation_duration": _optional_scalar(source.get("FFD")),
                "fixation_count": _optional_integer(source.get("nFixations")),
                "theta_feature": _band_feature(source, "t1", "t2"),
                "alpha_feature": _band_feature(source, "a1", "a2"),
                "beta_feature": _band_feature(source, "b1", "b2"),
                "split": split,
            }
        )
    return ZucoAdaptation(
        rows=tuple(output),
        audit={
            "source_words": len(words),
            "emitted_words": len(output),
            "dropped_words": 0,
            "dropped_by_reason": {},
            "subject_id": subject_id,
            "dataset_version": dataset_version,
            "task": task,
            "sentence_id": sentence_id,
            "split": split,
        },
        documents=((document_id, sentence_text),),
    )


def adapt_zuco1_sentences(
    sentences: Sequence[object],
    *,
    subject_id: str,
    task: str,
    split: str,
) -> ZucoAdaptation:
    rows: list[dict[str, object]] = []
    documents: dict[str, str] = {}
    dropped: dict[str, int] = {}
    fields = (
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
    for sentence_index, sentence in enumerate(sentences):
        sentence_text = getattr(sentence, "content", None)
        word_values = getattr(sentence, "word", None)
        if not isinstance(sentence_text, str) or word_values is None:
            dropped["invalid_sentence_struct"] = (
                dropped.get("invalid_sentence_struct", 0) + 1
            )
            continue
        words = [
            {field: getattr(word_value, field, None) for field in fields}
            for word_value in np.atleast_1d(word_values)
        ]
        adapted = adapt_sentence_words(
            subject_id=subject_id,
            dataset_version="1.0",
            task=task,
            sentence_id=str(sentence_index),
            sentence_text=sentence_text,
            words=words,
            split=split,
        )
        rows.extend(adapted.rows)
        documents.update(adapted.documents)
        reasons = adapted.audit.get("dropped_by_reason")
        if isinstance(reasons, dict):
            for reason, count in reasons.items():
                dropped[str(reason)] = dropped.get(str(reason), 0) + int(count)
    return ZucoAdaptation(
        rows=tuple(rows),
        audit={
            "dataset_version": "1.0",
            "task": task,
            "subject_id": subject_id,
            "sentence_count": len(sentences),
            "row_count": len(rows),
            "dropped_by_reason": dict(sorted(dropped.items())),
            "dropped_count": sum(dropped.values()),
            "split": split,
        },
        documents=tuple(sorted(documents.items())),
    )


def adapt_zuco2_file(
    path: str | Path,
    *,
    subject_id: str,
    task: str,
    split: str,
) -> ZucoAdaptation:
    rows: list[dict[str, object]] = []
    documents: dict[str, str] = {}
    dropped: dict[str, int] = {}
    fields = (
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
    with h5py.File(Path(path).expanduser().resolve(), "r") as handle:
        sentence_data = handle.get("sentenceData")
        if not isinstance(sentence_data, h5py.Group):
            raise ValueError("ZuCo 2.0 file lacks sentenceData struct")
        content_refs = sentence_data.get("content")
        word_refs = sentence_data.get("word")
        if not isinstance(content_refs, h5py.Dataset) or not isinstance(
            word_refs, h5py.Dataset
        ):
            raise ValueError("ZuCo 2.0 sentenceData fields are missing")
        sentence_count = content_refs.shape[0]
        if word_refs.shape[0] != sentence_count:
            raise ValueError("ZuCo 2.0 sentence fields have inconsistent lengths")
        for sentence_index in range(sentence_count):
            sentence_text = _hdf5_reference_value(
                handle, content_refs[sentence_index, 0]
            )
            word_object = handle[word_refs[sentence_index, 0]]
            if not isinstance(sentence_text, str) or not isinstance(
                word_object, h5py.Group
            ):
                dropped["invalid_sentence_struct"] = (
                    dropped.get("invalid_sentence_struct", 0) + 1
                )
                continue
            word_content = word_object.get("content")
            if not isinstance(word_content, h5py.Dataset):
                dropped["invalid_sentence_struct"] = (
                    dropped.get("invalid_sentence_struct", 0) + 1
                )
                continue
            words: list[dict[str, object]] = []
            for word_index in range(word_content.shape[0]):
                source: dict[str, object] = {}
                for field in fields:
                    references = word_object.get(field)
                    source[field] = (
                        _hdf5_reference_value(handle, references[word_index, 0])
                        if isinstance(references, h5py.Dataset)
                        else None
                    )
                words.append(source)
            adapted = adapt_sentence_words(
                subject_id=subject_id,
                dataset_version="2.0",
                task=task,
                sentence_id=str(sentence_index),
                sentence_text=sentence_text,
                words=words,
                split=split,
            )
            rows.extend(adapted.rows)
            documents.update(adapted.documents)
            reasons = adapted.audit.get("dropped_by_reason")
            if isinstance(reasons, dict):
                for reason, count in reasons.items():
                    dropped[str(reason)] = dropped.get(str(reason), 0) + int(count)
    return ZucoAdaptation(
        rows=tuple(rows),
        audit={
            "dataset_version": "2.0",
            "task": task,
            "subject_id": subject_id,
            "sentence_count": sentence_count,
            "row_count": len(rows),
            "dropped_by_reason": dict(sorted(dropped.items())),
            "dropped_count": sum(dropped.values()),
            "split": split,
        },
        documents=tuple(sorted(documents.items())),
    )


def load_zuco_manifest(
    path: str | Path, *, raw_root: str | Path | None = None
) -> ZucoManifest:
    manifest_path = Path(path).expanduser().resolve()
    try:
        parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ZucoManifestError("manifest is not valid JSON") from exc
    if not isinstance(parsed, dict):
        raise ZucoManifestError("manifest root must be an object")
    if parsed.get("license") != "CC-BY-4.0":
        raise ZucoManifestError("license must be CC-BY-4.0")
    releases = parsed.get("releases")
    if not isinstance(releases, dict):
        raise ZucoManifestError("releases must be an object")
    for release, (node, version) in _ZUCO_RELEASES.items():
        metadata = releases.get(release)
        if (
            not isinstance(metadata, dict)
            or metadata.get("osf_node") != node
            or metadata.get("version") != version
        ):
            raise ZucoManifestError("release versions and OSF nodes must be pinned")

    file_values = parsed.get("source_files")
    if not isinstance(file_values, list) or not file_values:
        raise ZucoManifestError("source_files must be non-empty")
    sources: list[ZucoSourceFile] = []
    seen_ids: set[tuple[str, str]] = set()
    seen_paths: set[str] = set()
    for value in file_values:
        if not isinstance(value, dict):
            raise ZucoManifestError("source file must be an object")
        release = value.get("release")
        if release not in _ZUCO_RELEASES:
            raise ZucoManifestError("source release is invalid")
        expected_node = _ZUCO_RELEASES[str(release)][0]
        node = value.get("osf_node")
        if node != expected_node:
            raise ZucoManifestError("source OSF node does not match release")
        file_id = value.get("osf_file_id")
        if not isinstance(file_id, str) or not file_id:
            raise ZucoManifestError("OSF file ID must be non-empty")
        identity = (str(node), file_id)
        if identity in seen_ids:
            raise ZucoManifestError("duplicate OSF file ID")
        seen_ids.add(identity)
        relative = value.get("path")
        if not isinstance(relative, str):
            raise ZucoManifestError("source path must be a string")
        pure = PurePosixPath(relative)
        if pure.is_absolute() or ".." in pure.parts or relative in seen_paths:
            raise ZucoManifestError(f"unsafe source path: {relative}")
        seen_paths.add(relative)
        size = value.get("bytes")
        if type(size) is not int or size < 1:
            raise ZucoManifestError(f"invalid source size: {relative}")
        digest = value.get("sha256")
        if not isinstance(digest, str) or not _SHA256_PATTERN.fullmatch(digest):
            raise ZucoManifestError(f"invalid source checksum: {relative}")
        download_url = value.get("download_url")
        if not isinstance(download_url, str):
            raise ZucoManifestError("download URL must be HTTPS OSF")
        parsed_url = urlparse(download_url)
        if parsed_url.scheme != "https" or parsed_url.netloc not in {
            "osf.io",
            "files.osf.io",
            "files.de-1.osf.io",
        }:
            raise ZucoManifestError("download URL must be HTTPS OSF")
        role = value.get("role")
        if not isinstance(role, str) or not role:
            raise ZucoManifestError("source role must be non-empty")
        sources.append(
            ZucoSourceFile(
                release=str(release),
                osf_node=str(node),
                osf_file_id=file_id,
                path=relative,
                bytes=size,
                sha256=digest,
                download_url=download_url,
                role=role,
            )
        )
    if {source.release for source in sources} != set(_ZUCO_RELEASES):
        raise ZucoManifestError("source files must include both releases")

    if raw_root is not None:
        root = Path(raw_root).expanduser().resolve()
        for source in sources:
            source_path = root / source.path
            if not source_path.is_file() or source_path.is_symlink():
                raise ZucoManifestError(f"source file missing: {source.path}")
            if source_path.stat().st_size != source.bytes:
                raise ZucoManifestError(f"size mismatch: {source.path}")
            if _sha256_file(source_path) != source.sha256:
                raise ZucoManifestError(f"checksum mismatch: {source.path}")
    return ZucoManifest(source_files=tuple(sources))


def write_zuco_artifact(
    adaptations: Sequence[ZucoAdaptation], output_root: str | Path
) -> ZucoPreparedArtifact:
    if not adaptations:
        raise ValueError("adaptations must be non-empty")
    rows: list[dict[str, object]] = []
    documents: dict[str, str] = {}
    subject_splits: dict[str, str] = {}
    dropped_by_reason: Counter[str] = Counter()
    for adaptation in adaptations:
        for document_id, source_text in adaptation.documents:
            existing = documents.get(document_id)
            if existing is not None and existing != source_text:
                raise ValueError(f"document text conflict: {document_id}")
            documents[document_id] = source_text
        reasons = adaptation.audit.get("dropped_by_reason")
        if isinstance(reasons, dict):
            for reason, count in reasons.items():
                dropped_by_reason[str(reason)] += int(count)
        for row in adaptation.rows:
            document_id = row.get("document_id")
            start = row.get("start")
            end = row.get("end")
            text = row.get("text")
            subject_id = row.get("subject_id")
            split = row.get("split")
            if (
                not isinstance(document_id, str)
                or document_id not in documents
                or type(start) is not int
                or type(end) is not int
                or not isinstance(text, str)
                or documents[document_id][start:end] != text
            ):
                raise ValueError("source identity verification failed")
            if not isinstance(subject_id, str) or split not in {
                "train",
                "validation",
                "test",
            }:
                raise ValueError("invalid subject split")
            previous_split = subject_splits.get(subject_id)
            if previous_split is not None and previous_split != split:
                raise ValueError(f"subject crosses splits: {subject_id}")
            subject_splits[subject_id] = str(split)
            rows.append(dict(row))
    if not rows:
        raise ValueError("adaptations emitted no rows")

    table = pd.DataFrame(rows).sort_values(
        ["dataset_version", "task", "document_id", "start", "subject_id"],
        kind="stable",
    )
    root = Path(output_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    parquet_path = root / "zuco_training.parquet"
    documents_path = root / "documents.json"
    audit_path = root / "audit.json"
    _write_parquet_atomic(table, parquet_path)
    documents_bytes = (
        json.dumps(dict(sorted(documents.items())), indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    _write_bytes_atomic(documents_path, documents_bytes)
    output_digest = _sha256_file(parquet_path)
    audit = {
        "dataset": "ZuCo",
        "releases": sorted(table["dataset_version"].unique().tolist()),
        "tasks": sorted(table["task"].unique().tolist()),
        "row_count": len(table),
        "subject_count": len(subject_splits),
        "document_count": len(documents),
        "subject_splits": dict(sorted(Counter(subject_splits.values()).items())),
        "dropped_by_reason": dict(sorted(dropped_by_reason.items())),
        "dropped_count": sum(dropped_by_reason.values()),
        "source_identity_failures": 0,
        "missing_values": {
            column: int(table[column].isna().sum())
            for column in (
                "gaze_duration",
                "total_reading_time",
                "first_fixation_duration",
                "fixation_count",
                "theta_feature",
                "alpha_feature",
                "beta_feature",
            )
        },
        "output_bytes": parquet_path.stat().st_size,
        "output_sha256": output_digest,
        "documents_sha256": "sha256:" + hashlib.sha256(documents_bytes).hexdigest(),
    }
    _write_bytes_atomic(
        audit_path,
        (json.dumps(audit, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    return ZucoPreparedArtifact(
        parquet_path=parquet_path,
        documents_path=documents_path,
        audit_path=audit_path,
    )


def _write_parquet_atomic(table: pd.DataFrame, target: Path) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".parquet", dir=target.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        table.to_parquet(temporary, index=False)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def _write_bytes_atomic(target: Path, payload: bytes) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", dir=target.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def _mismatch_result(word_count: int, reason: str) -> ZucoAdaptation:
    return ZucoAdaptation(
        rows=(),
        audit={
            "source_words": word_count,
            "emitted_words": 0,
            "dropped_words": word_count,
            "dropped_by_reason": {reason: word_count},
        },
    )


def _hdf5_reference_value(handle: h5py.File, reference: object) -> object:
    if not reference:
        return None
    target = handle[reference]
    if not isinstance(target, h5py.Dataset):
        return None
    values = np.asarray(target[()])
    matlab_class = target.attrs.get("MATLAB_class")
    if matlab_class in {b"char", np.bytes_(b"char")}:
        return "".join(
            chr(int(code)) for code in values.flatten(order="F") if int(code) != 0
        )
    return values


def _optional_scalar(value: object) -> float | None:
    if value is None:
        return None
    try:
        array = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    finite = array[np.isfinite(array)]
    if finite.size != 1:
        return None
    return float(finite[0])


def _optional_integer(value: object) -> int | None:
    scalar = _optional_scalar(value)
    if scalar is None or not scalar.is_integer() or scalar < 0:
        return None
    return int(scalar)


def _band_feature(source: Mapping[str, object], first: str, second: str) -> float | None:
    values: list[np.ndarray] = []
    for field in (f"TRT_{first}", f"TRT_{second}"):
        value = source.get(field)
        try:
            array = np.asarray(value, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError):
            continue
        finite = array[np.isfinite(array)]
        if finite.size:
            values.append(finite)
    if not values:
        return None
    return float(np.concatenate(values).mean())


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


__all__ = [
    "ZucoAdaptation",
    "ZucoManifest",
    "ZucoManifestError",
    "ZucoPreparedArtifact",
    "ZucoSourceFile",
    "adapt_sentence_words",
    "adapt_zuco1_sentences",
    "adapt_zuco2_file",
    "assign_zuco_subject_splits",
    "load_zuco_manifest",
    "write_zuco_artifact",
]
