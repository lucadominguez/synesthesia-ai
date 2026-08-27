"""ROAMM manifest validation and exact word-span adaptation."""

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

import pandas as pd

ROAMM_DATASET_ID = "ds007629"
ROAMM_VERSION = "1.1.0"
ROAMM_DOI = "10.18112/openneuro.ds007629.v1.1.0"
ROAMM_LICENSE = "CC0-1.0"
_SHA256_PATTERN = re.compile(r"^sha256:[0-9a-f]{64}$")
_REVISION_PATTERN = re.compile(r"^[0-9a-f]{40}$")


class ManifestIntegrityError(ValueError):
    """Raised when pinned ROAMM metadata or source bytes do not verify."""


@dataclass(frozen=True)
class ManifestSourceFile:
    path: str
    bytes: int
    sha256: str
    role: str


@dataclass(frozen=True)
class RoammManifest:
    dataset_id: str
    dataset_version: str
    doi: str
    license: str
    datalad_revision: str
    git_annex_revision: str
    code_revision: str
    source_files: tuple[ManifestSourceFile, ...]
    known_missing_targets: tuple[str, ...]

    @property
    def source_file_count(self) -> int:
        return len(self.source_files)

    @property
    def total_bytes(self) -> int:
        return sum(item.bytes for item in self.source_files)


@dataclass(frozen=True)
class SourceWord:
    key: str
    text: str
    coordinate_text: str
    start: int
    end: int
    page: int
    sentence_id: str


@dataclass(frozen=True)
class StoryDocument:
    document_id: str
    text: str
    words: dict[str, SourceWord]


@dataclass(frozen=True)
class RoammAdaptation:
    rows: tuple[dict[str, object], ...]
    audit: dict[str, object]


def assign_subject_split(subject_id: str) -> str:
    if not isinstance(subject_id, str) or not subject_id.strip():
        raise ValueError("subject_id must be a non-empty string")
    bucket = int(hashlib.sha256(subject_id.encode("utf-8")).hexdigest()[:8], 16) % 10
    if bucket == 0:
        return "test"
    if bucket == 1:
        return "validation"
    return "train"


def assign_subject_splits(subject_ids: Iterable[str]) -> dict[str, str]:
    unique = set(subject_ids)
    if not unique:
        raise ValueError("subject cohort must be non-empty")
    if not all(isinstance(subject, str) and subject.strip() for subject in unique):
        raise ValueError("all subject IDs must be non-empty strings")
    ordered = sorted(
        unique,
        key=lambda subject: (
            hashlib.sha256(subject.encode("utf-8")).hexdigest(),
            subject,
        ),
    )
    count = len(ordered)
    if count == 1:
        return {ordered[0]: "train"}
    if count == 2:
        return {ordered[0]: "test", ordered[1]: "train"}
    held_out = max(1, round(count * 0.1))
    held_out = min(held_out, (count - 1) // 2)
    test = set(ordered[:held_out])
    validation = set(ordered[held_out : held_out * 2])
    return {
        subject: (
            "test"
            if subject in test
            else "validation"
            if subject in validation
            else "train"
        )
        for subject in sorted(unique)
    }


def build_story_document(
    document_id: str, coordinate_rows: Sequence[Mapping[str, object]]
) -> StoryDocument:
    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("document_id must be a non-empty string")
    if not isinstance(coordinate_rows, Sequence) or not coordinate_rows:
        raise ValueError("coordinate rows must be non-empty")

    sentence_order: list[str] = []
    sentences: dict[str, str] = {}
    rows_by_sentence: dict[str, list[Mapping[str, object]]] = {}
    for row in coordinate_rows:
        if not isinstance(row, Mapping):
            raise TypeError("coordinate row must be a mapping")
        sentence_id = _required_string(row, "sentence_id")
        sentence = _required_string(row, "sentence")
        if sentence_id in sentences and sentences[sentence_id] != sentence:
            raise ValueError(f"conflicting sentence text for {sentence_id}")
        if sentence_id not in sentences:
            sentences[sentence_id] = sentence
            sentence_order.append(sentence_id)
            rows_by_sentence[sentence_id] = []
        rows_by_sentence[sentence_id].append(row)

    sentence_starts: dict[str, int] = {}
    parts: list[str] = []
    cursor = 0
    for sentence_id in sentence_order:
        sentence_starts[sentence_id] = cursor
        sentence = sentences[sentence_id]
        parts.append(sentence)
        cursor += len(sentence) + 1
    document_text = "\n".join(parts)

    words: dict[str, SourceWord] = {}
    for sentence_id in sentence_order:
        sentence = sentences[sentence_id]
        sentence_cursor = 0
        for row in rows_by_sentence[sentence_id]:
            key = _required_string(row, "word_key")
            if key in words:
                raise ValueError(f"duplicate word key: {key}")
            coordinate_value = row.get("words")
            if coordinate_value == "":
                continue
            if not isinstance(coordinate_value, str):
                raise ValueError("words must be a string")
            coordinate_text = coordinate_value
            location = _locate_coordinate_token(
                sentence, coordinate_text, sentence_cursor
            )
            if location is None:
                raise ValueError(f"cannot map word {key} into sentence {sentence_id}")
            local_start, local_end = location
            sentence_cursor = local_end
            start = sentence_starts[sentence_id] + local_start
            end = sentence_starts[sentence_id] + local_end
            source_text = sentence[local_start:local_end]
            page = _integer_value(row.get("page"), "page")
            words[key] = SourceWord(
                key=key,
                text=source_text,
                coordinate_text=coordinate_text,
                start=start,
                end=end,
                page=page,
                sentence_id=sentence_id,
            )
    return StoryDocument(document_id=document_id, text=document_text, words=words)


def load_coordinate_rows(path: str | Path) -> list[dict[str, object]]:
    coordinate_path = Path(path).expanduser().resolve()
    if not coordinate_path.is_file() or coordinate_path.is_symlink():
        raise FileNotFoundError(f"coordinate file missing or unsafe: {coordinate_path}")
    frame = pd.read_csv(coordinate_path, keep_default_na=False)
    return frame.to_dict(orient="records")


def adapt_fixations(
    fixation_rows: Sequence[Mapping[str, object]],
    *,
    subject_id: str,
    documents: Mapping[str, StoryDocument],
    split: str | None = None,
) -> RoammAdaptation:
    if not isinstance(subject_id, str) or not subject_id.strip():
        raise ValueError("subject_id must be a non-empty string")
    if not isinstance(documents, Mapping) or not documents:
        raise ValueError("documents must be a non-empty mapping")
    dropped: Counter[str] = Counter()
    output: list[dict[str, object]] = []
    assigned_split = assign_subject_split(subject_id) if split is None else split
    if assigned_split not in {"train", "validation", "test"}:
        raise ValueError("split must be train, validation, or test")

    for row in fixation_rows:
        if not isinstance(row, Mapping):
            dropped["invalid_row"] += 1
            continue
        story_name = row.get("story_name")
        if not isinstance(story_name, str) or story_name not in documents:
            dropped["unknown_story"] += 1
            continue
        document = documents[story_name]
        key = row.get("fix_R_fixed_word_key")
        if not isinstance(key, str) or key not in document.words:
            dropped["unknown_word_key"] += 1
            continue
        source_word = document.words[key]
        observed_word = row.get("fix_R_fixed_word")
        if observed_word != source_word.coordinate_text:
            dropped["fixation_text_mismatch"] += 1
            continue
        onset = _finite_float(row.get("fix_R_tStart"))
        offset = _finite_float(row.get("fix_R_tEnd"))
        if onset is None or offset is None or offset <= onset:
            dropped["invalid_fixation_time"] += 1
            continue
        mind_wandering = row.get("mind_wandering")
        if type(mind_wandering) is not bool:
            dropped["invalid_mind_wandering"] += 1
            continue
        try:
            run_num = _integer_value(row.get("run_num"), "run_num")
            page_num = _integer_value(row.get("page_num"), "page_num")
        except (TypeError, ValueError):
            dropped["invalid_run_or_page"] += 1
            continue
        output.append(
            {
                "subject_id": subject_id,
                "document_id": document.document_id,
                "start": source_word.start,
                "end": source_word.end,
                "text": source_word.text,
                "mind_wandering": mind_wandering,
                "comprehension_score": None,
                "split": assigned_split,
                "run_num": run_num,
                "page_num": page_num,
                "word_key": key,
                "fixation_onset": onset,
                "fixation_offset": offset,
            }
        )

    audit: dict[str, object] = {
        "source_rows": len(fixation_rows),
        "emitted_rows": len(output),
        "dropped_rows": sum(dropped.values()),
        "dropped_by_reason": dict(sorted(dropped.items())),
        "comprehension_source": "unavailable_in_ds007629_v1.1.0",
        "comprehension_missing_rows": len(output),
        "subject_id": subject_id,
        "split": assigned_split,
    }
    return RoammAdaptation(rows=tuple(output), audit=audit)


def load_roamm_manifest(
    path: str | Path, *, raw_root: str | Path | None = None
) -> RoammManifest:
    manifest_path = Path(path).expanduser().resolve()
    try:
        parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ManifestIntegrityError("manifest is not valid JSON") from exc
    if not isinstance(parsed, dict):
        raise ManifestIntegrityError("manifest root must be an object")
    if parsed.get("dataset_id") != ROAMM_DATASET_ID:
        raise ManifestIntegrityError(f"dataset ID must be {ROAMM_DATASET_ID}")
    if parsed.get("dataset_version") != ROAMM_VERSION:
        raise ManifestIntegrityError(f"dataset version must be {ROAMM_VERSION}")
    if parsed.get("doi") != ROAMM_DOI:
        raise ManifestIntegrityError(f"DOI must be {ROAMM_DOI}")
    if parsed.get("license") != ROAMM_LICENSE:
        raise ManifestIntegrityError("ROAMM license must be CC0-1.0")
    revisions: dict[str, str] = {}
    for field_name in ("datalad_revision", "git_annex_revision", "code_revision"):
        value = parsed.get(field_name)
        if not isinstance(value, str) or not _REVISION_PATTERN.fullmatch(value):
            raise ManifestIntegrityError(f"{field_name} must be 40 lowercase hex")
        revisions[field_name] = value
    missing_targets = parsed.get("known_missing_targets")
    if not isinstance(missing_targets, list) or "comprehension_score" not in missing_targets:
        raise ManifestIntegrityError(
            "known_missing_targets must declare comprehension_score"
        )

    raw_files = parsed.get("source_files")
    if not isinstance(raw_files, list) or not raw_files:
        raise ManifestIntegrityError("source_files must be non-empty")
    source_files: list[ManifestSourceFile] = []
    seen: set[str] = set()
    for item in raw_files:
        if not isinstance(item, dict):
            raise ManifestIntegrityError("source file entry must be an object")
        relative = item.get("path")
        if not isinstance(relative, str):
            raise ManifestIntegrityError("source path must be a string")
        pure = PurePosixPath(relative)
        if pure.is_absolute() or ".." in pure.parts or relative in seen:
            raise ManifestIntegrityError(f"unsafe source path: {relative}")
        seen.add(relative)
        size = item.get("bytes")
        if type(size) is not int or size < 1:
            raise ManifestIntegrityError(f"invalid source size: {relative}")
        digest = item.get("sha256")
        if not isinstance(digest, str) or not _SHA256_PATTERN.fullmatch(digest):
            raise ManifestIntegrityError(f"invalid source sha256: {relative}")
        role = item.get("role")
        if not isinstance(role, str) or not role:
            raise ManifestIntegrityError(f"invalid source role: {relative}")
        source_files.append(
            ManifestSourceFile(path=relative, bytes=size, sha256=digest, role=role)
        )

    if raw_root is not None:
        root = Path(raw_root).expanduser().resolve()
        for source in source_files:
            source_path = root / source.path
            if not source_path.is_file() or source_path.is_symlink():
                raise ManifestIntegrityError(f"source file missing: {source.path}")
            if source_path.stat().st_size != source.bytes:
                raise ManifestIntegrityError(f"size mismatch: {source.path}")
            if _sha256_file(source_path) != source.sha256:
                raise ManifestIntegrityError(f"checksum mismatch: {source.path}")

    return RoammManifest(
        dataset_id=ROAMM_DATASET_ID,
        dataset_version=ROAMM_VERSION,
        doi=ROAMM_DOI,
        license=ROAMM_LICENSE,
        datalad_revision=revisions["datalad_revision"],
        git_annex_revision=revisions["git_annex_revision"],
        code_revision=revisions["code_revision"],
        source_files=tuple(source_files),
        known_missing_targets=tuple(str(item) for item in missing_targets),
    )


def prepare_training_table(
    *,
    converted_root: str | Path,
    coordinates_root: str | Path,
    output_root: str | Path,
) -> dict[str, object]:
    converted = Path(converted_root).expanduser().resolve()
    coordinates = Path(coordinates_root).expanduser().resolve()
    output = Path(output_root).expanduser().resolve()
    if not converted.is_dir():
        raise FileNotFoundError(f"converted root not found: {converted}")
    if not coordinates.is_dir():
        raise FileNotFoundError(f"coordinates root not found: {coordinates}")

    documents: dict[str, StoryDocument] = {}
    coordinate_files = sorted(coordinates.glob("*_coordinates.csv"))
    if not coordinate_files:
        raise FileNotFoundError("no ROAMM coordinate files found")
    for coordinate_file in coordinate_files:
        if coordinate_file.is_symlink():
            raise ValueError(f"coordinate file cannot be a symlink: {coordinate_file}")
        document_id = coordinate_file.name.removesuffix("_coordinates.csv")
        documents[document_id] = build_story_document(
            document_id, load_coordinate_rows(coordinate_file)
        )

    all_rows: list[dict[str, object]] = []
    dropped: Counter[str] = Counter()
    converted_files = sorted(converted.rglob("*.parquet"))
    if not converted_files:
        raise FileNotFoundError("no converted ROAMM Parquet files found")
    file_subjects: dict[Path, str] = {}
    for parquet_file in converted_files:
        if parquet_file.is_symlink():
            raise ValueError(f"converted file cannot be a symlink: {parquet_file}")
        relative = parquet_file.relative_to(converted)
        if len(relative.parts) < 2 or not relative.parts[0].startswith("sub-"):
            raise ValueError(f"cannot derive subject from {relative}")
        file_subjects[parquet_file] = relative.parts[0]
    subjects = set(file_subjects.values())
    cohort_splits = assign_subject_splits(subjects)
    for parquet_file in converted_files:
        subject_id = file_subjects[parquet_file]
        frame = pd.read_parquet(parquet_file, engine="pyarrow")
        adapted = adapt_fixations(
            frame.to_dict(orient="records"),
            subject_id=subject_id,
            documents=documents,
            split=cohort_splits[subject_id],
        )
        all_rows.extend(adapted.rows)
        reason_counts = adapted.audit["dropped_by_reason"]
        if isinstance(reason_counts, dict):
            dropped.update(
                {str(reason): int(count) for reason, count in reason_counts.items()}
            )
    if not all_rows:
        raise ValueError("ROAMM adaptation emitted no verified rows")

    output.mkdir(parents=True, exist_ok=True)
    document_root = output / "documents"
    document_root.mkdir(parents=True, exist_ok=True)
    document_hashes: dict[str, str] = {}
    for document_id, document in sorted(documents.items()):
        document_path = document_root / f"{document_id}.txt"
        _atomic_write(document_path, document.text.encode("utf-8"))
        document_hashes[document_id] = _sha256_file(document_path)

    table = pd.DataFrame(all_rows)
    table = table.sort_values(
        ["subject_id", "run_num", "fixation_onset", "word_key"],
        kind="stable",
    ).reset_index(drop=True)
    table_path = output / "roamm_training.parquet"
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".roamm_training.", suffix=".tmp", dir=output
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        table.to_parquet(
            temporary, engine="pyarrow", compression="zstd", index=False
        )
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, table_path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    split_subjects = {
        split: sorted(subject for subject in subjects if cohort_splits[subject] == split)
        for split in ("train", "validation", "test")
    }
    split_rows = {
        split: int((table["split"] == split).sum())
        for split in ("train", "validation", "test")
    }
    label_counts = table["mind_wandering"].value_counts(dropna=False).to_dict()
    audit: dict[str, object] = {
        "dataset_id": ROAMM_DATASET_ID,
        "dataset_version": ROAMM_VERSION,
        "converted_file_count": len(converted_files),
        "coordinate_file_count": len(coordinate_files),
        "document_count": len(documents),
        "document_sha256": document_hashes,
        "subject_count": len(subjects),
        "row_count": len(table),
        "mind_wandering_distribution": {
            "false": int(label_counts.get(False, 0)),
            "true": int(label_counts.get(True, 0)),
        },
        "split_subjects": split_subjects,
        "split_rows": split_rows,
        "dropped_rows": sum(dropped.values()),
        "dropped_by_reason": dict(sorted(dropped.items())),
        "comprehension_source": "unavailable_in_ds007629_v1.1.0",
        "comprehension_missing_rows": len(table),
        "output_path": str(table_path),
        "output_bytes": table_path.stat().st_size,
        "output_sha256": _sha256_file(table_path),
        "pandas_version": pd.__version__,
    }
    _atomic_write(
        output / "audit.json",
        (json.dumps(audit, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    return audit


def _required_string(row: Mapping[str, object], field_name: str) -> str:
    value = row.get(field_name)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _locate_coordinate_token(
    sentence: str, coordinate_text: str, cursor: int
) -> tuple[int, int] | None:
    exact_start = sentence.find(coordinate_text, cursor)
    if exact_start >= 0:
        return exact_start, exact_start + len(coordinate_text)
    start = cursor
    while start < len(sentence) and sentence[start].isspace():
        start += 1
    target = "".join(coordinate_text.split())
    normalized = ""
    for end in range(start + 1, len(sentence) + 1):
        character = sentence[end - 1]
        if not character.isspace():
            normalized += character
        if normalized == target:
            return start, end
        if not target.startswith(normalized):
            break
    without_coordinate_bracket = coordinate_text.lstrip("([{")
    if without_coordinate_bracket != coordinate_text:
        bracketless_start = sentence.find(without_coordinate_bracket, cursor)
        if bracketless_start >= 0:
            return (
                bracketless_start,
                bracketless_start + len(without_coordinate_bracket),
            )
    return None


def _integer_value(value: object, field_name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{field_name} must be an integer")
    if isinstance(value, str):
        try:
            numeric = float(value)
        except ValueError as exc:
            raise ValueError(f"{field_name} must be an integer") from exc
    elif isinstance(value, (int, float)):
        numeric = float(value)
    else:
        raise TypeError(f"{field_name} must be an integer")
    if not math.isfinite(numeric) or not numeric.is_integer():
        raise ValueError(f"{field_name} must be an integer")
    return int(numeric)


def _finite_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def _atomic_write(path: Path, payload: bytes) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


__all__ = [
    "ROAMM_DATASET_ID",
    "ROAMM_VERSION",
    "ManifestIntegrityError",
    "RoammAdaptation",
    "RoammManifest",
    "SourceWord",
    "StoryDocument",
    "adapt_fixations",
    "assign_subject_split",
    "assign_subject_splits",
    "build_story_document",
    "load_coordinate_rows",
    "load_roamm_manifest",
    "prepare_training_table",
]
