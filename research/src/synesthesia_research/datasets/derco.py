"""Pinned DERCo word-level EEG and behavioral target adaptation."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from synesthesia_contracts.segmentation import (
    TextSpan,
    assert_text_identity,
    spans_with_gaps,
)

from .roamm import assign_subject_splits

_METADATA_WORD = re.compile(r"^(?P<token>.+)_(?P<article>\d+)_(?P<index>\d+)$")
_SOURCE_WORD = re.compile(r"\w+(?:['’]\w+)*", re.UNICODE)
_COMPREHENSION_KEYS = {
    0: ("B", "C", "B", "C", "B"),
    1: ("C", "D", "B", "B", "C"),
    2: ("C", "B", "B", "B", "C"),
    3: ("B", "D", "B", "C", "C"),
    4: ("B", "D", "A", "A", "B"),
}
_N400_CHANNELS = ("Fz", "Cz", "Pz", "Oz")


@dataclass(frozen=True)
class DercoAdaptation:
    rows: tuple[dict[str, object], ...]
    audit: dict[str, object]
    documents: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class DercoPreparedArtifact:
    parquet_path: Path
    documents_path: Path
    audit_path: Path


def assign_derco_subject_splits(subject_ids: Iterable[str]) -> dict[str, str]:
    return assign_subject_splits(subject_ids)


def compute_n400_values(
    epochs: np.ndarray, times: np.ndarray, channel_names: list[str]
) -> np.ndarray:
    values = np.asarray(epochs, dtype=np.float64)
    sample_times = np.asarray(times, dtype=np.float64).reshape(-1)
    if values.ndim != 3:
        raise ValueError("epochs must have shape (epochs, channels, samples)")
    if values.shape[1] != len(channel_names) or values.shape[2] != len(sample_times):
        raise ValueError("epoch dimensions do not match channels and times")
    if len(set(channel_names)) != len(channel_names):
        raise ValueError("channel names must be unique")
    missing = set(_N400_CHANNELS).difference(channel_names)
    if missing:
        raise ValueError(f"N400 midline channels missing: {sorted(missing)}")
    time_mask = (sample_times >= 0.3 - 1e-12) & (sample_times <= 0.5 + 1e-12)
    if not time_mask.any():
        raise ValueError("epochs do not cover the 300-500 ms N400 window")
    channel_indices = [channel_names.index(name) for name in _N400_CHANNELS]
    return values[:, channel_indices][:, :, time_mask].mean(axis=(1, 2)) * 1e6


def compute_comprehension_scores(
    answers: pd.DataFrame, *, article_ids: Iterable[int] = range(5)
) -> dict[tuple[str, int], float]:
    if "Subject ID" not in answers.columns:
        raise ValueError("answers must contain Subject ID")
    if answers["Subject ID"].duplicated().any():
        raise ValueError("answers contain duplicate subjects")
    selected = tuple(article_ids)
    if not selected or any(type(article) is not int or article not in range(5) for article in selected):
        raise ValueError("article_ids must contain integers from 0 through 4")
    scores: dict[tuple[str, int], float] = {}
    for _, row in answers.iterrows():
        subject = row["Subject ID"]
        if not isinstance(subject, str) or not subject:
            raise ValueError("answers contain an invalid subject")
        for article_id in selected:
            columns = [f"Q{article_id + 1}_{index}" for index in range(1, 6)]
            if any(column not in answers.columns for column in columns):
                raise ValueError(f"answers lack article {article_id} questions")
            observed = [str(row[column]).strip().upper() for column in columns]
            correct = sum(
                answer == expected
                for answer, expected in zip(
                    observed, _COMPREHENSION_KEYS[article_id], strict=True
                )
            )
            scores[(subject, article_id)] = correct / 5.0
    return scores


def verify_cloze_join(
    metadata: pd.DataFrame, cloze: pd.DataFrame, *, article_id: int
) -> int:
    required_metadata = {"word", "WordID", "p_cloze"}
    required_cloze = {"word_id", "correct_word", "p_cloze"}
    if not required_metadata.issubset(metadata.columns):
        raise ValueError("epoch metadata lacks cloze join columns")
    if not required_cloze.issubset(cloze.columns):
        raise ValueError("cloze table lacks required columns")
    if cloze["word_id"].duplicated().any():
        raise ValueError("cloze table contains duplicate word IDs")
    indexed = cloze.set_index("word_id", drop=False)
    matched = 0
    for _, row in metadata.iterrows():
        word_id = _optional_word_id(row["WordID"])
        if word_id is None:
            continue
        if word_id not in indexed.index:
            raise ValueError(f"cloze word ID missing: {word_id}")
        source = indexed.loc[word_id]
        encoded = row["word"]
        match = _METADATA_WORD.fullmatch(encoded) if isinstance(encoded, str) else None
        if match is None or int(match.group("article")) != article_id:
            raise ValueError(f"invalid epoch word key: {encoded}")
        token_matches = _normalize_token(match.group("token")) == _normalize_token(
            str(source["correct_word"])
        )
        epoch_probability = _optional_probability(row["p_cloze"])
        source_probability = _optional_probability(source["p_cloze"])
        if (
            isinstance(epoch_probability, bool)
            or isinstance(source_probability, bool)
            or epoch_probability is None
            or source_probability is None
            or not math.isclose(epoch_probability, source_probability, abs_tol=1e-12)
        ):
            raise ValueError(f"cloze probability mismatch: {word_id}")
        if not token_matches:
            continue
        matched += 1
    return matched


def adapt_derco_epochs(
    *,
    metadata: pd.DataFrame,
    n400_values: np.ndarray,
    article_text: str,
    subject_id: str,
    article_id: int,
    comprehension_score: float,
    split: str,
) -> DercoAdaptation:
    if not isinstance(metadata, pd.DataFrame) or metadata.empty:
        raise ValueError("metadata must be a non-empty DataFrame")
    required = {"word", "WordID", "p_cloze"}
    if not required.issubset(metadata.columns):
        raise ValueError("metadata lacks required DERCo columns")
    n400 = np.asarray(n400_values, dtype=np.float64).reshape(-1)
    if len(n400) != len(metadata):
        raise ValueError("N400 values must match metadata rows")
    if not isinstance(article_text, str) or not article_text:
        raise ValueError("article_text must be non-empty")
    if not isinstance(subject_id, str) or not subject_id:
        raise ValueError("subject_id must be non-empty")
    if type(article_id) is not int or article_id not in range(5):
        raise ValueError("article_id must be an integer from 0 through 4")
    if (
        isinstance(comprehension_score, bool)
        or not isinstance(comprehension_score, (int, float))
        or not math.isfinite(float(comprehension_score))
        or not 0.0 <= float(comprehension_score) <= 1.0
    ):
        raise ValueError("comprehension_score must be finite and within [0, 1]")
    if split not in {"train", "validation", "test"}:
        raise ValueError("split must be train, validation, or test")

    source_spans = [
        TextSpan(match.start(), match.end(), "word", match.group())
        for match in _SOURCE_WORD.finditer(article_text)
    ]
    assert_text_identity(article_text, spans_with_gaps(article_text, source_spans))
    digest = hashlib.sha256(article_text.encode("utf-8")).hexdigest()
    document_id = f"derco:article-{article_id}:sha256:{digest}"
    output: list[dict[str, object]] = []
    dropped: Counter[str] = Counter()
    seen_keys: set[tuple[int, int]] = set()

    for row_position, (_, source) in enumerate(metadata.iterrows()):
        encoded = source["word"]
        if not isinstance(encoded, str):
            dropped["invalid_word_key"] += 1
            continue
        match = _METADATA_WORD.fullmatch(encoded)
        if match is None:
            dropped["invalid_word_key"] += 1
            continue
        encoded_article = int(match.group("article"))
        word_index = int(match.group("index"))
        if encoded_article != article_id:
            dropped["article_id_mismatch"] += 1
            continue
        key = (encoded_article, word_index)
        if key in seen_keys:
            dropped["duplicate_epoch_key"] += 1
            continue
        seen_keys.add(key)
        if word_index >= len(source_spans):
            dropped["word_index_out_of_range"] += 1
            continue
        span = source_spans[word_index]
        if _normalize_token(match.group("token")) != _normalize_token(span.text):
            dropped["source_token_mismatch"] += 1
            continue
        word_id = _optional_word_id(source["WordID"])
        expected_word_id = (
            None
            if word_index < 2
            else f"topic-{article_id}-{word_index - 1:05d}"
        )
        if word_id != expected_word_id:
            dropped["word_id_mismatch"] += 1
            continue
        n400_value = float(n400[row_position])
        if not math.isfinite(n400_value):
            dropped["nonfinite_n400"] += 1
            continue
        cloze = _optional_probability(source["p_cloze"])
        if cloze is False:
            dropped["invalid_cloze_probability"] += 1
            continue
        output.append(
            {
                "subject_id": subject_id,
                "article_id": article_id,
                "document_id": document_id,
                "word_index": word_index,
                "word_id": word_id,
                "start": span.start,
                "end": span.end,
                "text": span.text,
                "cloze_probability": cloze,
                "n400_value": n400_value,
                "comprehension_score": float(comprehension_score),
                "split": split,
            }
        )

    return DercoAdaptation(
        rows=tuple(output),
        audit={
            "subject_id": subject_id,
            "article_id": article_id,
            "source_epochs": len(metadata),
            "emitted_rows": len(output),
            "dropped_count": sum(dropped.values()),
            "dropped_by_reason": dict(sorted(dropped.items())),
            "split": split,
        },
        documents=((document_id, article_text),),
    )


def write_derco_artifact(
    adaptations: Sequence[DercoAdaptation], output_root: str | Path
) -> DercoPreparedArtifact:
    if not adaptations:
        raise ValueError("adaptations must be non-empty")
    rows: list[dict[str, object]] = []
    documents: dict[str, str] = {}
    subject_splits: dict[str, str] = {}
    dropped: Counter[str] = Counter()
    for adaptation in adaptations:
        for document_id, source_text in adaptation.documents:
            existing = documents.get(document_id)
            if existing is not None and existing != source_text:
                raise ValueError(f"document text conflict: {document_id}")
            documents[document_id] = source_text
        reasons = adaptation.audit.get("dropped_by_reason")
        if isinstance(reasons, dict):
            for reason, count in reasons.items():
                dropped[str(reason)] += int(count)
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
            previous = subject_splits.get(subject_id)
            if previous is not None and previous != split:
                raise ValueError(f"subject crosses splits: {subject_id}")
            subject_splits[subject_id] = str(split)
            rows.append(dict(row))
    if not rows:
        raise ValueError("adaptations emitted no rows")

    table = pd.DataFrame(rows).sort_values(
        ["subject_id", "article_id", "word_index"], kind="stable"
    )
    root = Path(output_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    parquet_path = root / "derco_training.parquet"
    documents_path = root / "documents.json"
    audit_path = root / "audit.json"
    _write_parquet_atomic(table, parquet_path)
    document_bytes = (
        json.dumps(dict(sorted(documents.items())), indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    _write_bytes_atomic(documents_path, document_bytes)
    audit = {
        "dataset": "DERCo",
        "row_count": len(table),
        "subject_count": len(subject_splits),
        "article_count": int(table["article_id"].nunique()),
        "document_count": len(documents),
        "subject_splits": dict(sorted(Counter(subject_splits.values()).items())),
        "dropped_by_reason": dict(sorted(dropped.items())),
        "dropped_count": sum(dropped.values()),
        "source_identity_failures": 0,
        "missing_cloze_probability": int(table["cloze_probability"].isna().sum()),
        "output_bytes": parquet_path.stat().st_size,
        "output_sha256": _sha256_file(parquet_path),
        "documents_sha256": "sha256:" + hashlib.sha256(document_bytes).hexdigest(),
    }
    _write_bytes_atomic(
        audit_path,
        (json.dumps(audit, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    return DercoPreparedArtifact(parquet_path, documents_path, audit_path)


def _normalize_token(value: str) -> str:
    return value.casefold().replace("’", "'")


def _optional_word_id(value: object) -> str | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _optional_probability(value: object) -> float | None | bool:
    if value is None:
        return None
    try:
        scalar = float(value)
    except (TypeError, ValueError):
        return False
    if math.isnan(scalar):
        return None
    if not math.isfinite(scalar) or not 0.0 <= scalar <= 1.0:
        return False
    return scalar


def _write_parquet_atomic(table: pd.DataFrame, target: Path) -> None:
    descriptor, name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".parquet", dir=target.parent
    )
    os.close(descriptor)
    temporary = Path(name)
    try:
        table.to_parquet(temporary, index=False)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def _write_bytes_atomic(target: Path, payload: bytes) -> None:
    descriptor, name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


__all__ = [
    "DercoAdaptation",
    "DercoPreparedArtifact",
    "adapt_derco_epochs",
    "assign_derco_subject_splits",
    "compute_comprehension_scores",
    "compute_n400_values",
    "verify_cloze_join",
    "write_derco_artifact",
]
