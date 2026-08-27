"""Build leakage-safe text-baseline frames from real reading tables."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from .features import TEXT_FEATURE_COLUMNS, extract_text_features

_SHA256 = re.compile(r"^sha256:[0-9a-f]{64}$")
_DATASETS = ("roamm", "zuco", "derco")


@dataclass(frozen=True)
class TrainingFrames:
    frames: dict[str, pd.DataFrame]
    dropped: dict[str, int]
    transforms: dict[str, dict[str, float]]


def build_training_frames(
    *,
    roamm: pd.DataFrame,
    zuco: pd.DataFrame,
    derco: pd.DataFrame,
    source_manifest_hashes: Mapping[str, str],
) -> TrainingFrames:
    _validate_hashes(source_manifest_hashes)
    attention = _base_frame(
        roamm,
        target_source="mind_wandering",
        target_name="attention_target",
        manifest_sha256=source_manifest_hashes["roamm"],
        transform=lambda values: values.astype(np.int64),
    )

    processing_source = zuco.dropna(subset=["total_reading_time"]).copy()
    processing_values = np.log1p(
        processing_source["total_reading_time"].to_numpy(dtype=np.float64)
    )
    processing_target, processing_transform = _train_scale(
        processing_values, processing_source["split"]
    )
    processing = _base_frame(
        processing_source,
        target_source="total_reading_time",
        target_name="processing_target",
        manifest_sha256=source_manifest_hashes["zuco"],
        transformed=processing_target,
    )

    surprisal_source = derco.dropna(subset=["cloze_probability"]).copy()
    surprisal = _base_frame(
        surprisal_source,
        target_source="cloze_probability",
        target_name="surprisal_target",
        manifest_sha256=source_manifest_hashes["derco"],
        transform=lambda values: 1.0 - values,
    )

    salience_values = -derco["n400_value"].to_numpy(dtype=np.float64)
    salience_target, salience_transform = _train_scale(
        salience_values, derco["split"]
    )
    salience = _base_frame(
        derco,
        target_source="n400_value",
        target_name="salience_target",
        manifest_sha256=source_manifest_hashes["derco"],
        transformed=salience_target,
    )

    return TrainingFrames(
        frames={
            "attention": attention,
            "processing": processing,
            "surprisal": surprisal,
            "salience": salience,
        },
        dropped={
            name: count
            for name, count in {
                "processing": len(zuco) - len(processing_source),
                "surprisal": len(derco) - len(surprisal_source),
            }.items()
            if count
        },
        transforms={
            "processing": processing_transform,
            "salience": salience_transform,
        },
    )


def verify_manifest_output(path: str | Path, manifest: Mapping[str, object]) -> None:
    target = Path(path).expanduser().resolve()
    if manifest.get("real_data") is not True:
        raise ValueError("target manifest is not marked as real data")
    output = manifest.get("output")
    if not isinstance(output, Mapping):
        raise ValueError("target manifest lacks output identity")
    expected_bytes = output.get("bytes")
    expected_sha256 = output.get("sha256")
    if type(expected_bytes) is not int or not isinstance(expected_sha256, str):
        raise ValueError("target manifest output identity is invalid")
    if target.stat().st_size != expected_bytes:
        raise ValueError("target artifact byte count mismatch")
    digest = hashlib.sha256()
    with target.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    if "sha256:" + digest.hexdigest() != expected_sha256:
        raise ValueError("target artifact checksum mismatch")


def _base_frame(
    source: pd.DataFrame,
    *,
    target_source: str,
    target_name: str,
    manifest_sha256: str,
    transform: object | None = None,
    transformed: np.ndarray | None = None,
) -> pd.DataFrame:
    required = {"subject_id", "split", "text", target_source}
    if not required.issubset(source.columns):
        raise ValueError(f"source columns missing: {sorted(required.difference(source.columns))}")
    features = extract_text_features(source["text"].astype(str).tolist())
    values = source[target_source].to_numpy(dtype=np.float64)
    if transformed is None:
        if not callable(transform):
            raise ValueError("target transform is not callable")
        transformed = np.asarray(transform(values), dtype=np.float64)
    frame = pd.concat(
        [source[["subject_id", "split"]].reset_index(drop=True), features], axis=1
    )
    frame[target_name] = np.clip(transformed, 0.0, 1.0)
    frame["training_tier"] = "real-target-text-baseline"
    frame["tribe_enhanced"] = False
    frame["provenance_kind"] = "real:target"
    frame["target_manifest_sha256"] = manifest_sha256
    return frame


def _train_scale(
    values: np.ndarray, splits: pd.Series
) -> tuple[np.ndarray, dict[str, float]]:
    finite = np.asarray(values, dtype=np.float64)
    if not np.isfinite(finite).all():
        raise ValueError("target transform received nonfinite values")
    train = finite[splits.to_numpy() == "train"]
    if not len(train):
        raise ValueError("target transform requires train rows")
    lower, upper = np.quantile(train, [0.01, 0.99])
    if upper <= lower:
        raise ValueError("train target range is degenerate")
    scaled = np.clip((finite - lower) / (upper - lower), 0.0, 1.0)
    return scaled, {"lower": float(lower), "upper": float(upper)}


def _validate_hashes(values: Mapping[str, str]) -> None:
    if set(values) != set(_DATASETS):
        raise ValueError("source manifest hashes must cover ROAMM, ZuCo, and DERCo")
    if any(not isinstance(value, str) or not _SHA256.fullmatch(value) for value in values.values()):
        raise ValueError("invalid source manifest hash")


__all__ = ["TrainingFrames", "build_training_frames", "verify_manifest_output"]
