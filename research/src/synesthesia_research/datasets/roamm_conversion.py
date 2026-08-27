"""Collapse verified ROAMM pickle frames into safe fixation Parquet."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

_SHA256_PATTERN = re.compile(r"^sha256:[0-9a-f]{64}$")
_REQUIRED_COLUMNS = (
    "fix_R_fixed_word_key",
    "fix_R_fixed_word",
    "fix_R_tStart",
    "fix_R_tEnd",
    "is_mw",
    "page_num",
    "story_name",
    "run_num",
)
_OUTPUT_COLUMNS = (
    "fix_R_fixed_word_key",
    "fix_R_fixed_word",
    "story_name",
    "page_num",
    "fix_R_tStart",
    "fix_R_tEnd",
    "mind_wandering",
    "run_num",
)


class SourceVerificationError(ValueError):
    """Raised before deserialization when source identity does not match."""


def collapse_fixation_samples(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    missing = sorted(set(_REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"missing required columns: {', '.join(missing)}")
    selected = frame.loc[:, _REQUIRED_COLUMNS].copy()
    for column in ("fix_R_tStart", "fix_R_tEnd", "page_num", "run_num"):
        selected[column] = pd.to_numeric(selected[column], errors="coerce")
    valid = (
        selected["fix_R_fixed_word_key"].notna()
        & selected["fix_R_fixed_word"].notna()
        & selected["story_name"].notna()
        & np.isfinite(selected["fix_R_tStart"])
        & np.isfinite(selected["fix_R_tEnd"])
        & (selected["fix_R_tEnd"] > selected["fix_R_tStart"])
        & np.isfinite(selected["page_num"])
        & np.isfinite(selected["run_num"])
    )
    selected = selected.loc[valid].copy()
    if selected.empty:
        return pd.DataFrame(columns=_OUTPUT_COLUMNS)

    group_columns = [
        "fix_R_tStart",
        "fix_R_tEnd",
        "fix_R_fixed_word_key",
    ]
    invariant_columns = [
        "fix_R_fixed_word",
        "story_name",
        "page_num",
        "run_num",
    ]
    grouped = selected.groupby(group_columns, sort=False, dropna=False)
    for column in invariant_columns:
        conflicts = grouped[column].nunique(dropna=False)
        if bool((conflicts > 1).any()):
            raise ValueError(f"conflicting {column} within fixation")

    rows: list[dict[str, object]] = []
    for (start, end, key), group in grouped:
        rows.append(
            {
                "fix_R_fixed_word_key": str(key),
                "fix_R_fixed_word": str(group["fix_R_fixed_word"].iloc[0]),
                "story_name": str(group["story_name"].iloc[0]),
                "page_num": int(group["page_num"].iloc[0]),
                "fix_R_tStart": float(start),
                "fix_R_tEnd": float(end),
                "mind_wandering": bool(group["is_mw"].dropna().astype(bool).any()),
                "run_num": int(group["run_num"].iloc[0]),
            }
        )
    return pd.DataFrame(rows, columns=_OUTPUT_COLUMNS)


def convert_verified_pickle(
    source_path: str | Path,
    output_path: str | Path,
    *,
    expected_bytes: int,
    expected_sha256: str,
) -> dict[str, object]:
    source = Path(source_path).resolve()
    output = Path(output_path).resolve()
    if type(expected_bytes) is not int or expected_bytes < 1:
        raise SourceVerificationError("expected_bytes must be positive")
    if not isinstance(expected_sha256, str) or not _SHA256_PATTERN.fullmatch(
        expected_sha256
    ):
        raise SourceVerificationError("expected_sha256 is invalid")
    if not source.is_file() or source.is_symlink():
        raise SourceVerificationError("source file is missing or unsafe")
    if source.stat().st_size != expected_bytes:
        raise SourceVerificationError("source size mismatch")
    actual_sha256 = _sha256_file(source)
    if actual_sha256 != expected_sha256:
        raise SourceVerificationError("source checksum mismatch")

    frame = pd.read_pickle(source)
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("verified pickle must contain a pandas DataFrame")
    collapsed = collapse_fixation_samples(frame)
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        collapsed.to_parquet(
            temporary, engine="pyarrow", compression="zstd", index=False
        )
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        output_sha256 = _sha256_file(temporary)
        os.replace(temporary, output)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return {
        "source_path": str(source),
        "source_bytes": expected_bytes,
        "source_sha256": actual_sha256,
        "source_rows": len(frame),
        "fixation_rows": len(collapsed),
        "output_path": str(output),
        "output_bytes": output.stat().st_size,
        "output_sha256": output_sha256,
        "pandas_version": pd.__version__,
        "pyarrow_version": _pyarrow_version(),
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def _pyarrow_version() -> str:
    import pyarrow

    return pyarrow.__version__


__all__ = [
    "SourceVerificationError",
    "collapse_fixation_samples",
    "convert_verified_pickle",
]
