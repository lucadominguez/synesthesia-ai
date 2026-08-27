#!/usr/bin/env python3
"""Prepare checksum-pinned ZuCo 1.0/2.0 word-level calibration data."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from synesthesia_research.datasets.zuco import (
    ZucoAdaptation,
    ZucoSourceFile,
    adapt_zuco1_sentences,
    adapt_zuco2_file,
    assign_zuco_subject_splits,
    load_zuco_manifest,
    write_zuco_artifact,
)

_SUBJECT_PATTERN = re.compile(r"^results([A-Z]+)_(?:SR|NR|TSR)\.mat$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = load_zuco_manifest(args.manifest, raw_root=args.raw_root)
    matlab_sources = [
        source for source in manifest.source_files if source.role == "matlab_word_features"
    ]
    subject_files: list[tuple[ZucoSourceFile, str, str]] = []
    subject_ids: set[str] = set()
    for source in matlab_sources:
        match = _SUBJECT_PATTERN.fullmatch(Path(source.path).name)
        if match is None:
            raise ValueError(f"cannot identify subject from {source.path}")
        subject_id = f"{source.release}:{match.group(1)}"
        task = Path(source.path).stem.rsplit("_", 1)[-1]
        subject_files.append((source, subject_id, task))
        subject_ids.add(subject_id)
    splits = assign_zuco_subject_splits(subject_ids)

    adaptations: list[ZucoAdaptation] = []
    reports: list[dict[str, object]] = []
    for index, (source, subject_id, task) in enumerate(subject_files, start=1):
        path = args.raw_root / source.path
        if source.release == "zuco1":
            sentence_data = np.atleast_1d(
                loadmat(
                    path,
                    squeeze_me=True,
                    struct_as_record=False,
                    variable_names=["sentenceData"],
                )["sentenceData"]
            )
            adaptation = adapt_zuco1_sentences(
                sentence_data,
                subject_id=subject_id,
                task=task,
                split=splits[subject_id],
            )
            del sentence_data
        else:
            adaptation = adapt_zuco2_file(
                path,
                subject_id=subject_id,
                task=task,
                split=splits[subject_id],
            )
        adaptations.append(adaptation)
        reports.append(dict(adaptation.audit))
        print(
            f"[{index}/{len(subject_files)}] {subject_id} {task} "
            f"rows={len(adaptation.rows)} dropped={adaptation.audit['dropped_count']}",
            flush=True,
        )

    artifact = write_zuco_artifact(adaptations, args.output_root)
    output_audit = json.loads(artifact.audit_path.read_text(encoding="utf-8"))
    pipeline_report = {
        "status": "complete",
        "dataset": "ZuCo",
        "manifest_path": str(args.manifest),
        "manifest_sha256": _sha256(args.manifest),
        "source_file_count": manifest.file_count,
        "source_bytes": manifest.total_bytes,
        "matlab_file_count": len(matlab_sources),
        "subject_count": len(subject_ids),
        "splits": {
            split: sorted(subject for subject, value in splits.items() if value == split)
            for split in ("train", "validation", "test")
        },
        "file_reports": reports,
        "output": output_audit,
    }
    report_path = args.output_root / "pipeline_report.json"
    report_path.write_text(
        json.dumps(pipeline_report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(pipeline_report, sort_keys=True), flush=True)
    return 0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
