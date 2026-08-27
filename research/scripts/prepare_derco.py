#!/usr/bin/env python3
"""Prepare checksum-pinned DERCo cloze, N400, and comprehension targets."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from synesthesia_research.datasets.derco import (
    DercoAdaptation,
    adapt_derco_epochs,
    assign_derco_subject_splits,
    compute_comprehension_scores,
    compute_n400_values,
    verify_cloze_join,
    write_derco_artifact,
)

_FIF_PATH = re.compile(
    r"^rkqbu/EEG-based Reading Experiment/EEG_data/preprocessed/"
    r"(?P<subject>[^/]+)/article_(?P<article>[0-4])/preprocessed_epoch\.fif$"
)
_SHA256 = re.compile(r"^sha256:[0-9a-f]{64}$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = _verify_manifest(args.manifest, args.raw_root)
    repository = args.raw_root / "repository"
    articles = {
        article_id: " ".join(
            np.load(
                repository / f"article/sentences_article_{article_id}.npy",
                allow_pickle=False,
            ).tolist()
        )
        for article_id in range(5)
    }
    cloze_tables = {
        article_id: pd.read_csv(
            repository
            / f"human_performance/article_{article_id}_human_performance.csv"
        )
        for article_id in range(5)
    }
    answers = pd.read_csv(
        args.raw_root
        / "rkqbu/EEG-based Reading Experiment/answers/answers.csv",
        header=1,
    ).rename(columns={"Unnamed: 0": "Subject ID"})
    comprehension = compute_comprehension_scores(answers)
    excluded = set(manifest["selection_policy"]["excluded_subjects_from_release_models"])

    files: list[tuple[dict[str, object], str, int]] = []
    subjects: set[str] = set()
    for source in manifest["osf_files"]:
        if not source["selected"] or source["role"] != "preprocessed_epoch":
            continue
        match = _FIF_PATH.fullmatch(source["path"])
        if match is None:
            raise ValueError(f"invalid preprocessed FIF path: {source['path']}")
        subject = match.group("subject")
        article_id = int(match.group("article"))
        if subject in excluded:
            continue
        files.append((source, subject, article_id))
        subjects.add(subject)
    splits = assign_derco_subject_splits(subjects)

    adaptations: list[DercoAdaptation] = []
    reports: list[dict[str, object]] = []
    for index, (source, subject, article_id) in enumerate(files, start=1):
        path = args.raw_root / source["path"]
        epochs = mne.read_epochs(path, preload=True, verbose="ERROR")
        if epochs.metadata is None:
            raise ValueError(f"FIF metadata missing: {source['path']}")
        matched_cloze = verify_cloze_join(
            epochs.metadata, cloze_tables[article_id], article_id=article_id
        )
        data = epochs.get_data(copy=False)
        n400 = compute_n400_values(data, epochs.times, epochs.ch_names)
        adaptation = adapt_derco_epochs(
            metadata=epochs.metadata,
            n400_values=n400,
            article_text=articles[article_id],
            subject_id=subject,
            article_id=article_id,
            comprehension_score=comprehension[(subject, article_id)],
            split=splits[subject],
        )
        adaptations.append(adaptation)
        report = dict(adaptation.audit)
        report["matched_cloze_rows"] = matched_cloze
        report["source_path"] = source["path"]
        reports.append(report)
        print(
            f"[{index}/{len(files)}] {subject} article={article_id} "
            f"rows={len(adaptation.rows)} dropped={adaptation.audit['dropped_count']}",
            flush=True,
        )
        del data, n400, epochs
        gc.collect()

    artifact = write_derco_artifact(adaptations, args.output_root)
    output_audit = json.loads(artifact.audit_path.read_text(encoding="utf-8"))
    pipeline_report = {
        "status": "complete",
        "dataset": "DERCo",
        "manifest_path": str(args.manifest),
        "manifest_sha256": _sha256_file(args.manifest),
        "osf_identity_file_count": len(manifest["osf_files"]),
        "osf_identity_bytes": sum(source["bytes"] for source in manifest["osf_files"]),
        "selected_file_count": sum(source["selected"] for source in manifest["osf_files"]),
        "selected_bytes": sum(
            source["bytes"] for source in manifest["osf_files"] if source["selected"]
        ),
        "preprocessing_revision": manifest["preprocessing_repository"]["revision"],
        "processed_fif_files": len(files),
        "excluded_subjects": sorted(excluded),
        "splits": {
            split: sorted(subject for subject, value in splits.items() if value == split)
            for split in ("train", "validation", "test")
        },
        "file_reports": reports,
        "output": output_audit,
    }
    (args.output_root / "pipeline_report.json").write_text(
        json.dumps(pipeline_report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(pipeline_report, sort_keys=True), flush=True)
    return 0


def _verify_manifest(path: Path, raw_root: Path) -> dict[str, object]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("license") != "CC-BY-4.0":
        raise ValueError("DERCo license is not pinned")
    if manifest.get("osf", {}).get("node") != "rkqbu":
        raise ValueError("DERCo OSF node is not pinned")
    if (
        manifest.get("preprocessing_repository", {}).get("revision")
        != "95681e694ce06d529434077d1b827a04e90cba9f"
    ):
        raise ValueError("DERCo preprocessing revision is not pinned")
    identities: set[tuple[str, str]] = set()
    for source in manifest["osf_files"]:
        identity = (source["osf_node"], source["osf_file_id"])
        if identity in identities:
            raise ValueError(f"duplicate OSF identity: {identity}")
        identities.add(identity)
        if not _SHA256.fullmatch(source["sha256"]):
            raise ValueError(f"invalid source checksum: {source['path']}")
        if source["selected"]:
            _verify_file(raw_root / source["path"], source)
    for source in manifest["repository_files"]:
        _verify_file(raw_root / source["path"], source)
        if not re.fullmatch(r"[0-9a-f]{40}", source["git_blob"]):
            raise ValueError(f"invalid Git blob: {source['path']}")
    return manifest


def _verify_file(path: Path, source: dict[str, object]) -> None:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"source missing: {source['path']}")
    if path.stat().st_size != source["bytes"]:
        raise ValueError(f"source size mismatch: {source['path']}")
    if _sha256_file(path) != source["sha256"]:
        raise ValueError(f"source checksum mismatch: {source['path']}")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
