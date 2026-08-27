#!/usr/bin/env python3
"""Train checksum-gated reading baselines from real target tables."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path


import numpy as np
import pandas as pd

from synesthesia_research.calibrators import (
    CalibratorBundle,
    evaluate_calibrator,
    load_calibrator,
    save_calibrator,
    train_attention_calibrator,
    train_regression_calibrator,
)
from synesthesia_research.features import TEXT_FEATURE_COLUMNS
from synesthesia_research.training_frames import (
    build_training_frames,
    verify_manifest_output,
)

VERSION = "reading-text-baselines-0.1.0"
SEED = 1729
TARGETS = {
    "attention": "attention_target",
    "processing": "processing_target",
    "surprisal": "surprisal_target",
    "salience": "salience_target",
}


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--roamm", type=Path, required=True)
    result.add_argument("--zuco", type=Path, required=True)
    result.add_argument("--derco", type=Path, required=True)
    result.add_argument("--roamm-manifest", type=Path, required=True)
    result.add_argument("--zuco-manifest", type=Path, required=True)
    result.add_argument("--derco-manifest", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--manifest-output", type=Path, required=True)
    result.add_argument("--report-output", type=Path, required=True)
    return result


def main() -> int:
    args = parser().parse_args()
    table_paths = {
        "roamm": args.roamm.resolve(),
        "zuco": args.zuco.resolve(),
        "derco": args.derco.resolve(),
    }
    manifest_paths = {
        "roamm": args.roamm_manifest.resolve(),
        "zuco": args.zuco_manifest.resolve(),
        "derco": args.derco_manifest.resolve(),
    }
    manifests = {
        name: json.loads(path.read_text(encoding="utf-8"))
        for name, path in manifest_paths.items()
    }
    for name in table_paths:
        verify_manifest_output(table_paths[name], manifests[name])

    tables = {
        "roamm": pd.read_parquet(
            table_paths["roamm"],
            columns=["subject_id", "split", "text", "mind_wandering"],
        ),
        "zuco": pd.read_parquet(
            table_paths["zuco"],
            columns=["subject_id", "split", "text", "total_reading_time"],
        ),
        "derco": pd.read_parquet(
            table_paths["derco"],
            columns=[
                "subject_id",
                "split",
                "text",
                "cloze_probability",
                "n400_value",
            ],
        ),
    }
    frames = build_training_frames(
        roamm=tables["roamm"],
        zuco=tables["zuco"],
        derco=tables["derco"],
        source_manifest_hashes={
            name: _sha256_file(path) for name, path in manifest_paths.items()
        },
    )

    bundles: dict[str, CalibratorBundle] = {}
    metrics: dict[str, dict[str, object]] = {}
    for name, target in TARGETS.items():
        frame = frames.frames[name]
        if name == "attention":
            bundle = train_attention_calibrator(
                frame,
                feature_columns=TEXT_FEATURE_COLUMNS,
                target_column=target,
                random_seed=SEED,
                release=True,
            )
        else:
            bundle = train_regression_calibrator(
                frame,
                feature_columns=TEXT_FEATURE_COLUMNS,
                target_column=target,
                random_seed=SEED,
                release=True,
            )
        bundles[name] = bundle
        metrics[name] = evaluate_calibrator(bundle, frame, target_column=target)

    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    model_artifacts: dict[str, dict[str, object]] = {}
    for name, bundle in bundles.items():
        target = root / f"{name}.joblib"
        save_calibrator(bundle, target)
        restored = load_calibrator(target)
        inputs = frames.frames[name].loc[
            frames.frames[name]["split"] == "test", list(TEXT_FEATURE_COLUMNS)
        ]
        original = bundle.predict(inputs)
        reloaded = restored.predict(inputs)
        if not all(
            np.array_equal(left, right)
            for left, right in (
                (original.mean, reloaded.mean),
                (original.lower, reloaded.lower),
                (original.upper, reloaded.upper),
            )
        ):
            raise RuntimeError(f"model reload prediction drift: {name}")
        model_artifacts[name] = {
            "path": str(target.relative_to(Path.cwd())),
            "bytes": target.stat().st_size,
            "sha256": _sha256_file(target),
        }

    release = {
        "artifact_version": VERSION,
        "training_tier": "real-target-text-baseline",
        "tribe_enhanced": False,
        "real_target_data": True,
        "release_eligible": True,
        "random_seed": SEED,
        "feature_columns": list(TEXT_FEATURE_COLUMNS),
        "targets": {
            name: {
                "target_column": TARGETS[name],
                "rows": len(frames.frames[name]),
                "split_rows": _counts(frames.frames[name], "split"),
                "split_subjects": {
                    split: int(part["subject_id"].nunique())
                    for split, part in frames.frames[name].groupby("split")
                },
                "evaluation": metrics[name],
                "model": model_artifacts[name],
            }
            for name in TARGETS
        },
        "dropped_missing_targets": frames.dropped,
        "train_only_target_transforms": frames.transforms,
        "source_artifacts": {
            name: {
                "target_manifest_path": str(manifest_paths[name].relative_to(Path.cwd())),
                "target_manifest_sha256": _sha256_file(manifest_paths[name]),
                "target_table_path": str(table_paths[name].relative_to(Path.cwd())),
                "target_table_sha256": manifests[name]["output"]["sha256"],
                "target_table_bytes": manifests[name]["output"]["bytes"],
            }
            for name in table_paths
        },
        "software": {
            package: importlib.metadata.version(package)
            for package in ("joblib", "numpy", "pandas", "scikit-learn")
        },
        "claims": {
            "experimental": True,
            "population_level": True,
            "trained_with_real_targets": True,
            "trained_with_tribe_features": False,
            "causal_typography_claim": False,
        },
    }
    _write_json(root / "metrics.json", release)
    _write_json(args.manifest_output.resolve(), release)
    args.report_output.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.report_output.resolve().write_text(_markdown_report(release), encoding="utf-8")
    print(json.dumps(release, sort_keys=True))
    return 0


def _counts(frame: pd.DataFrame, column: str) -> dict[str, int]:
    return {str(key): int(value) for key, value in frame[column].value_counts().sort_index().items()}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _markdown_report(release: dict[str, object]) -> str:
    targets = release["targets"]
    if not isinstance(targets, dict):
        raise TypeError("release targets are invalid")
    lines = [
        "# Reading Text Baselines 0.1.0",
        "",
        "Experimental population-level baselines trained on real ROAMM, ZuCo, and DERCo targets.",
        "They use runtime text features only and do not claim TRIBE-enhanced training.",
        "",
        "| Target | Test rows | Test subjects | Metrics |",
        "|---|---:|---:|---|",
    ]
    for name in TARGETS:
        target = targets[name]
        if not isinstance(target, dict):
            raise TypeError("target report is invalid")
        evaluation = target["evaluation"]
        if not isinstance(evaluation, dict):
            raise TypeError("evaluation report is invalid")
        metric_values = evaluation["metrics"]
        if not isinstance(metric_values, dict):
            raise TypeError("metric report is invalid")
        metrics = ", ".join(
            f"{key}={float(value):.6f}" for key, value in metric_values.items()
        )
        lines.append(
            f"| {name} | {evaluation['rows']} | {evaluation['subjects']} | {metrics} |"
        )
    lines.extend(
        [
            "",
            "## Boundaries",
            "",
            "- Subject-disjoint train, validation, and test cohorts are preserved.",
            "- Target scaling is fitted on train subjects only.",
            "- Uncertainty radii are fitted on validation subjects only.",
            "- Metrics are computed on held-out test subjects only.",
            "- These models do not establish a causal typography or memory effect.",
            "- A later version may add real aligned TRIBE features under a new artifact version.",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
