#!/usr/bin/env python3
"""Verify, sandbox-convert, and prepare pinned ROAMM 1.1.0 data."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from synesthesia_research.datasets.roamm import (
    load_roamm_manifest,
    prepare_training_table,
)

DEFAULT_IMAGE = "synesthesia-roamm-converter:1.1.0"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("research/datasets/roamm/manifest.json"),
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("data/raw/roamm/ds007629-1.1.0"),
    )
    parser.add_argument(
        "--converted-root",
        type=Path,
        default=Path("data/derived/roamm/ds007629-1.1.0/converted"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/derived/roamm/ds007629-1.1.0/prepared"),
    )
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--build-image", action="store_true")
    return parser


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def ensure_image(repo_root: Path, image: str, build: bool) -> str:
    dockerfile = repo_root / "research/datasets/roamm/Dockerfile.converter"
    inspect = subprocess.run(
        ["docker", "image", "inspect", image, "--format", "{{.Id}}"],
        check=False,
        capture_output=True,
        text=True,
    )
    if build or inspect.returncode != 0:
        subprocess.run(
            [
                "docker",
                "build",
                "--file",
                str(dockerfile),
                "--tag",
                image,
                str(repo_root),
            ],
            check=True,
        )
        inspect = subprocess.run(
            ["docker", "image", "inspect", image, "--format", "{{.Id}}"],
            check=True,
            capture_output=True,
            text=True,
        )
    return inspect.stdout.strip()


def report_matches(report_path: Path, output_path: Path, source_sha256: str) -> bool:
    if not report_path.is_file() or not output_path.is_file():
        return False
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    return (
        report.get("source_sha256") == source_sha256
        and report.get("output_sha256") == sha256_file(output_path)
    )


def convert_one(
    *,
    repo_root: Path,
    raw_root: Path,
    converted_root: Path,
    image: str,
    source: dict[str, object],
) -> tuple[str, str, dict[str, object]]:
    relative = str(source["path"])
    input_path = raw_root / relative
    relative_path = Path(relative)
    output_parent = converted_root / relative_path.parent
    output_parent.mkdir(parents=True, exist_ok=True)
    output_name = relative_path.name.removesuffix(".pkl") + ".parquet"
    report_name = relative_path.name.removesuffix(".pkl") + ".report.json"
    output_path = output_parent / output_name
    report_path = output_parent / report_name
    expected_sha256 = str(source["sha256"])
    if report_matches(report_path, output_path, expected_sha256):
        return relative, "cached", json.loads(report_path.read_text(encoding="utf-8"))

    converter_script = repo_root / "research/scripts/convert_roamm_pickle.py"
    source_package = repo_root / "research/src"
    command = [
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=256m",
        "--memory",
        "3g",
        "--cpus",
        "2",
        "--pids-limit",
        "128",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--volume",
        f"{input_path}:/input/source.pkl:ro",
        "--volume",
        f"{output_parent}:/output:rw",
        "--volume",
        f"{source_package}:/app/src:ro",
        "--volume",
        f"{converter_script}:/app/convert.py:ro",
        "--env",
        "PYTHONPATH=/app/src",
        "--entrypoint",
        "python",
        image,
        "/app/convert.py",
        "--input",
        "/input/source.pkl",
        "--output",
        f"/output/{output_name}",
        "--report",
        f"/output/{report_name}",
        "--expected-bytes",
        str(source["bytes"]),
        "--expected-sha256",
        expected_sha256,
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("output_sha256") != sha256_file(output_path):
        raise ValueError(f"converted checksum mismatch: {relative}")
    if completed.stderr:
        report["converter_stderr"] = completed.stderr.strip()
    return relative, "converted", report


def main() -> int:
    args = build_parser().parse_args()
    if args.workers < 1 or args.workers > 8:
        raise ValueError("workers must be between 1 and 8")
    repo_root = Path(__file__).resolve().parents[2]
    manifest_path = args.manifest.expanduser().resolve()
    raw_root = args.raw_root.expanduser().resolve()
    converted_root = args.converted_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()

    manifest = load_roamm_manifest(manifest_path, raw_root=raw_root)
    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    image_id = ensure_image(repo_root, args.image, args.build_image)
    expected_image_id = raw_manifest["converter"].get("verified_local_image_id")
    if expected_image_id and image_id != expected_image_id:
        raise ValueError(
            f"converter image mismatch: {image_id} != {expected_image_id}"
        )
    synchronized = [
        item for item in raw_manifest["source_files"] if item["role"] == "synchronized_run"
    ]
    if len(synchronized) != 220 or manifest.source_file_count < 229:
        raise ValueError("ROAMM manifest does not contain the complete pinned corpus")

    reports: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(
                convert_one,
                repo_root=repo_root,
                raw_root=raw_root,
                converted_root=converted_root,
                image=args.image,
                source=source,
            )
            for source in synchronized
        ]
        for index, future in enumerate(as_completed(futures), start=1):
            relative, status, report = future.result()
            reports.append(report)
            print(f"[{index}/{len(futures)}] {status} {relative}", flush=True)

    audit = prepare_training_table(
        converted_root=converted_root / "derivatives/synced",
        coordinates_root=(
            raw_root / "derivatives/stimuli/wiki_stories"
        ),
        output_root=output_root,
    )
    pipeline_report = {
        "dataset_id": manifest.dataset_id,
        "dataset_version": manifest.dataset_version,
        "source_manifest_path": str(manifest_path),
        "source_manifest_sha256": sha256_file(manifest_path),
        "source_file_count": manifest.source_file_count,
        "source_bytes": manifest.total_bytes,
        "converter_image": args.image,
        "converter_image_id": image_id,
        "converted_file_count": len(reports),
        "converted_source_rows": sum(int(report["source_rows"]) for report in reports),
        "converted_fixation_rows": sum(int(report["fixation_rows"]) for report in reports),
        "training_audit": audit,
    }
    atomic_json(output_root / "pipeline_report.json", pipeline_report)
    print(json.dumps(pipeline_report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
