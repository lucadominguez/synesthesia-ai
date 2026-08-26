#!/usr/bin/env python3
"""Build a deterministic neural-style PCA basis from prediction artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from synesthesia_research.basis import (
    build_basis,
    discover_prediction_batches,
    validate_corpus_manifest,
    write_basis_artifact,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--corpus-manifest",
        type=Path,
        default=Path("research/corpus/manifest.json"),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow-fixture", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    corpus = validate_corpus_manifest(args.corpus_manifest)
    batches = discover_prediction_batches(
        args.prediction_root,
        allow_fixture=args.allow_fixture,
    )
    basis = build_basis(
        batches,
        seed=args.seed,
        allow_fixture=args.allow_fixture,
    )
    manifest = write_basis_artifact(
        basis,
        output_root=args.output,
        corpus_manifest_sha256=corpus.manifest_sha256,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
