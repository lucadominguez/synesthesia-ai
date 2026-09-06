"""Command-line smoke harness for pinned TRIBE inference."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from .tribe.base import prediction_array_npy_bytes
from .tribe.real import RealTribeAdapter, RealTribePrediction


class AdapterLike(Protocol):
    def predict(self, text: str) -> RealTribePrediction: ...


class AdapterFactory(Protocol):
    def __call__(
        self,
        *,
        cache_root: str | Path,
        device: str,
        allow_slow_cpu: bool,
    ) -> AdapterLike: ...


def write_smoke_artifacts(
    *,
    result: RealTribePrediction,
    source_text: str,
    output_root: str | Path,
) -> dict[str, object]:
    """Write the complete, checksum-addressed real inference smoke payload."""

    if not isinstance(result, RealTribePrediction) or not result.is_real_inference:
        raise ValueError("smoke artifact output requires a real TRIBE prediction")
    if not isinstance(source_text, str) or not source_text:
        raise ValueError("source_text must be a non-empty string")

    root = Path(output_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    predictions_bytes = prediction_array_npy_bytes(result.predictions)
    if _sha256_bytes(predictions_bytes) != result.prediction_sha256:
        raise ValueError("prediction artifact hash does not match validated output")

    events_bytes = _json_bytes(_json_safe(result.events))
    segments_bytes = _json_bytes(_json_safe(result.segments))
    run: dict[str, object] = {
        "run_format_version": 1,
        "is_real_inference": True,
        "model_mode": "real",
        "source_revision": result.source_revision,
        "checkpoint_revision": result.checkpoint_revision,
        "prediction_sha256": result.prediction_sha256,
        "source_text_sha256": _sha256_bytes(source_text.encode("utf-8")),
        "input_protocol": result.input_protocol,
        "shape": list(result.predictions.shape),
        "dtype": str(result.predictions.dtype),
        "device": {
            "requested": result.device.requested_device,
            "cuda_available": result.device.cuda_available,
            "name": result.device.device_name,
            "total_vram_bytes": result.device.total_vram_bytes,
        },
    }
    run_bytes = _json_bytes(run)
    artifacts = {
        "predictions.npy": predictions_bytes,
        "events.json": events_bytes,
        "segments.json": segments_bytes,
        "run.json": run_bytes,
    }
    for filename, payload in artifacts.items():
        (root / filename).write_bytes(payload)
    checksums = {
        filename: _sha256_bytes(payload) for filename, payload in artifacts.items()
    }
    (root / "checksums.json").write_bytes(_json_bytes(checksums))
    return run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="synesthesia-worker")
    subparsers = parser.add_subparsers(dest="command", required=True)
    smoke = subparsers.add_parser("smoke", help="run pinned TRIBE text inference")
    source = smoke.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="inline source text")
    source.add_argument("--input", type=Path, help="UTF-8 source text file")
    smoke.add_argument("--output", type=Path, default=Path("/out"))
    smoke.add_argument(
        "--cache-root",
        type=Path,
        default=Path(os.environ.get("SYNESTHESIA_MODEL_CACHE", "/models")),
    )
    smoke.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    smoke.add_argument("--allow-slow-cpu", action="store_true")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    adapter_factory: AdapterFactory = RealTribeAdapter,
) -> int:
    args = build_parser().parse_args(argv)
    if args.command != "smoke":
        raise RuntimeError(f"unsupported command: {args.command}")
    try:
        text = (
            args.input.read_text(encoding="utf-8")
            if args.input is not None
            else args.text
        )
        adapter = adapter_factory(
            cache_root=args.cache_root,
            device=args.device,
            allow_slow_cpu=args.allow_slow_cpu,
        )
        result = adapter.predict(text)
        summary = write_smoke_artifacts(
            result=result,
            source_text=text,
            output_root=args.output,
        )
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(summary, sort_keys=True))
    return 0


def _sha256_bytes(payload: bytes) -> str:
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def _json_bytes(value: object) -> bytes:
    return (
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")


def _json_safe(value: object) -> object:
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("artifact JSON cannot contain non-finite floats")
        return value
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        converted: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("artifact JSON object keys must be strings")
            converted[key] = _json_safe(item)
        return converted
    if isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    ):
        return [_json_safe(item) for item in value]
    raise TypeError(f"artifact value is not JSON serializable: {type(value).__name__}")


if __name__ == "__main__":
    raise SystemExit(main())
