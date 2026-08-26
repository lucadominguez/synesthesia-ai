#!/usr/bin/env bash
set -euo pipefail

IMAGE="${SYNESTHESIA_TRIBE_IMAGE:-synesthesia-worker:tribe-af58661}"
INPUT="${1:-}"
OUTPUT="${2:-artifacts/smoke}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

if [[ -z "$INPUT" || ! -f "$INPUT" ]]; then
  printf 'usage: %s INPUT.txt [OUTPUT_DIR]\n' "$0" >&2
  exit 64
fi
if [[ -z "${HF_TOKEN:-}" ]]; then
  printf 'HF_TOKEN is required for meta-llama/Llama-3.2-3B access\n' >&2
  exit 64
fi

INPUT="$(realpath "$INPUT")"
mkdir -p "$ROOT/data/model-cache" "$OUTPUT"
OUTPUT="$(realpath "$OUTPUT")"

docker run --rm --gpus all \
  -e HF_TOKEN \
  -v "$ROOT/data/model-cache:/models" \
  -v "$INPUT:/input/source.txt:ro" \
  -v "$OUTPUT:/out" \
  "$IMAGE" \
  smoke --input /input/source.txt --output /out --cache-root /models --device cuda

python3 - "$OUTPUT" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
required = {
    "predictions.npy",
    "events.json",
    "segments.json",
    "run.json",
    "checksums.json",
}
missing = sorted(name for name in required if not (root / name).is_file())
if missing:
    raise SystemExit(f"missing smoke artifacts: {missing}")
run = json.loads((root / "run.json").read_text(encoding="utf-8"))
if run.get("is_real_inference") is not True or run.get("model_mode") != "real":
    raise SystemExit("run.json does not certify real inference")
predictions = np.load(root / "predictions.npy", allow_pickle=False)
if predictions.ndim != 2 or predictions.shape[1] != 20_484:
    raise SystemExit(f"unexpected prediction shape: {predictions.shape}")
if predictions.shape[0] < 1 or not np.isfinite(predictions).all():
    raise SystemExit("predictions are empty or non-finite")
checksums = json.loads((root / "checksums.json").read_text(encoding="utf-8"))
for filename, expected in checksums.items():
    actual = "sha256:" + hashlib.sha256((root / filename).read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"checksum mismatch: {filename}")
print(
    json.dumps(
        {
            "shape": list(predictions.shape),
            "dtype": str(predictions.dtype),
            "prediction_sha256": run["prediction_sha256"],
            "device": run["device"],
        },
        sort_keys=True,
    )
)
PY
