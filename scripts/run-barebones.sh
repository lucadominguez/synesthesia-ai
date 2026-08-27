#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
WEB_DIST="$ROOT/apps/web/dist"
MODEL_ROOT="$ROOT/data/derived/calibrators/text-baseline-0.1.0"
MANIFEST="$ROOT/artifacts/manifests/reading-text-baselines-0.1.0.json"
REPORT="$ROOT/artifacts/reports/reading-text-baselines-0.1.0.md"

for command in uv npm; do
  if ! command -v "$command" >/dev/null 2>&1; then
    printf 'Missing required command: %s\n' "$command" >&2
    exit 2
  fi
done

cd "$ROOT"

models=(attention processing surprisal salience)
missing_model=0
for model in "${models[@]}"; do
  if [[ ! -s "$MODEL_ROOT/$model.joblib" ]]; then
    missing_model=1
  fi
done

if [[ "$missing_model" -eq 1 ]]; then
  roamm="data/derived/roamm/ds007629-1.1.0/prepared/roamm_training.parquet"
  zuco="data/derived/zuco/prepared/zuco_training.parquet"
  derco="data/derived/derco/prepared/derco_training.parquet"
  for table in "$roamm" "$zuco" "$derco"; do
    if [[ ! -s "$table" ]]; then
      printf 'Missing real training table: %s\n' "$table" >&2
      printf 'Prepare ROAMM, ZuCo, and DERCo before starting the renderer.\n' >&2
      exit 2
    fi
  done
  mkdir -p "$MODEL_ROOT"
  printf 'Training missing real-target reading baselines...\n'
  uv run --package synesthesia-research python research/scripts/train_text_baselines.py \
    --roamm "$roamm" \
    --zuco "$zuco" \
    --derco "$derco" \
    --roamm-manifest artifacts/manifests/roamm-1.1.0.json \
    --zuco-manifest artifacts/manifests/zuco-word-targets-1.0.0.json \
    --derco-manifest artifacts/manifests/derco-word-targets-1.0.0.json \
    --output "$MODEL_ROOT" \
    --manifest-output "$MANIFEST" \
    --report-output "$REPORT" \
    >"$MODEL_ROOT/training.log"
fi

npm --workspace @synesthesia/web run build
if [[ ! -s "$WEB_DIST/index.html" ]]; then
  printf 'Browser build did not produce %s/index.html\n' "$WEB_DIST" >&2
  exit 2
fi

export SYNESTHESIA_REPO_ROOT="$ROOT"
export SYNESTHESIA_STATIC_ROOT="$WEB_DIST"
export SYNESTHESIA_BASELINE_MANIFEST="$MANIFEST"
export SYNESTHESIA_MODEL_CACHE="${SYNESTHESIA_MODEL_CACHE:-$ROOT/data/models}"
export PYTHONUNBUFFERED=1
unset HF_HUB_OFFLINE

printf 'Synesthesia AI: http://%s:%s\n' "$HOST" "$PORT"
exec uv run --package synesthesia-api uvicorn \
  synesthesia_api.runtime:create_runtime_app \
  --factory \
  --host "$HOST" \
  --port "$PORT"
