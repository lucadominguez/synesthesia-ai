# Setup and verification

## Choose a runtime

| Runtime | Needs | Can do |
|---|---|---|
| Stable semantic reader | Python, Node, uv, pinned MiniLM files | Import books, navigate, use stable semantic typography, optional motion and sound |
| Full neural research reader | Above + Docker, TRIBE/encoder access, model files, prepared reading datasets and fitted baselines | Continuous/spatial TRIBE views and neural experimental conditions |

The semantic-only runtime is real local inference, not a fixture fallback. Attempting a TRIBE-only feature without its dependencies leaves the original text and reports the missing setup. Full randomized experiments include TRIBE conditions, so they require the complete stack.

## Stable semantic reader

From the repository root, with Python 3.11 or newer and Node.js 20.19 or newer:

```bash
make bootstrap
make build
uv run --all-packages python scripts/install-semantic-model.py
export SYNESTHESIA_REPO_ROOT="$PWD"
export SYNESTHESIA_STATIC_ROOT="$PWD/apps/web/dist"
uv run --all-packages uvicorn synesthesia_api.runtime:create_runtime_app \
  --factory --host 127.0.0.1 --port 8000
```

Visit `http://127.0.0.1:8000/research`. Import an unfamiliar source, or use your own text for casual reading. Choose **Stable semantic code**. Opening a source marks it as previously seen for first-exposure research eligibility.

The installer stores checksum-verified files in `models/cache/semantic-minilm/`. Fonts are bundled; the reader does not need an external font CDN. A fresh model installation needs internet access; already verified semantic files can be reused offline.

Browser identity is an HttpOnly/SameSite cookie. Source text and research records are stored in SQLite, not a cross-device account. Set `SYNESTHESIA_RESEARCH_DB` to choose the database location. Clearing the identifying cookie loses access to that profile. Export permitted completed work first. Unfinished-study exports are blocked to protect the exposure protocol.

## Full TRIBE setup

This is not a one-command lightweight model install. The neural path uses a large research stack and gated encoder access.

1. Review the upstream licenses in [third-party notices](../THIRD_PARTY_NOTICES.md). Obtain the gated text encoder access and configure `HF_TOKEN` privately in your runtime environment. Never commit credentials.
2. Acquire the public research sources recorded in [`research/datasets`](../research/datasets). Keep raw data outside Git. Dataset-specific preparation scripts are in [`research/scripts`](../research/scripts); use each script's `--help` for its actual required paths.
3. Prepare these real target tables:
   - `data/derived/roamm/ds007629-1.1.0/prepared/roamm_training.parquet`
   - `data/derived/zuco/prepared/zuco_training.parquet`
   - `data/derived/derco/prepared/derco_training.parquet`
4. Build the pinned worker images:

```bash
docker build -f services/worker/Dockerfile.cuda -t synesthesia-worker:tribe-af58661 .
docker build -f services/worker/Dockerfile.runtime -t synesthesia-worker:text-spatial-0.2.0 .
make barebones
```

The launcher fits missing real-target reading baselines, builds the web app and starts the API on `http://127.0.0.1:8000`. It reports absent target tables instead of manufacturing training data. Data manifests record source versions, preprocessing and checksums; generated model caches and database files are not distributed with this repository.

CUDA is selected only when at least 40,000,000,000 bytes of VRAM are available. Other machines use the explicit slow-CPU path; that is a routing rule, not a claim that 40 GB of host RAM suffices. Allow substantial host memory and disk for the model stack. Exact requirements depend on the configured upstream encoders.

The neural API accepts up to 120 words and 2,000 Unicode codepoints per request. It allows one active inference per API process and has a 15-minute worker timeout. Run one Uvicorn worker. Exact-source response caching avoids repeat inference within that process. A service restart clears it. No paid model API is required by the reader.

## Verification

Basic gates do not require downloaded TRIBE weights. The HTTP lifecycle integration test does use the real pinned MiniLM model, so install it **before** running tests:

```bash
uv run --all-packages python scripts/install-semantic-model.py
make test lint build
npm audit --include=dev --audit-level=moderate
```

For browser tests, first start the semantic runtime above, then run in another terminal:

```bash
npx playwright install chromium
SYNESTHESIA_E2E_URL=http://127.0.0.1:8000 \
  npm run test:e2e --workspace @synesthesia/web
```

On a fresh Linux machine, Playwright may need its OS dependencies installed with `npx playwright install --with-deps chromium`. Neural failure, assessment-deadline and some rendering regression cases use explicitly controlled software fixtures. The real book-import case uses the local semantic encoder.

With a fully prepared real-model server:

```bash
VERIFY_URL=http://127.0.0.1:8000 node scripts/verify-live.mjs
VERIFY_URL=http://127.0.0.1:8000 node scripts/verify-memory-live.mjs
```

These real-model checks must fail rather than substitute fixture predictions. The memory verifier uses its own browser profile and deletes its test book afterward. Never run verification with a person's normal browser profile or record synthetic retention outcomes in a real study.

## Deployment scope

Keep this research service on localhost or an authenticated private network. The anonymous-cookie model is not a complete public multi-tenant security design. This repository does not advertise a public hosted reader. Do not expose a research instance containing book text or answers directly to the internet.
