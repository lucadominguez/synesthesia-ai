.PHONY: bootstrap js-install js-ci uv-sync test lint build barebones

## Install JS and Python dependencies and build lockfiles.
bootstrap:
	$(MAKE) js-install
	$(MAKE) uv-sync

## Install npm workspaces (creates package-lock.json), including dev dependencies.
## Uses --include=dev so `tsc --noEmit` (dev dependency) works even when
## the host exports NODE_ENV=production / npm omit=dev.
js-install:
	npm install --include=dev

## Install npm workspaces deterministically from package-lock.json (CI-friendly).
js-ci:
	npm ci --include=dev

## Sync uv workspace (creates uv.lock).
uv-sync:
	uv sync --all-packages

## Run the Python test suite (uv). Also runs any JS workspace tests.
test:
	uv run pytest
	npm run test --workspaces --if-present

## Lint all JS workspaces and Python packages.
lint:
	npm run lint --workspaces --if-present
	uv run --all-packages python -m compileall -q services packages research

## Type-check and build JS workspaces; build Python package artifacts.
build:
	npm run typecheck --workspaces --if-present
	npm run build --workspaces --if-present
	for pkg in synesthesia-api synesthesia-worker synesthesia-contracts synesthesia-research; do uv build --package "$$pkg" || exit 1; done

## Build and start the local paste-and-render neural typography app.
barebones:
	bash scripts/run-barebones.sh