# Synesthesia AI

Experimental neural-fingerprint typography for readable text.

Synesthesia AI preserves source text exactly while changing only text properties such as color, font family, weight, width, slant, scale, spacing, baseline, and bounded motion. It does not add images, symbols, summaries, scenery, audio, cards, or memory-palace content.

The mapping is experimental. It visualizes predicted population-level neural and reading signals. It does not claim to induce clinical synesthesia, improve memory, or identify causally optimal typography.

## Bare-bones local usage

Prerequisites:

- Node.js 20.19 or newer;
- `npm` and `uv`;
- the prepared ROAMM, ZuCo, and DERCo target tables under `data/derived/`;
- gated Hugging Face access for the TRIBE v2 Llama text encoder, configured server-side as `HF_TOKEN`;
- enough disk and memory for the pinned model stack.

Install dependencies:

```bash
make bootstrap
```

Start the local paste-and-render page:

```bash
make barebones
```

Open:

```text
http://127.0.0.1:8000
```

Paste a short passage and select **Analyze**. The source appears immediately as plain text. Neural styling is applied atomically only after real inference, alignment, model, and provenance checks succeed.

`make barebones` performs a production Vite build, trains missing real-target text baselines when the three prepared target tables are available, then serves the page and synchronous API through Uvicorn.

## CPU and GPU behavior

Device selection is automatic:

- CUDA with at least 40,000,000,000 bytes of VRAM uses the GPU path;
- every other machine uses the explicit slow-CPU path;
- the API and browser response schema are identical across both paths.

CPU inference is real but slow. Keep the first passage short. Attaching a qualifying GPU changes latency, not the browser workflow.

There is no fixture fallback. Missing Hugging Face access, model failures, alignment failures, nonfinite output, checksum drift, or incomplete provenance leave the reader as unchanged plain text and show an error outside the reading surface.

## Neural and reading stack

- TRIBE v2 supplies real cortical predictions with 20,484 features per time row.
- A deterministic seven-stat cortical summary drives the initial typography policy.
- ROAMM supplies real mind-wandering targets.
- ZuCo 1.0 and 2.0 supply real reading-time targets.
- DERCo supplies real cloze-probability and N400 targets.
- Subject-disjoint text-feature baselines estimate attention risk, processing load, surprisal, and semantic salience.
- Every styled word carries source, prediction, device, alignment, calibrator, neural-summary, policy, and style hashes.

The current baseline report is stored at:

```text
artifacts/reports/reading-text-baselines-0.1.0.md
```

The text baselines are honestly labeled `tribe_enhanced: false`. A later artifact version can add aligned real TRIBE training features after GPU corpus processing. Existing artifacts are never silently relabeled.

## Deferred scope

The bare-bones version intentionally excludes EPUB, PDF, and URL import; durable jobs; SQLite; SSE; IndexedDB; document libraries; accounts; billing; and public deployment.

## Verification

```bash
make test
make lint
make build
npm audit --include=dev --audit-level=moderate
```

## Licensing

TRIBE v2 weights use CC BY-NC 4.0. This renderer is a non-commercial research prototype unless that model dependency is replaced or separately licensed.