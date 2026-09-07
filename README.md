# Synesthesia AI

Experimental neural-fingerprint typography for readable text.

Synesthesia AI preserves source text exactly while changing text properties such as color, font family, weight, width, slant, scale, spacing, baseline, and bounded motion. Optional, user-started tonal sound is now supported. The reading surface does not add images, symbols, summaries, scenery, cards, or memory-palace content. Research controls remain outside the exact-source document.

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
docker build -f services/worker/Dockerfile.cuda -t synesthesia-worker:tribe-af58661 .
docker build -f services/worker/Dockerfile.runtime -t synesthesia-worker:text-spatial-0.2.0 .
make barebones
```

Open:

```text
http://127.0.0.1:8000
```

Paste a short passage and select **Analyze**. The source appears immediately as plain text with an approximate CPU time range and actual elapsed time. The estimate learns from similar completed runs in this browser, excludes response-cache hits, and admits overruns rather than displaying fabricated progress. Neural styling is applied atomically only after real inference, alignment, model, provenance and variable-font loading checks succeed. On success, the editor collapses and the transformed text receives focus.

`make barebones` performs a production Vite build, trains missing real-target text baselines when the three prepared target tables are available, then serves the page and synchronous API through Uvicorn.

## Owner's Windows laptop access

The installed private bridge exposes the reader on that laptop at `http://127.0.0.1:18010/`. It is managed on the VPS by `synesthesia-laptop-tunnel.service` using the existing authenticated SSH connection toward the laptop. The Windows listener is loopback-only. This alternative avoids the observed Windows outbound denial of Tailscale addresses without disabling VPN/firewall/antivirus protection or publishing the reader. It reconnects when the laptop returns online. The localhost URL is laptop-specific, not a link for another device.

## CPU and GPU behavior

Device selection is automatic:

- CUDA with at least 40,000,000,000 bytes of VRAM uses the GPU path;
- every other machine uses the explicit slow-CPU path;
- the API and browser response schema are identical across both paths.

CPU inference is real. Requests are limited to 120 words and 2,000 Unicode codepoints, one active request per API process, and a 15-minute worker timeout with owned-container cleanup. Duplicate requests receive HTTP 429 rather than starting competing model loads. Run only one Uvicorn worker on this host.

The exact text is converted directly to contextual Word events at one second per word, matching the model timestep. This explicit experimental schedule is not measured reading time and does not simulate natural reading speed. Missing audio/video modalities are zero inputs. Pasted text is no longer sent to Google speech synthesis or retranscribed by Whisper. The model feature cache remains on the server.

Up to eight exact-source predictions are reused in process memory. Device-route changes clear that cache; service restart clears it too. Styling is always recomputed against the versioned policy and calibrators. Nothing is silently treated as new inference on a cache hit. Attaching a qualifying GPU changes latency, not the browser workflow.

There is no fixture fallback. Missing Hugging Face access, model failures, alignment failures, nonfinite output, checksum drift, or incomplete provenance leave the reader as unchanged plain text and show an error outside the reading surface.

## Neural and reading stack

- TRIBE v2 supplies real cortical predictions with 20,484 features per time row.
- Version `tribe-spatial-dct-0.2.0` computes seven fixed cosine projections over the ordered cortical vertices. Unlike whole-brain histogram statistics, it retains spatial information. These are mathematical projections, not anatomical ROI labels or learned semantic factors.
- Policy `tribe-spatial-typography-0.2.0` uses fixed sensitivity, bounded contrast and real bundled Roboto Flex weight/width/slant axes. There are no word hashes, random styles, or per-passage fitted color scales.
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

## Inspect and compare

The reader includes both approved visual directions, powered by the **same analysis**:

- **Continuous prose** (default): Fraunces serif weight, optical size, softness and wonky-form axes vary smoothly across grapheme clusters. Combining marks remain intact; joining scripts retain whole-word shaping.
- **Spatial typography**: Roboto Flex size, width, weight, grade and stroke axes compose the passage in sentence blocks. Sentence boundaries are an explicit layout rule, not a newly inferred neural signal. Copying preserves source whitespace instead of adding layout-only line breaks.

Both use the existing seven real word-context spatial projections and reading-model values after full checksum validation. Presentation version `neural-type-directions-1.0.0` is a designed visualization, not a newly trained decoder or independently predicted letter responses. Neither mode uses alphabet palettes, random jitter, keyword colors or word hashes. Fonts are bundled under the SIL Open Font License. Switching directions rerenders the validated response without another API request. Earlier **Synaesthetic**, **Vivid words** and **Standard** views remain available under Earlier renderers.

Use **Show original / Show neural** to compare without rerunning inference; all parent and child styles are reset in original view. **Technical details / JSON (optional)** stays collapsed below the text. Clicking a glyph selects its word without opening JSON. The inspector shows the original policy style separately from actually applied word/glyph CSS, alongside actual vector projections, source offsets, alignment, model and calibrator identities. Full style and provenance SHA-256 values use RFC 8785 canonical JSON and are recomputed by the browser before rendering. Checksums establish internal integrity, not cryptographic proof of model execution or server authentication.

Identical cortical vectors remain identically mapped for identical reading signals. Distinct predictions are not forced to look different through fabricated jitter. There is no claim that the color of a word represents its literal meaning or a perceived synesthetic color.

## Book and memory research

Open `/research` (on the configured laptop: `http://127.0.0.1:18010/research`).

1. **Read:** Import UTF-8 TXT/Markdown, a DRM-free EPUB, or a text-layer PDF. The canonical extracted text is preserved with source offsets and chapter navigation. Limits: 8 MiB upload, one million extracted characters, bounded archive expansion and isolated PDF parsing. PDF layout, graphics and non-text content are not encoded; extraction warnings explain exclusions. Scans without text require OCR elsewhere.
2. **Learn the code:** Stable mode uses pinned, local `sentence-transformers/all-MiniLM-L6-v2` ONNX embeddings. Eight coarse English semantic families drive a designed cue grammar. Within-family weight/width/slant vary through fixed embedding coordinates. Concept IDs are identifiers, not random style seeds. Corrections persist in this browser profile. This is not a trained memory prescription or independently decoded letter response.
3. **Use optional senses:** Click **Text motion** for slow typographic breathing, or **Play sound** for a short sequence of sampled tonal cues. Sound is not narration. It requires a click, has bounded digital gain and stops on source/original changes or tab hiding. Device volume still matters. Motion respects reduced-motion preferences.
4. **Test an unfamiliar source:** Enroll before opening it. At least four passages are needed. Strict, trained and assisted tracks are separate. Code-recognition exercises unlock the trained track; they do not establish training efficacy. Blocks randomize plain, continuous, spatial and stable presentations. Visible exposure budgets use 180 words/minute with a ten-second floor. CPU preparation is excluded. A consumed exposure stays concealed, including after reload. Interrupted, reopened passages are excluded from model fitting.
5. **Return for the delayed test:** Choose one horizon per source: 1, 7 or 30 days. Server time enforces the delay. Return to the same browser profile and reload the page when due. Lock unaided recall, relationships and application responses before seeing cloze cues. Exact cued recall is auto-scored; comprehension, application and unsupported details are separately self-rated. One scheduled test per source avoids adding repeated-test practice to strict/trained conditions. Assisted practice is explicitly separate.
6. **Fit only from outcomes:** The learner requires at least 80 eligible delayed cloze outcomes from four source books, twelve per condition and both score classes. This is an engineering floor, not a statistical power calculation. It separates track, horizon and corrected grammar, holds out entire books, excludes exact duplicated passages, and compares semantic-only against semantic-plus-neural models. The additional 32 fixed cortical DCT projections have independent lineage and are not anatomical ROI labels. No recommendation is produced without a held-out predictive gain. Predictive gain is not causal memory improvement.

Sound and motion stay **off in controlled trials**, so their effects are not confounded with typography. Their memory effects remain untested. The learner cannot silently credit them with a static-condition result.

Source, progress and responses persist in browser-scoped SQLite records, protected by a random HttpOnly/SameSite cookie and same-origin checks. This is not a cross-device account system. Clearing cookies loses access to that browser profile. Export completed work first; exports contain private source text and answers. Source/answer export is blocked during unfinished studies. Deleting a book deletes its studies and invalidates fitted policies. No synthetic participant data is seeded into production.

Install the additional pinned semantic weights once:

```bash
npm install --include=dev
uv sync --all-packages
uv run --all-packages python scripts/install-semantic-model.py
```

Semantic weights are Apache-2.0 and are verified against recorded SHA-256 values. TRIBE retains its non-commercial license. Whole-book recall, unaided recall accuracy and retention benefits are **not established** by passing software tests.

Still outside scope: URL import, OCR/figure understanding, cross-device accounts, billing and public deployment. Real TRIBE preprocessing remains slow on CPU and resumes one passage at a time; the stable semantic reader does not require a TRIBE call.

## Verification

```bash
make test
make lint
make build
npm audit --include=dev --audit-level=moderate
SYNESTHESIA_E2E_PORT=8011 npm run test:e2e --workspace @synesthesia/web
# With the real server running, no mocked API calls:
VERIFY_URL=http://127.0.0.1:8011 node scripts/verify-live.mjs
# Real model + semantic reader + sound waveform and responsive checks:
VERIFY_URL=http://127.0.0.1:8011 node scripts/verify-memory-live.mjs
```

## Licensing

TRIBE v2 weights use CC BY-NC 4.0. This renderer is a non-commercial research prototype unless that model dependency is replaced or separately licensed.