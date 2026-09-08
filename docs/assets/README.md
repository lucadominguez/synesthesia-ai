# Presentation assets

## What each asset represents

- `hero.png` and `social-preview.png`: original conceptual cover artwork. The book, ribbons and typography are illustrative, not model outputs or a brain scan. Editable source: `hero.html`.
- `architecture.png`: an explanatory diagram of the implemented model/policy/measurement separation. Editable source: `architecture.html`.
- `original.png`, `continuous.png`, `spatial.png`, `stable.png`: tightly cropped captures of the actual reader using one authored fictional passage.
- `comparison.png`: the original, continuous and spatial captures laid out with editorial labels. The word rendering inside each image is not redesigned in the compositor. Generated source: `comparison.html`.
- `reader-interface.png`: the actual book-reader controls and reading surface.
- `motion.gif`: captured frames of the real optional stable-reader animation. No word motion was added during conversion; GIF timing uses recorded capture timestamps. It contains no sound.
- `example-response.json`: the recorded real neural response used for the passage.
- `example-provenance.json`: source text/hash, real model identity, semantic model identity, mode checks and frame timing. It contains no claims about human memory.

The fictional character and passage are illustrative text, not a case study. No user-imported book or private study result was used. Screenshots were taken in an isolated verification profile, followed by deletion of its test book and state read-back.

## Reproduce

Install the repository dependencies and Playwright's Chromium, then point at your **fully configured real-model** reader:

```bash
PREVIEW_URL=http://127.0.0.1:8000 node scripts/capture-publication.mjs
node scripts/render-publication.mjs
uv run --with Pillow python scripts/encode-publication.py
```

The capture script rejects a non-real model result, checks exact source text and preserves model identity. The rendering script uses the checked-in HTML and locally installed fonts. It does not need a remote image generator or font CDN.

PNG captures are committed so GitHub can display them without running a model. The archived response is a recorded example, not a fallback used by the production API. Raw capture frames use a temporary directory; the provenance retains their timing. `encode-publication.py` preserves those intervals, checks for real pixel changes and generates the motion GIF and social-preview PNG.

Font licensing is documented in [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md). Concept illustrations and actual screenshots are intentionally kept distinct.
