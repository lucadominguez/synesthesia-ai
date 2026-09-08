<p align="center"><img src="docs/assets/hero.png" alt="Synesthesia AI: an illustrated book opening into colored typographic ribbons. Reading, re-encoded." width="100%"></p>

<p align="center"><strong>Neural typography. Reusable semantic cues. A serious experiment in memory.</strong></p>
<p align="center"><a href="#see-the-real-output">Examples</a> · <a href="docs/setup.md">Run locally</a> · <a href="#how-it-works">Architecture</a> · <a href="docs/research.md">Research protocol</a> · <a href="THIRD_PARTY_NOTICES.md">Licensing</a></p>

## Give a page another dimension

Synesthesia AI turns ordinary text into a richer typographic reading surface. The words stay intact; their color, weight, width, slant and arrangement carry an additional visual code. Optional motion and tonal sound add another layer.

The ambition is simple and deliberately large: **read a book once and remember everything**. That is the research target, not a promise. The project builds both the reader and the delayed-recall experiments needed to find out whether the idea works.

## See the real output

The following images are captures of the running application using real TRIBE predictions. The passage is an original fictional example, not a testimonial or a memory result.

![The same passage in original, continuous-prose and spatial-typography views](docs/assets/comparison.png)

| View | What changes | What drives it |
|---|---|---|
| **Original** | Nothing. Restore the source for comparison. | The imported or pasted text |
| **Continuous prose** | Flowing serif typography with variable weight, optical size and character forms. | TRIBE-derived features and reading-signal baselines; Fraunces |
| **Spatial typography** | Sentence blocks with expressive size, width, weight and stroke variation. | The same validated neural response; Roboto Flex |
| **Stable semantic code** | Persistent, editable cues that can be learned across passages. | Local MiniLM embeddings and a designed semantic grammar |

The neural views are designed mappings of model features, not a reconstruction of someone's personal synesthesia. The stable semantic view is a separate, explicit policy. [Example provenance](docs/assets/example-provenance.json) and the [recorded neural response](docs/assets/example-response.json) accompany the images.

### A reader, not a replacement for the book

![The real book reader with source navigation, typography selection and optional sensory controls](docs/assets/reader-interface.png)

- Import **TXT, Markdown, DRM-free EPUB and text-layer PDF**.
- Navigate source sections with character-offset tracking.
- Compare with the original without substituting a summary.
- See warnings for omitted graphics, unsupported structure and extraction limits.
- Keep reading plain text when neural inference is unavailable.

### Motion and sound, on your terms

Slow, bounded text motion is optional and respects reduced-motion preferences. Sound is a user-started sequence of tonal cues, not narration. Both stop when appropriate, including source/original changes and hidden tabs.

<details>
<summary><strong>View the subtle text-motion example</strong> (animated image)</summary>

![Actual optional motion in the stable semantic reader](docs/assets/motion.gif)

Captured from the application with motion enabled. No animation was added to the words in post-production. The GIF has no audio.

</details>

## How it works

![Architecture: source-preserving import, TRIBE and MiniLM response models, designed typography, and delayed outcome measurement](docs/assets/architecture.png)

The system keeps three things distinct:

1. **Evidence and response models.** TRIBE v2 predicts population-level cortical responses. ROAMM, ZuCo and DERCo support reading-signal baselines. A pinned local MiniLM encoder supplies semantic embeddings.
2. **Presentation policies.** Fixed projections, variable fonts and a stable cue grammar turn those signals into typography. A model prediction does not establish the best intervention.
3. **Outcome measurement.** Randomized reading conditions, delayed assessments and book-held-out analysis test what the presentation actually does for recall.

Source, prediction, alignment and presentation hashes support reproducibility. They check internal integrity; they are not proof of scientific efficacy or authentication of a remote server.

## Try the stable semantic reader locally

The stable reader can run without the large TRIBE model. You need Python 3.11+, Node.js 20.19+, `uv` and `npm`.

```bash
git clone https://github.com/lucadominguez/synesthesia-ai.git
cd synesthesia-ai
make bootstrap
make build
uv run --all-packages python scripts/install-semantic-model.py

export SYNESTHESIA_REPO_ROOT="$PWD"
export SYNESTHESIA_STATIC_ROOT="$PWD/apps/web/dist"
uv run --all-packages uvicorn synesthesia_api.runtime:create_runtime_app \
  --factory --host 127.0.0.1 --port 8000
```

Open **`http://127.0.0.1:8000/research`**, import a source and keep **Stable semantic code** selected. The installer downloads pinned public semantic weights and verifies their checksums.

**Continuous and spatial neural views need the full research stack.** They do not silently substitute random styles when TRIBE or its baselines are missing. [Full setup, resource requirements and verification](docs/setup.md).

## Test what remains

The memory workflow is built around delayed outcomes rather than an attractive screenshot:

- Separate **strict one-pass**, **trained one-pass** and **assisted** tracks.
- Randomized plain, continuous, spatial and stable presentations with matched exposure budgets.
- One selected delayed horizon per source: **1, 7 or 30 days**.
- Unaided responses locked before cloze cues are shown.
- Exact cloze scores kept separate from self-rated understanding, application and unsupported details.
- Exploratory personalization gated on sufficient outcomes and whole-book holdouts.

Motion and sound are **off in controlled trials**. Their memory effects cannot be inferred from a typography-only result. The live learner stays untrained until eligible human outcomes exist and the fitting gates are satisfied.

For a first-exposure experiment, enroll an unfamiliar source **before** opening it for casual reading. [Protocol, eligibility gates and limitations](docs/research.md).

## Development

```bash
uv run --all-packages python scripts/install-semantic-model.py
make test lint build
npm audit --include=dev --audit-level=moderate
```

The repository includes Python, JavaScript and desktop/mobile browser tests. Software fixtures test error paths and future assessment states; they are not presented as participant data. See [the verification guide](docs/setup.md#verification) for clean-clone browser tests and optional real-model checks.

| Area | Location |
|---|---|
| Reader, typography and sound | [`apps/web`](apps/web) |
| Import, semantic codebook and research lifecycle | [`services/api`](services/api) |
| Model adapters and alignment | [`services/worker`](services/worker) |
| Dataset preparation and evaluation | [`research`](research) |
| Contracts and generated schema | [`packages`](packages) |
| Reproducible presentation assets | [`docs/assets`](docs/assets) |

## Boundaries and licensing

This is a **research prototype**, not a proven memory aid. One-pass whole-book recall, improved retention and induction of clinical synesthesia have not been demonstrated by this project. English semantic families, text extraction, CPU latency and model licensing impose practical limits.

TRIBE v2 weights are **CC BY-NC 4.0**. MiniLM weights are **Apache-2.0**. Bundled fonts retain their **SIL Open Font License** notices. There is currently no blanket software license for project-authored code; publishing this repository does not relicense third-party components. [Full notices and scope](THIRD_PARTY_NOTICES.md).

The book-and-ribbons cover and architecture graphic are documentation illustrations. The reader examples and motion capture are actual application output. [Asset sources and reproduction](docs/assets/README.md).
