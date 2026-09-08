# Third-party notices and licensing scope

This notice identifies important upstream components. It does not replace their full license texts or grant rights that the project does not own.

## Project-authored code

No blanket software license has been selected for the original application code in this repository. Public availability is not a blanket permission to reuse or relicense it. Any future project license must remain separate from model, dataset and font terms. This presentation update does not change existing third-party terms.

## Models and reading data

| Component | Source | Recorded terms and scope |
|---|---|---|
| TRIBE v2 | [facebookresearch/tribev2](https://github.com/facebookresearch/tribev2) | The checkpoint is recorded as **CC BY-NC 4.0**. Non-commercial restrictions apply; inspect upstream code and checkpoint terms separately. |
| TRIBE text encoder and other upstream dependencies | Upstream TRIBE configuration and pinned worker requirements | Some access is gated. Each encoder retains its own license and access conditions; this repository does not grant access. |
| all-MiniLM-L6-v2 | [sentence-transformers model repository](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | **Apache-2.0**. The installer pins the revision and verifies file hashes. |
| ROAMM dataset | [OpenNeuro ds007629, version 1.1.0](https://openneuro.org/datasets/ds007629/versions/1.1.0) | Recorded **CC0-1.0** dataset terms. The separate [ROAMM code](https://github.com/GlassBrainLab/ROAMM) is recorded as MIT. |
| ZuCo 1.0 and 2.0 | [Dataset manifest](research/datasets/zuco/manifest.json) | Recorded **CC BY 4.0**. Preserve source attribution and version details. |
| DERCo | [Dataset manifest](research/datasets/derco/manifest.json) and [preprocessing repository](https://github.com/Tayerquach/DERCo) | Dataset terms recorded as **CC BY 4.0**; upstream preprocessing code and assets retain their own notices. |

Raw corpora, private book imports, participant answers, gated model weights, tokens and local databases are not part of the public presentation payload. Acquisition and transformation manifests retain source identities and checksums for reproducibility.

## Fonts

- **Fraunces** is used in continuous prose and documentation artwork. Its bundled [SIL Open Font License notice](apps/web/src/assets/LICENSE-fraunces.txt) is retained.
- **Roboto Flex** is used in spatial/semantic typography and documentation artwork. The [bundled font notice](apps/web/public/assets/type-review/LICENSE-roboto-flex.txt) is retained; the npm font package also carries its upstream license.

Other npm and Python dependencies retain the licenses distributed with their packages. Lockfiles pin dependency versions; they do not relicense those dependencies.

## Presentation assets

The book-and-ribbons cover and architecture diagram are original documentation graphics. Example screenshots are generated from an authored fictional passage using the application. They are not participant records, brain scans, testimonials or evidence that recall improved. Asset source files and capture provenance are documented in [docs/assets/README.md](docs/assets/README.md).
