# DERCo calibration data

Official sources:

- OSF dataset: https://osf.io/rkqbu/
- OSF schema: https://osf.io/rkqbu/wiki/Schema/
- Scientific Data article: https://pmc.ncbi.nlm.nih.gov/articles/PMC11464549/
- Preprocessing repository: https://github.com/Tayerquach/DERCo

The dataset is licensed under Creative Commons Attribution 4.0 International. `manifest.json` records all 237 OSF file IDs, file versions, byte sizes, SHA-256 values, download URLs, and roles. It also pins preprocessing revision `95681e694ce06d529434077d1b827a04e90cba9f` and Git blob identities for every consumed repository file.

## Selected inputs

- All 110 preprocessed word-level EEG FIF files for 22 participants and five articles.
- Behavioral next-word prediction, question, prior-experience, and questionnaire files.
- EEG-participant comprehension answers.
- Five safe, non-pickle article sentence arrays and five aggregated cloze tables from the pinned repository.

Raw EEG identities remain fully pinned in the manifest but are not duplicated locally. Subjects `QPF42` and `USQ95` are excluded from release training outputs because the paper excludes them from analysis for excessive eye movements. Their source files remain identity-pinned.

## Verified joins and targets

Rows are joined using all of:

- article ID;
- parsed source word index;
- published `WordID`;
- exact normalized token equality;
- exact cloze-probability equality between FIF metadata and the independent behavioral table.

No positional fallback is allowed. Mismatches are dropped with an explicit reason.

N400 values follow the paper's technical validation: mean EEG amplitude in microvolts across Fz, Cz, Pz, and Oz over the inclusive 300-500 ms post-stimulus window. Comprehension is the proportion of the five official story questions answered correctly for each participant/article.

Every output word maps to an exact immutable source slice and canonical grapheme-safe span. Splits are participant-disjoint.

## Reproduce

```bash
uv run --package synesthesia-research python research/scripts/prepare_derco.py \
  --manifest research/datasets/derco/manifest.json \
  --raw-root data/raw/derco \
  --output-root data/derived/derco/prepared
```

The command verifies every selected file before loading FIF data and writes `derco_training.parquet`, `documents.json`, `audit.json`, and `pipeline_report.json`.
