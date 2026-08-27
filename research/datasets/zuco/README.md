# ZuCo 1.0 and 2.0 calibration data

This adapter uses the official OSF releases:

- ZuCo 1.0: https://osf.io/q3zws/
- ZuCo 2.0: https://osf.io/2urht/
- OSF API license record: https://api.osf.io/v2/licenses/563c1cf88c5e4a3877f9e96a/

Both releases are licensed under Creative Commons Attribution 4.0 International. `manifest.json` pins every consumed OSF node, file ID, file version, byte size, SHA-256, and download URL.

## Selected inputs

- ZuCo 1.0: all 12 subject-level MATLAB feature files for sentiment reading, normal reading, and task-specific reading.
- ZuCo 2.0: all 18 subject-level normal-reading MATLAB feature files.
- All task-material files from both releases.
- The official ZuCo 1.0 Python loader files.

Raw EEG, raw eye-tracking, and duplicate intermediate files are excluded. The normal-reading calibrator does not consume the ZuCo 2.0 task-specific-reading files.

ZuCo 1.0 uses MATLAB v7 files read with SciPy. ZuCo 2.0 uses MATLAB v7.3 HDF5 files read with h5py. The v7.3 reader dereferences only the sentence text, word text, gaze measures, and selected EEG feature arrays; it never loads the raw EEG datasets.

## Output columns

Each row contains:

- immutable source `document_id`, `start`, `end`, and exact `text` slice;
- versioned subject, task, and subject-disjoint split;
- gaze duration (`GD`), total reading time (`TRT`), first-fixation duration (`FFD`), and fixation count;
- theta, alpha, and beta features computed as the finite mean of the two published `TRT` sub-band electrode vectors.

Missing published measurements remain null. They are never converted to zero. A sentence is dropped if its word records cannot map exactly into the published sentence text.

## Reproduce

```bash
uv run --package synesthesia-research python research/scripts/prepare_zuco.py \
  --manifest research/datasets/zuco/manifest.json \
  --raw-root data/raw/zuco \
  --output-root data/derived/zuco/prepared
```

The command verifies all source checksums before loading MATLAB data and writes `zuco_training.parquet`, `documents.json`, `audit.json`, and `pipeline_report.json` atomically where applicable.
