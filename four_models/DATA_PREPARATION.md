# Lunar-G2R data preparation

Use `prepare_lunarg2r.py` to join the official headerless train/validation/test
CSV files to extracted metadata JSON and, once available, extracted DEM and
render/image folders.

## 1. Install

```bash
pip install pandas
```

## 2. Extract metadata

Extract `metadata.zip` so the JSON files are under a folder such as
`data/metadata/metadata_<sample-id>.json`.

## 3. Validate IDs and metadata first

```bash
python four_models/prepare_lunarg2r.py \
  --train-csv data/train_dataset.csv \
  --val-csv data/val_dataset.csv \
  --test-csv data/tst_dataset.csv \
  --metadata-dir data/metadata \
  --output data/manifests
```

## 4. Add raster folders after extraction

```bash
python four_models/prepare_lunarg2r.py \
  --train-csv data/train_dataset.csv \
  --val-csv data/val_dataset.csv \
  --test-csv data/tst_dataset.csv \
  --metadata-dir data/metadata \
  --dem-dir data/dem \
  --image-dir data/render \
  --output data/manifests \
  --require-paired
```

The script writes one manifest per official split. It preserves the supplied
geographic split and checks for cross-split sample-ID leakage. It records
incidence, solar azimuth, phase/emission angles, coordinates, LRO image ID,
and source texture reference when present.

### Important scientific safeguards

- CSV files are read as **headerless** one-column files.
- Labels are always initialized to `-1` (unlabelled). The sorter does not infer
  crater/mound labels from brightness, filenames, or Sun direction.
- The DEM-based annotation stage must be a separate, auditable step with
  uncertain examples excluded or marked uncertain.
- A DEM-only classifier is not independent validation if the same DEM was used
  to create the target labels. Treat it as a geometry baseline/upper-bound or
  design an independent label source.
- The image/DEM filename matching is intentionally conservative. If naming
  conventions do not exactly match sample IDs, the script reports missing
  matches rather than guessing.
