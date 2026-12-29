# Lunar-G2R data preparation and review

Keep the source archives local. Do not commit the multi-GB image/DEM archives to Git.

Install: `pip install pandas numpy scipy rasterio`

Build manifests:

```bash
python four_models/prepare_lunarg2r.py --train-csv data/train_dataset.csv --val-csv data/val_dataset.csv --test-csv data/tst_dataset.csv --metadata-dir data/metadata --dem-dir data/dem --image-dir data/render --output data/manifests --require-paired
```

Audit the three split files:

```bash
python four_models/audit_manifests.py data/manifests/train_manifest.csv data/manifests/val_manifest.csv data/manifests/test_manifest.csv
```

Generate candidate proposals, separately per split:

```bash
python four_models/propose_relief_candidates.py --manifest data/manifests/train_manifest.csv --output data/review/train_candidates.csv
```

Repeat for validation and test. The script removes broad background relief with Gaussian detrending and proposes local positive/negative extrema. It does **not** create ground-truth labels. Review each proposal in both DEM and optical context. Record 0=verified depression/crater, 1=verified isolated mound, and -1=uncertain/exclude.

Scientific safeguards:
- Preserve the official geographic split. Never randomly split patches.
- Keep all views/crops of the same physical feature in one split.
- A central peak inside a crater, boulder, wrinkle ridge or rim segment is not automatically an isolated mound.
- Confirm DEM vertical units and pixel scale before using the default relief threshold.
- DEM-derived labels and DEM input are not independent. A DEM-only result is a geometry baseline, not evidence that optical imagery resolves the ambiguity.
- The model trainer still needs final schema and evaluation updates before results are publication-ready.
