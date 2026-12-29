# External Validation Report

## Evaluation Categories Kept Strictly Separate

1. **Original Lunar-G2R pseudo-label evaluation (Completed):**
   - `n = 4,000` interior test candidates across `1,228` unique parent patches (`1,908` negative relief / `2,092` positive relief).
   - Identical ordered `candidate_id`s verified across all four models.
   - See [external_validation_metrics.csv](external_validation_metrics.csv) and [model_comparison.png](model_comparison.png).

2. **Independent crater-reference evaluation (Not evaluated — documented limitation):**
   - Sources audited: Robbins (2018) and Fairweather et al. (Zenodo 6386231).
   - Reason not forced: local `render/*.tif` and `dem/*.tif` patches have **no embedded geotransforms**, and external reference archives were not downloaded locally. Missing catalogue entries are never treated as negative labels.

3. **Independent positive-relief-reference evaluation (Not evaluated — documented limitation):**
   - Source audited: Pardo-Igúzquiza & Dowd (2025).
   - Crater-only catalogues cannot validate positive-relief mounds. No independent mound labels exist locally for this region (`lat −45.06° to −41.52°`, `lon 346.62° to 350.79° E`).

## Recommended Next Step for Real External Validation
1. Reconstruct per-pixel geotransforms for the `128×128` patches from the original LROC NAC metadata/index (`center_lat_deg`, `center_lon_deg`, pixel scale, `north_azimuth_deg`).
2. Download Robbins (2018) CSV/shapefile and check exact overlap with `lat [−45.1°, −41.5°]`, `lon [346.6°, 350.8°] E`.
3. Download overlapping Fairweather et al. (2022) and LOLA elevation tiles and run spatial point-in-patch matching using the reconstructed geotransforms.
