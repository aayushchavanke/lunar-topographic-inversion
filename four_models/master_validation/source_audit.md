# External Lunar Reference Source Audit

Study region (Lunar-G2R test manifest, `n = 8,337` patches; `4,000` interior test candidates across `1,228` parent patches):
- **Latitude:** `−45.06°` to `−41.52°` (median `−43.33°`)
- **Longitude:** `346.62°` to `350.79°` E (`−13.38°` to `−9.21°` W)
- **Coordinate reference:** Parent TIFF patches in `render/` and `dem/` carry no embedded geotransform (`NotGeoreferencedWarning` from `rasterio`). Only patch-level `center_lat_deg` and `center_lon_deg` are present in the manifest metadata.

| Source | Type | Geographic Coverage / Overlap | Spatial Matching Status | Independence from Training DEM Labels | Key Limitation |
|---|---|---|---|---|---|
| **A. Robbins Lunar Crater Database (2018)** | Crater-only catalogue (USGS Astrogeology) | Global (`D ≥ 1–2 km` completeness) | **Not forced / not downloaded in this run** | Independent of Lunar-G2R local DEM heuristic | Completeness limited to km-scale craters; cannot validate sub-km craters or any mounds; missing catalogue entry ≠ negative label. |
| **B. Fairweather et al. (Zenodo 6386231)** | Annotated crater locations | Specific LROC NAC strips (requires download & footprint check) | **Not forced / not downloaded in this run** | Independent of Lunar-G2R local DEM heuristic | Crater-only annotations; cannot validate positive-relief mounds. Requires pixel-level georeferencing not present in our patch TIFFs. |
| **C. Pardo-Igúzquiza & Dowd (2025)** | Lunar mound & mountain mapping (DOI `10.1007/s11038-025-09576-w`) | Regional/global mapped features (supplementary data gated/publisher-hosted) | **Not forced / unavailable locally** | Independent if extracted | Cannot verify exact overlap or extract verified point coordinates without publisher supplementary files. |
| **D. LOLA / LROC Independent Elevation** | Elevation rasters (PDS / ASU) | Global (LOLA gridded DEMs) / strip-level (LROC RDR) | **Not forced / not downloaded in this run** | Independent of LROC NAC stereo/SfS DEM patches (subject to co-registration) | Requires downloading multi-GB PDS/RDR tiles and co-registering against un-georeferenced `128×128` patches (`center_lat_deg`/`center_lon_deg` only). |

## Critical Scientific Note
Because the source patch TIFFs lack embedded geotransforms (`rasterio` returns the identity matrix) and external reference archives were not downloaded into this offline validation step, **zero fabricated external matches were created**. All external validation CSVs explicitly record `not_matched_no_local_reference` / `unavailable` rather than inventing ground-truth labels.
