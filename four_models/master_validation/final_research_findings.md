# Final Research Findings — Lunar-G2R Four-Model Master Validation

> **Scientific Integrity Caveat:** All reported scores below are evaluated against **heuristic DEM-derived pseudo-labels** (`0` = negative relief, `1` = positive relief), **not** verified geological crater/mound ground truth. No external reference labels were fabricated.

## Answers to the 7 Research Questions

1. **Which model performs best under the original evaluation?**
   - On the held-out Lunar-G2R test split (`n = 4,000` interior candidates, `1,228` parent patches), **Model 2 (`dem`)** and **Model 3 (`optical_dem`)** are essentially tied at the top:
     - `dem`: Balanced Acc = **0.8984**, Macro-F1 = **0.8999**, AUROC = **0.9720**, Brier = **0.0730**
     - `optical_dem`: Balanced Acc = **0.8993**, Macro-F1 = **0.8987**, AUROC = **0.9680**, Brier = **0.0730**
     - `optical_dem_solar`: Balanced Acc = **0.8952**, Macro-F1 = **0.8965**, AUROC = **0.9673**, Brier = **0.0801**
     - `optical` (DINOv2 ViT-S/14 fallback): Balanced Acc = **0.6022**, Macro-F1 = **0.6023**, AUROC = **0.6460**, Brier = **0.2345**

2. **How does illumination affect each model?**
   - Within the observed test incidence range (**41.17°–59.99°**, median **49.26°**), continuous linear error-rate slopes (with parent-patch clustered bootstrap 95% CIs, 500 resamples) are very small:
     - `optical`: `+0.00048 error/deg` (`95% CI: [−0.00206, +0.00354]`, Spearman `r = +0.0050, p = 0.754`)
     - `dem`: `+0.00094 error/deg` (`95% CI: [−0.00089, +0.00254]`, Spearman `r = +0.0145, p = 0.361`)
     - `optical_dem`: `+0.00097 error/deg` (`95% CI: [−0.00094, +0.00291]`, Spearman `r = +0.0164, p = 0.299`)
     - `optical_dem_solar`: `+0.00186 error/deg` (`95% CI: [−0.000004, +0.00360]`, Spearman `r = +0.0311, p = 0.049`)
   - See [illumination_analysis.csv](illumination_analysis.csv) and [illumination_analysis.png](illumination_analysis.png). No extrapolation is made beyond `41.2°–60.0°`.

3. **Do the results agree with independent crater references?**
   - **Not yet verifiable locally.** Robbins (2018) and Fairweather et al. (2022) require local archive download and per-pixel geotransforms, which are absent from our `render/*.tif` and `dem/*.tif` patches.

4. **Can positive-relief predictions be independently validated?**
   - **No.** Crater-only catalogues cannot validate positive-relief mounds, and no verified local mound annotations are available for `lat −45.06° to −41.52°`, `lon 346.62° to 350.79° E`.

5. **Does adding optical imagery or solar geometry provide measurable benefits?**
   - On the pseudo-label task: **no measurable gain** over `dem` alone (`dem` = `0.8984`, `optical_dem` = `0.8993`, `optical_dem_solar` = `0.8952` balanced accuracy). `optical` alone achieves `0.6022` balanced accuracy (above random chance `0.50`, showing optical shading carries real signal for relief sign, though far weaker than DEM itself).

6. **What are the major limitations and sources of possible label leakage?**
   - **Label leakage:** Pseudo-labels are derived from the sign of the locally detrended DEM residual. Models 2–4 directly consume that DEM representation, so their ~0.90 scores reflect consistency with the heuristic labeler, **not** independent geological accuracy.
   - **Optical encoder fallback:** Frozen DINOv2 ViT-S/14 (`facebook/dinov2-small`) was used because DINOv3 (`facebook/dinov3-vits16-pretrain-lvd1689m`) is manually gated on Hugging Face.
   - **Single seed (`42`)** and subset (`27,994` of `189,861+` interior candidates).
   - **Missing geotransforms** prevent immediate spatial joins with global catalogues.

7. **What should the next experiment be?**
   - Complete human review on [outputs/review/human_review_queue.csv](../outputs/review/human_review_queue.csv) and [contact_sheet_priority_12.png](../outputs/review/contact_sheet_priority_12.png).
   - Upgrade to **DINOv3 ViT-S/16** once HF access is granted (the feature cache key already separates DINOv2 and DINOv3).
   - Run **3+ seeds** on a larger candidate pool with **human-verified labels** (no DEM pseudo-label leakage).
