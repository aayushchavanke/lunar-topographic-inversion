# Four Lunar Relief Models (Lunar-G2R Exploratory Pipeline)

This folder implements and evaluates **four** PyTorch classifiers for heuristic lunar relief-sign discrimination (`0` = negative relief / depression candidate, `1` = positive relief / mound candidate).

> **Critical Scientific Caveat:** Current training and test labels are **heuristic pseudo-labels derived from the sign of the locally detrended DEM residual**, **not** scientifically verified crater/mound ground truth. DEM-using models (2–4) receive inputs directly related to the pseudo-label definition.

## Actual Executed Architectures (`train_four_models.py`)

| # | Model Name | Optical Branch | DEM Branch | Solar Branch | Head |
|---|---|---|---|---|---|
| 1 | `optical` | Frozen **DINOv2 ViT-S/14** (`facebook/dinov2-small`, 384-d)* | — | — | MLP (`384→128→2`, dropout `0.2`) |
| 2 | `dem` | — | Compact 3-ch CNN (`residual, grad_x, grad_y`, 128-d) | — | MLP (`128→128→2`, dropout `0.2`) |
| 3 | `optical_dem` | Frozen **DINOv2 ViT-S/14** (384-d)* | Compact 3-ch CNN (128-d) | — | MLP (`512→128→2`, dropout `0.2`) |
| 4 | `optical_dem_solar` | Frozen **DINOv2 ViT-S/14** (384-d)* | Compact 3-ch CNN (128-d) | MLP (`inc, em, sin(az), cos(az)`, 32-d) | MLP (`544→128→2`, dropout `0.2`) |

*\*Preferred optical encoder is **DINOv3 ViT-S/16** (`facebook/dinov3-vits16-pretrain-lvd1689m`). Because that repository is manually gated on Hugging Face and no local token was configured, the pipeline used the explicitly authorized fallback **DINOv2 ViT-S/14** (`facebook/dinov2-small`). Both are configurable in [config.yaml](config.yaml), and cached features are keyed by model ID.*

> **Legacy template note:** Older template files (`train.py`, `models.py`, `dataset.py`) describe a ResNet-18 baseline and are **not** what produced the saved checkpoints, logs, or metrics under `outputs/` or `master_validation/`.

## Environment

```bash
pip install -r requirements.txt
```

Hardware used for the recorded run:
- GPU: `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`6.44 GB` VRAM)
- PyTorch: `2.14.1+cu126`, Torchvision: `0.29.1+cu126`, CUDA `12.6`

## Active Pipeline & CSV Schemas

1. **Build candidate-centred `64×64` dataset** ([build_candidate_dataset.py](build_candidate_dataset.py)):
   - Excludes candidates within `12 px` of `128×128` patch edges.
   - Preserves parent-sample geographic splits (`0` overlap across train/val/test).
   - Output manifest columns: `candidate_id, parent_sample_id, image_path, dem_path, x_px, y_px, pseudo_label, split, incidence_angle_deg, emission_angle_deg, solar_azimuth_deg, review_status`.
   - DEM channels: `(residual, grad_x, grad_y)` computed after Gaussian detrending (`sigma=8.0 px`) with per-crop standardization.
   - Solar features: `[incidence_angle_deg, emission_angle_deg, sin(azimuth), cos(azimuth)]`, standardized using **train split statistics only**.

   ```bash
   python build_candidate_dataset.py --config config.yaml
   ```

2. **Extract cached DINOv2 embeddings & train all 4 models** ([train_four_models.py](train_four_models.py)):

   ```bash
   python train_four_models.py --config config.yaml --model all
   ```

3. **Evaluate models on pseudo-labels** ([evaluate_four_models.py](evaluate_four_models.py)):

   ```bash
   python evaluate_four_models.py --config config.yaml
   ```

4. **Export prioritized human-review package** ([export_review_package.py](export_review_package.py)):

   ```bash
   python export_review_package.py --config config.yaml
   ```

5. **Master illumination analysis & independent validation audit** ([master_validation/run_illumination_analysis.py](master_validation/run_illumination_analysis.py)):
   - Continuous incidence-angle error slope with parent-patch clustered bootstrap 95% CIs (`41.2°–60.0°` observed range only).
   - Circular solar azimuth logistic regression (`sin`/`cos`).
   - Strictly separates **pseudo-label evaluation** from **independent geological validation** (see [master_validation/source_audit.md](master_validation/source_audit.md) and [master_validation/final_research_findings.md](master_validation/final_research_findings.md)).

   ```bash
   python master_validation/run_illumination_analysis.py
   ```
