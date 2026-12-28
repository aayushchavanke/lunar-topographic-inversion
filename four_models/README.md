# Four Lunar Relief Models

This folder contains four PyTorch classifiers for crater-depression (label 0) versus isolated positive-relief mound (label 1).

## Models
1. `optical`: optical image only, ResNet-18.
2. `dem`: DEM-derived channels only, ResNet-18.
3. `fusion`: separate optical and DEM ResNet-18 encoders with feature fusion.
4. `solar_fusion`: optical + DEM + solar metadata MLP.

These are model/training templates. They do not download data, create scientific labels, or claim trained results.

## Environment
Python 3.10+ and a CUDA-enabled PyTorch installation are recommended.

```bash
pip install -r four_models/requirements.txt
```

Install the CUDA build of PyTorch appropriate for your system from https://pytorch.org/get-started/locally/ .

## Manifest format

Create one CSV per split: `train.csv`, `val.csv`, and optionally `test.csv`.

Required columns:
- `image_path`: optical image path
- `dem_path`: DEM raster path (for DEM and fusion models)
- `label`: 0 = depression/crater, 1 = isolated mound

For solar_fusion also provide:
- `incidence_deg`
- `solar_azimuth_deg`
- `emission_deg`

Optional:
- `feature_id`, `region_id` for auditing split leakage.

Paths may be absolute or relative to the manifest's directory. DEM files may be .npy, .tif/.tiff, or image files. DEMs are resized to the optical image dimensions. For scientifically valid work, co-register the image and DEM before training and use physically meaningful, detrended DEM channels.

## Run

Edit `config.yaml` and then run:

```bash
python four_models/train.py --config four_models/config.yaml --model all
```

Or train one model:

```bash
python four_models/train.py --config four_models/config.yaml --model optical
python four_models/train.py --config four_models/config.yaml --model dem
python four_models/train.py --config four_models/config.yaml --model fusion
python four_models/train.py --config four_models/config.yaml --model solar_fusion
```

The script saves checkpoints and test metrics under `outputs/`.

## Important research safeguards
- Split by physical feature and geographic block before creating manifests. Never split different renderings/crops of the same feature across train/validation/test.
- Use only independently verified relief labels. Do not treat central-mound craters or boulders as isolated mounds.
- Do not use DEM-derived labels as an input feature that trivially reveals the target in an evaluation intended to test optical inference. Report this distinction clearly.
- Solar azimuth is encoded as sine/cosine to avoid the 0/360-degree discontinuity.
- The current DEM encoder uses three channels: normalized elevation, x-gradient and y-gradient. Adapt preprocessing to the units/resolution of your source data.
