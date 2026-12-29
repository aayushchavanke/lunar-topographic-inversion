#!/usr/bin/env python3
"""Create visual review panels for Lunar-G2R relief candidate proposals.

Each panel shows the optical patch, DEM, detrended DEM and candidate locations.
Candidates are proposals only; this tool does not assign scientific labels.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import gaussian_filter


def read_raster(path: str) -> np.ndarray:
    with rasterio.open(path) as ds:
        arr = ds.read()
        if ds.nodata is not None:
            arr = arr.astype(np.float32)
            arr[arr == ds.nodata] = np.nan
    return arr


def optical_display(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    elif arr.ndim == 3 and arr.shape[0] >= 3:
        arr = np.moveaxis(arr[:3], 0, -1)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        raise ValueError("Optical image contains no finite pixels")
    lo, hi = np.percentile(finite, [2, 98])
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((arr - lo) / (hi - lo), 0, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=Path("data/review/visuals"))
    ap.add_argument("--num-samples", type=int, default=12)
    ap.add_argument("--sample-ids", nargs="*", default=None)
    ap.add_argument("--scale-px", type=float, default=8.0)
    args = ap.parse_args()

    df = pd.read_csv(args.candidates)
    required = {"sample_id", "candidate_type", "x_px", "y_px", "dem_path", "image_path"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Candidate CSV is missing columns: {sorted(missing)}")

    if args.sample_ids:
        selected = args.sample_ids
    else:
        selected = sorted(df["sample_id"].dropna().astype(str).unique())[:args.num_samples]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    made = 0
    for sample_id in selected:
        group = df[df["sample_id"].astype(str) == str(sample_id)]
        if group.empty:
            print(f"SKIP {sample_id}: no candidates")
            continue
        dem_path = str(group.iloc[0]["dem_path"])
        image_path = str(group.iloc[0]["image_path"])
        try:
            dem_bands = read_raster(dem_path)
            img_bands = read_raster(image_path)
            dem = dem_bands[0].astype(np.float32)
            residual = dem - gaussian_filter(dem, sigma=args.scale_px)
            image = optical_display(img_bands)
            if image.shape[:2] != dem.shape:
                raise ValueError(
                    f"Image/DEM dimensions differ: image {image.shape}, DEM {dem.shape}"
                )

            fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
            axes[0].imshow(image, cmap="gray" if image.ndim == 2 else None)
            axes[0].set_title("LRO optical image")
            axes[1].imshow(dem, cmap="terrain")
            axes[1].set_title("DEM (native values)")
            lim = float(np.nanpercentile(np.abs(residual), 98))
            lim = max(lim, 1e-6)
            axes[2].imshow(residual, cmap="coolwarm", vmin=-lim, vmax=lim)
            axes[2].set_title("Detrended DEM residual")

            for _, row in group.iterrows():
                x, y = float(row["x_px"]), float(row["y_px"])
                is_positive = row["candidate_type"] == "positive_relief_candidate"
                marker = "^" if is_positive else "v"
                color = "lime" if is_positive else "magenta"
                for ax in axes:
                    ax.scatter(x, y, marker=marker, s=75, facecolors="none",
                               edgecolors=color, linewidths=1.6)
            for ax in axes:
                ax.set_xlim(-0.5, dem.shape[1] - 0.5)
                ax.set_ylim(dem.shape[0] - 0.5, -0.5)
                ax.set_xlabel("Pixel x")
                ax.set_ylabel("Pixel y")

            fig.suptitle(f"{sample_id} | proposals: {len(group)}")
            out = args.output_dir / f"{sample_id}.png"
            fig.savefig(out, dpi=160)
            plt.close(fig)
            print(f"Saved {out}")
            made += 1
        except Exception as exc:
            print(f"ERROR {sample_id}: {exc}")

    print(f"Created {made} visual review panels in {args.output_dir}")


if __name__ == "__main__":
    main()
