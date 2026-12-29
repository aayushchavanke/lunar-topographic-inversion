#!/usr/bin/env python3
"""Build candidate-centred 64x64 optical + DEM crop dataset for four-model training.

IMPORTANT:
- Candidate labels are HEURISTIC PSEUDO-LABELS derived from DEM relief sign.
  They are NOT scientifically verified crater/mound ground truth.
- All candidates from a given parent_sample_id remain strictly in the parent's split.
- Candidates within `boundary_margin_px` (default 12 px) of patch edges are excluded.
- Does NOT overwrite existing `data/review/train_candidates.csv`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter


def read_single_band(path: Path) -> np.ndarray:
    with rasterio.open(path) as ds:
        arr = ds.read(1).astype(np.float32)
        if ds.nodata is not None:
            arr[arr == ds.nodata] = np.nan
    arr[~np.isfinite(arr)] = np.nan
    if np.isfinite(arr).mean() < 0.95:
        raise ValueError(f"More than 5% invalid pixels in {path}")
    med = np.nanmedian(arr)
    return np.where(np.isfinite(arr), arr, med).astype(np.float32)


def generate_candidates_for_manifest(
    manifest_df: pd.DataFrame,
    split: str,
    scale_px: float = 8.0,
    min_relief_m: float = 3.0,
    max_per_patch: int = 4,
    boundary_margin_px: int = 12,
    max_candidates: int | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """Generate interior relief candidates for a manifest without reading all TIFFs if capped."""
    rng = np.random.default_rng(seed)
    indices = np.arange(len(manifest_df))
    if max_candidates is not None:
        rng.shuffle(indices)

    rows = []
    boundary_excluded = 0
    read_errors = 0

    for idx in indices:
        r = manifest_df.iloc[idx]
        dem_path = Path(str(r["dem_path"]))
        img_path = Path(str(r["image_path"]))
        if not dem_path.exists() or not img_path.exists():
            read_errors += 1
            continue
        try:
            z = read_single_band(dem_path)
            h, w = z.shape
            residual = z - gaussian_filter(z, sigma=scale_px)
            radius = max(3, int(scale_px))
            for kind, mask, sign in [
                ("positive_relief_candidate", residual == maximum_filter(residual, size=2 * radius + 1), 1),
                ("negative_relief_candidate", residual == minimum_filter(residual, size=2 * radius + 1), -1),
            ]:
                yy, xx = np.where(mask & (sign * residual >= min_relief_m))
                vals = sorted(
                    [(float(sign * residual[y, x]), int(y), int(x)) for y, x in zip(yy, xx)],
                    reverse=True,
                )[:max_per_patch]
                for relief, y, x in vals:
                    if (
                        x < boundary_margin_px
                        or x >= w - boundary_margin_px
                        or y < boundary_margin_px
                        or y >= h - boundary_margin_px
                    ):
                        boundary_excluded += 1
                        continue
                    rows.append({
                        "sample_id": r["sample_id"],
                        "split": split,
                        "candidate_type": kind,
                        "x_px": x,
                        "y_px": y,
                        "relative_relief_m_approx": round(relief, 3),
                        "dem_path": str(dem_path),
                        "image_path": str(img_path),
                        "incidence_angle_deg": float(r["incidence_angle_deg"]),
                        "emission_angle_deg": float(r["emission_angle_deg"]),
                        "solar_azimuth_deg": float(r["solar_azimuth_deg"]),
                        "label": -1,
                        "review_status": "pending",
                    })
        except Exception:
            read_errors += 1
            continue

        if max_candidates is not None and len(rows) >= max_candidates:
            break

    df = pd.DataFrame(rows)
    if max_candidates is not None and len(df) > max_candidates:
        df = df.iloc[:max_candidates].reset_index(drop=True)
    stats = {
        "split": split,
        "generated_interior": int(len(df)),
        "boundary_excluded_during_gen": int(boundary_excluded),
        "read_errors": int(read_errors),
    }
    return df, stats


def extract_padded_crop(arr: np.ndarray, cx: int, cy: int, crop_size: int) -> np.ndarray:
    """Extract candidate-centred crop of size (crop_size, crop_size) with edge padding if needed."""
    half = crop_size // 2
    h, w = arr.shape
    y0, y1 = cy - half, cy - half + crop_size
    x0, x1 = cx - half, cx - half + crop_size

    pad_top = max(0, -y0)
    pad_left = max(0, -x0)
    pad_bottom = max(0, y1 - h)
    pad_right = max(0, x1 - w)

    sy0, sy1 = max(0, y0), min(h, y1)
    sx0, sx1 = max(0, x0), min(w, x1)
    patch = arr[sy0:sy1, sx0:sx1]
    if pad_top or pad_left or pad_bottom or pad_right:
        patch = np.pad(patch, ((pad_top, pad_bottom), (pad_left, pad_right)), mode="edge")
    return patch.astype(np.float32)


def compute_dem_channels(dem_patch: np.ndarray, sigma_px: float = 8.0) -> np.ndarray:
    """Return 3-channel DEM representation: (residual, grad_x, grad_y)."""
    residual = dem_patch - gaussian_filter(dem_patch, sigma=sigma_px)
    gy, gx = np.gradient(residual)
    ch = np.stack([residual, gx, gy], axis=0).astype(np.float32)
    # Robust per-channel standardization inside crop avoids scale blowups
    for i in range(3):
        std = float(np.std(ch[i]))
        if std > 1e-6:
            ch[i] = (ch[i] - float(np.mean(ch[i]))) / std
        else:
            ch[i] = ch[i] - float(np.mean(ch[i]))
    return ch


def build_dataset(cfg: dict) -> None:
    dcfg = cfg["data"]
    out_dir = Path(dcfg["prepared_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    margin = int(dcfg["boundary_margin_px"])
    crop_size = int(dcfg["crop_size"])
    sigma = float(dcfg["dem_sigma_px"])
    seed = int(dcfg["seed"])

    split_manifests = {
        "train": pd.read_csv(dcfg["train_manifest"]),
        "val": pd.read_csv(dcfg["val_manifest"]),
        "test": pd.read_csv(dcfg["test_manifest"]),
    }

    # Check parent split leakage in source manifests
    s_sets = {k: set(v["sample_id"].astype(str)) for k, v in split_manifests.items()}
    assert len(s_sets["train"] & s_sets["val"]) == 0, "Train/Val parent overlap!"
    assert len(s_sets["train"] & s_sets["test"]) == 0, "Train/Test parent overlap!"
    assert len(s_sets["val"] & s_sets["test"]) == 0, "Val/Test parent overlap!"

    all_dfs = []
    audit = {"boundary_margin_px": margin, "crop_size": crop_size, "splits": {}}

    # TRAIN: reuse existing train_candidates.csv (read-only) and merge emission_angle_deg
    train_cand_path = Path(dcfg["existing_train_candidates"])
    if train_cand_path.exists():
        print(f"Loading existing train candidates from {train_cand_path} ...")
        tr_cand = pd.read_csv(train_cand_path)
        tr_cand = tr_cand[tr_cand["candidate_type"].isin(["positive_relief_candidate", "negative_relief_candidate"])].copy()
        n_before = len(tr_cand)
        interior_mask = (
            (tr_cand["x_px"] >= margin)
            & (tr_cand["x_px"] < 128 - margin)
            & (tr_cand["y_px"] >= margin)
            & (tr_cand["y_px"] < 128 - margin)
        )
        boundary_excl = int((~interior_mask).sum())
        tr_cand = tr_cand[interior_mask].copy()
        # Attach emission_angle_deg from train manifest
        em_map = split_manifests["train"].set_index("sample_id")["emission_angle_deg"].to_dict()
        tr_cand["emission_angle_deg"] = tr_cand["sample_id"].map(em_map).astype(float)
        max_tr = dcfg.get("max_candidates_train")
        if max_tr is not None and len(tr_cand) > max_tr:
            # Balanced subsample across positive/negative
            per_cls = max_tr // 2
            pos = tr_cand[tr_cand["candidate_type"] == "positive_relief_candidate"].sample(
                n=min(per_cls, (tr_cand["candidate_type"] == "positive_relief_candidate").sum()),
                random_state=seed,
            )
            neg = tr_cand[tr_cand["candidate_type"] == "negative_relief_candidate"].sample(
                n=min(per_cls, (tr_cand["candidate_type"] == "negative_relief_candidate").sum()),
                random_state=seed,
            )
            tr_cand = pd.concat([pos, neg], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
        tr_cand["split"] = "train"
        audit["splits"]["train"] = {
            "source_total_candidates": int(n_before),
            "boundary_excluded": boundary_excl,
            "selected_interior": int(len(tr_cand)),
        }
        all_dfs.append(tr_cand)
    else:
        tr_cand, st = generate_candidates_for_manifest(
            split_manifests["train"],
            "train",
            scale_px=sigma,
            min_relief_m=float(dcfg["min_relief_m"]),
            max_per_patch=int(dcfg["max_per_patch"]),
            boundary_margin_px=margin,
            max_candidates=dcfg.get("max_candidates_train"),
            seed=seed,
        )
        audit["splits"]["train"] = st
        all_dfs.append(tr_cand)

    # VAL & TEST: generate interior candidates from val/test manifests
    for split, max_key in [("val", "max_candidates_val"), ("test", "max_candidates_test")]:
        print(f"Generating {split} candidates ...")
        df_s, st = generate_candidates_for_manifest(
            split_manifests[split],
            split,
            scale_px=sigma,
            min_relief_m=float(dcfg["min_relief_m"]),
            max_per_patch=int(dcfg["max_per_patch"]),
            boundary_margin_px=margin,
            max_candidates=dcfg.get(max_key),
            seed=seed + (1 if split == "val" else 2),
        )
        # Balance classes cleanly if over max
        max_n = dcfg.get(max_key)
        if max_n is not None and len(df_s) > max_n:
            df_s = df_s.iloc[:max_n].reset_index(drop=True)
        audit["splits"][split] = st
        all_dfs.append(df_s)

    combined = pd.concat(all_dfs, ignore_index=True)
    combined["candidate_id"] = [f"{r.split}_{i:06d}_{r.sample_id}_{int(r.x_px)}_{int(r.y_px)}" for i, r in enumerate(combined.itertuples())]
    combined["parent_sample_id"] = combined["sample_id"].astype(str)
    # Pseudo-label: 0 = negative_relief_candidate (depression/crater heuristic), 1 = positive_relief_candidate (mound heuristic)
    combined["pseudo_label"] = (combined["candidate_type"] == "positive_relief_candidate").astype(int)
    combined["review_status"] = "pending_pseudo_label"

    cols = [
        "candidate_id",
        "parent_sample_id",
        "image_path",
        "dem_path",
        "x_px",
        "y_px",
        "pseudo_label",
        "split",
        "incidence_angle_deg",
        "emission_angle_deg",
        "solar_azimuth_deg",
        "review_status",
    ]
    manifest_out = combined[cols].copy()

    # Check duplicates & leakage
    dup_ids = int(manifest_out["candidate_id"].duplicated().sum())
    parent_splits = manifest_out.groupby("parent_sample_id")["split"].nunique()
    leakage_parents = int((parent_splits > 1).sum())
    audit["duplicate_candidate_ids"] = dup_ids
    audit["parent_sample_overlap_across_splits"] = leakage_parents
    assert dup_ids == 0, f"Duplicate candidate IDs detected: {dup_ids}"
    assert leakage_parents == 0, f"Parent sample split leakage detected: {leakage_parents}"

    # Extract and cache 64x64 crops per split (no repeated TIFF decoding during training)
    for split in ["train", "val", "test"]:
        sdf = manifest_out[manifest_out["split"] == split].reset_index(drop=True)
        n = len(sdf)
        opt_crops = np.empty((n, crop_size, crop_size), dtype=np.float32)
        dem_crops = np.empty((n, 3, crop_size, crop_size), dtype=np.float32)
        solar = np.empty((n, 4), dtype=np.float32)

        # Cache last read image/dem to avoid re-reading same parent patch
        last_img_path = None
        last_dem_path = None
        last_img = None
        last_dem = None

        keep_indices = []
        skipped_invalid = 0
        out_i = 0

        for i, row in enumerate(sdf.itertuples(index=False)):
            try:
                if row.image_path != last_img_path:
                    last_img = read_single_band(Path(row.image_path))
                    last_img_path = row.image_path
                if row.dem_path != last_dem_path:
                    last_dem = read_single_band(Path(row.dem_path))
                    last_dem_path = row.dem_path
            except Exception:
                skipped_invalid += 1
                last_img_path = None
                last_dem_path = None
                continue

            cx, cy = int(row.x_px), int(row.y_px)
            opt_crops[out_i] = extract_padded_crop(last_img, cx, cy, crop_size)
            dem_patch = extract_padded_crop(last_dem, cx, cy, crop_size)
            dem_crops[out_i] = compute_dem_channels(dem_patch, sigma_px=sigma)
            az_rad = np.deg2rad(float(row.solar_azimuth_deg))
            solar[out_i] = [
                float(row.incidence_angle_deg),
                float(row.emission_angle_deg),
                float(np.sin(az_rad)),
                float(np.cos(az_rad)),
            ]
            keep_indices.append(i)
            out_i += 1
            if (i + 1) % 2000 == 0 or (i + 1) == n:
                print(f"  [{split}] processed {i + 1}/{n} (kept={out_i}, skipped_invalid={skipped_invalid})", flush=True)

        sdf = sdf.iloc[keep_indices].reset_index(drop=True)
        opt_crops = opt_crops[:out_i]
        dem_crops = dem_crops[:out_i]
        solar = solar[:out_i]
        n = out_i
        audit["splits"][split]["skipped_invalid_pixels"] = int(skipped_invalid)

        labels = sdf["pseudo_label"].to_numpy(dtype=np.int64)
        np.save(out_dir / f"{split}_optical_64.npy", opt_crops)
        np.save(out_dir / f"{split}_dem_3x64.npy", dem_crops)
        np.save(out_dir / f"{split}_solar_4.npy", solar)
        np.save(out_dir / f"{split}_pseudo_labels.npy", labels)
        sdf.to_csv(out_dir / f"{split}_candidate_manifest.csv", index=False)

        cls_counts = {int(k): int(v) for k, v in sdf["pseudo_label"].value_counts().sort_index().items()}
        audit["splits"][split]["final_count"] = int(n)
        audit["splits"][split]["class_counts_pseudo_label"] = cls_counts
        audit["splits"][split]["missing_solar"] = int(
            sdf[["incidence_angle_deg", "emission_angle_deg", "solar_azimuth_deg"]].isna().any(axis=1).sum()
        )
        print(f"Saved {split}: {n} crops, classes={cls_counts}")

    manifest_out.to_csv(out_dir / "candidate_dataset_manifest.csv", index=False)
    audit_path = out_dir / "dataset_audit.json"
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print(f"\nDataset audit written to {audit_path}")
    print(json.dumps(audit, indent=2))


def main() -> None:
    import yaml

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = p.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    build_dataset(cfg)


if __name__ == "__main__":
    main()
