#!/usr/bin/env python3
"""Build a sample manifest for Lunar-G2R.

The official split CSVs are headerless one-column files. This tool deliberately
keeps labels unset: crater/mound labels must be derived and quality-controlled
from topography, not guessed from filenames or illumination.

Example:
  python four_models/prepare_lunarg2r.py \
    --train-csv data/train_dataset.csv \
    --val-csv data/val_dataset.csv \
    --test-csv data/tst_dataset.csv \
    --metadata-dir data/metadata \
    --dem-dir data/dem \
    --image-dir data/render \
    --output data/manifests

Run first without --dem-dir/--image-dir to validate metadata matching.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, Optional

import pandas as pd

SPLITS = ("train", "val", "test")
IMAGE_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
DEM_EXTS = {".tif", ".tiff", ".img", ".jp2", ".npy", ".npz"}
ID_RE = re.compile(r"^M[0-9A-Za-z]+_[A-Za-z0-9]+_\d+_\d+$")


def read_ids(path: Path) -> list[str]:
    """Read the official one-column, headerless split file safely."""
    frame = pd.read_csv(path, header=None, dtype=str, comment="#")
    if frame.empty:
        return []
    values = frame.iloc[:, 0].dropna().astype(str).str.strip()
    return [v for v in values if v and v.lower() not in {"sample_id", "id"}]


def metadata_index(root: Path) -> Dict[str, Path]:
    index: Dict[str, Path] = {}
    for path in root.rglob("*.json"):
        # Official metadata names are metadata_<sample-id>.json.
        stem = path.stem
        sample_id = stem[len("metadata_"):] if stem.startswith("metadata_") else stem
        index[sample_id] = path
    return index


def raster_index(root: Optional[Path], allowed: set[str]) -> Dict[str, Path]:
    index: Dict[str, Path] = {}
    if root is None:
        return index
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in allowed:
            # Prefer exact filename stem. Keep first deterministic match.
            index.setdefault(path.stem, path)
    return index


def find_raster(index: Dict[str, Path], sample_id: str) -> Optional[Path]:
    """Match exact patch ID, then conservative token match."""
    if sample_id in index:
        return index[sample_id]
    matches = [p for stem, p in index.items()
               if stem.endswith(sample_id) or sample_id.endswith(stem)]
    return sorted(matches, key=lambda p: (len(p.stem), str(p)))[0] if len(matches) == 1 else None


def load_metadata(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def metadata_fields(meta: dict) -> dict:
    pds = meta.get("pds_metadata") or {}
    return {
        "incidence_angle_deg": pds.get("incidence_angle"),
        "emission_angle_deg": pds.get("emission_angle"),
        "phase_angle_deg": pds.get("phase_angle"),
        "solar_azimuth_deg": pds.get("sub_solar_azm"),
        "north_azimuth_deg": pds.get("north_azm"),
        "center_lat_deg": pds.get("center_lat"),
        "center_lon_deg": pds.get("center_lon"),
        "lro_image_id": pds.get("name"),
        "acquisition_start": pds.get("start_time"),
        "texture_file": meta.get("texture_file"),
        "sun_pos_x": (meta.get("sun_pos") or [None, None, None])[0],
        "sun_pos_y": (meta.get("sun_pos") or [None, None, None])[1],
        "sun_pos_z": (meta.get("sun_pos") or [None, None, None])[2],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-csv", type=Path, required=True)
    ap.add_argument("--val-csv", type=Path, required=True)
    ap.add_argument("--test-csv", type=Path, required=True)
    ap.add_argument("--metadata-dir", type=Path, required=True,
                    help="Extracted metadata/ directory, not metadata.zip")
    ap.add_argument("--dem-dir", type=Path)
    ap.add_argument("--image-dir", type=Path)
    ap.add_argument("--output", type=Path, default=Path("data/manifests"))
    ap.add_argument("--require-paired", action="store_true",
                    help="Return nonzero if any row lacks an image or DEM match")
    args = ap.parse_args()

    for p in (args.train_csv, args.val_csv, args.test_csv, args.metadata_dir):
        if not p.exists():
            ap.error(f"Path does not exist: {p}")
    if args.dem_dir and not args.dem_dir.exists():
        ap.error(f"DEM directory does not exist: {args.dem_dir}")
    if args.image_dir and not args.image_dir.exists():
        ap.error(f"Image directory does not exist: {args.image_dir}")

    meta_idx = metadata_index(args.metadata_dir)
    dem_idx = raster_index(args.dem_dir, DEM_EXTS)
    image_idx = raster_index(args.image_dir, IMAGE_EXTS)
    args.output.mkdir(parents=True, exist_ok=True)

    all_ids: dict[str, str] = {}
    total_missing_meta = total_missing_dem = total_missing_image = 0
    for split, csv_path in zip(SPLITS, (args.train_csv, args.val_csv, args.test_csv)):
        ids = read_ids(csv_path)
        rows = []
        duplicates = len(ids) - len(set(ids))
        for sample_id in ids:
            previous = all_ids.get(sample_id)
            if previous:
                raise ValueError(f"Split leakage: {sample_id} occurs in {previous} and {split}")
            all_ids[sample_id] = split

            mp = meta_idx.get(sample_id)
            dp = find_raster(dem_idx, sample_id) if args.dem_dir else None
            ip = find_raster(image_idx, sample_id) if args.image_dir else None
            if mp is None:
                total_missing_meta += 1
                fields = {}
            else:
                fields = metadata_fields(load_metadata(mp))
            if args.dem_dir and dp is None:
                total_missing_dem += 1
            if args.image_dir and ip is None:
                total_missing_image += 1

            rows.append({
                "sample_id": sample_id,
                "split": split,
                "image_path": str(ip.resolve()) if ip else "",
                "dem_path": str(dp.resolve()) if dp else "",
                "metadata_path": str(mp.resolve()) if mp else "",
                # Intentionally unlabelled pending DEM-based annotation.
                "label": -1,
                "label_name": "unlabelled",
                **fields,
            })

        out = args.output / f"{split}_manifest.csv"
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"{split}: {len(rows):,} rows -> {out} | duplicate IDs: {duplicates}")

    print("\nSummary")
    print(f"Unique IDs across splits: {len(all_ids):,}")
    print(f"Missing metadata: {total_missing_meta:,}")
    print(f"Missing DEM matches: {total_missing_dem:,}" if args.dem_dir else "DEM scan: skipped")
    print(f"Missing image matches: {total_missing_image:,}" if args.image_dir else "Image scan: skipped")
    print(f"Manifests written to: {args.output.resolve()}")

    if args.require_paired and (total_missing_meta or total_missing_dem or total_missing_image):
        return 2
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
