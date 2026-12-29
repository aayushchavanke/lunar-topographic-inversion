#!/usr/bin/env python3
"""Export prioritized human/scientist review package from test predictions.

Creates:
- outputs/review/human_review_queue.csv (blank human_label, reviewer_id, review_notes)
- outputs/review/contact_sheet_*.png (optical crop, DEM residual, metadata)

Permitted human_label values: crater, mound, neither, uncertain
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODELS = ["optical", "dem", "optical_dem", "optical_dem_solar"]


def main() -> None:
    import yaml

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    p.add_argument("--top-k-per-group", type=int, default=6)
    args = p.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = cfg["training"].get("seeds", [42])[0]
    out_dir = Path(cfg["output_dir"])
    pred_dir = out_dir / "predictions"
    review_dir = out_dir / "review"
    review_dir.mkdir(parents=True, exist_ok=True)
    prep_dir = Path(cfg["data"]["prepared_dir"])

    manifest = pd.read_csv(prep_dir / "test_candidate_manifest.csv")
    merged = manifest[
        [
            "candidate_id",
            "parent_sample_id",
            "x_px",
            "y_px",
            "pseudo_label",
            "incidence_angle_deg",
            "emission_angle_deg",
            "solar_azimuth_deg",
        ]
    ].copy()
    merged["row_idx"] = np.arange(len(merged))

    for m in MODELS:
        p_csv = pred_dir / f"{m}_seed{seed}_test_preds.csv"
        df = pd.read_csv(p_csv)
        merged[f"{m}_pred"] = df["pred_label"]
        merged[f"{m}_conf"] = df["pred_confidence"]
        merged[f"{m}_p1"] = df["prob_pos_relief_1"]

    merged["opt_dem_disagree"] = merged["optical_pred"] != merged["dem_pred"]
    pred_cols = [f"{m}_pred" for m in MODELS]
    merged["any_model_disagree"] = merged[pred_cols].nunique(axis=1) > 1
    merged["mean_conf"] = merged[[f"{m}_conf" for m in MODELS]].mean(axis=1)

    k = args.top_k_per_group
    high_conf = merged.sort_values("mean_conf", ascending=False).head(k).copy()
    high_conf["priority_group"] = "high_confidence"

    low_conf = merged.sort_values("mean_conf", ascending=True).head(k).copy()
    low_conf["priority_group"] = "low_confidence"

    opt_dem_dis = merged[merged["opt_dem_disagree"]].sort_values("mean_conf", ascending=False).head(k).copy()
    opt_dem_dis["priority_group"] = "optical_vs_dem_disagreement"

    any_dis = merged[merged["any_model_disagree"]].sort_values("mean_conf", ascending=False).head(k).copy()
    any_dis["priority_group"] = "model_disagreement"

    queue = pd.concat([high_conf, low_conf, opt_dem_dis, any_dis], ignore_index=True)
    queue = queue.drop_duplicates(subset=["candidate_id"]).reset_index(drop=True)
    queue["human_label"] = ""
    queue["reviewer_id"] = ""
    queue["review_notes"] = ""
    queue.to_csv(review_dir / "human_review_queue.csv", index=False)

    # Render contact sheets (optical 64x64 crop + DEM residual 64x64 crop)
    opt_crops = np.load(prep_dir / "test_optical_64.npy")
    dem_crops = np.load(prep_dir / "test_dem_3x64.npy")

    n_show = min(len(queue), 12)
    if n_show > 0:
        fig, axes = plt.subplots(n_show, 2, figsize=(7, 2.8 * n_show))
        if n_show == 1:
            axes = np.expand_dims(axes, axis=0)
        for i in range(n_show):
            r = queue.iloc[i]
            idx = int(r["row_idx"])
            axes[i, 0].imshow(opt_crops[idx], cmap="gray")
            axes[i, 0].plot(32, 32, "r+", markersize=10, markeredgewidth=1.5)
            axes[i, 0].set_title(
                f"{r['priority_group']} | pseudo={int(r['pseudo_label'])} | opt={int(r['optical_pred'])} ({r['optical_conf']:.2f})",
                fontsize=8,
            )
            axes[i, 0].axis("off")

            axes[i, 1].imshow(dem_crops[idx, 0], cmap="coolwarm")
            axes[i, 1].plot(32, 32, "k+", markersize=10, markeredgewidth=1.5)
            axes[i, 1].set_title(
                f"DEM residual | dem={int(r['dem_pred'])} ({r['dem_conf']:.2f}) | inc={r['incidence_angle_deg']:.1f}°",
                fontsize=8,
            )
            axes[i, 1].axis("off")

        plt.tight_layout()
        sheet_path = review_dir / "contact_sheet_priority_12.png"
        plt.savefig(sheet_path, dpi=140)
        plt.close()
        print(f"Saved contact sheet to {sheet_path}")

    print(f"Saved review queue ({len(queue)} items) to {review_dir / 'human_review_queue.csv'}")


if __name__ == "__main__":
    main()
