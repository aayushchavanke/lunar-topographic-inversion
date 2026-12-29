#!/usr/bin/env python3
"""Evaluate all four trained models on validation and test splits.

Generates:
- metrics/model_comparison.csv
- metrics/model_comparison.json
- plots/learning_curves.png
- plots/confusion_matrices_test.png

IMPORTANT: All metrics are evaluated against HEURISTIC DEM-DERIVED PSEUDO-LABELS,
NOT scientifically verified crater/mound ground truth.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


MODELS = ["optical", "dem", "optical_dem", "optical_dem_solar"]


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += (mask.sum() / len(y_true)) * abs(acc[mask].mean() - conf[mask].mean())
    return float(ece)


def evaluate_predictions(df: pd.DataFrame) -> dict:
    y = df["pseudo_label"].to_numpy(dtype=int)
    p1 = df["prob_pos_relief_1"].to_numpy(dtype=float)
    p0 = df["prob_neg_relief_0"].to_numpy(dtype=float)
    probs = np.stack([p0, p1], axis=1)
    pred = df["pred_label"].to_numpy(dtype=int)
    cm = confusion_matrix(y, pred, labels=[0, 1]).tolist()

    return {
        "n_samples": int(len(y)),
        "class_0_count": int((y == 0).sum()),
        "class_1_count": int((y == 1).sum()),
        "accuracy": round(float(accuracy_score(y, pred)), 5),
        "balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 5),
        "macro_f1": round(float(f1_score(y, pred, average="macro", zero_division=0)), 5),
        "precision_class_0": round(float(precision_score(y, pred, pos_label=0, zero_division=0)), 5),
        "recall_class_0": round(float(recall_score(y, pred, pos_label=0, zero_division=0)), 5),
        "precision_class_1": round(float(precision_score(y, pred, pos_label=1, zero_division=0)), 5),
        "recall_class_1": round(float(recall_score(y, pred, pos_label=1, zero_division=0)), 5),
        "auroc": round(float(roc_auc_score(y, p1)), 5),
        "auprc": round(float(average_precision_score(y, p1)), 5),
        "brier_score": round(float(brier_score_loss(y, p1)), 5),
        "ece_10bin": round(expected_calibration_error(y, probs, n_bins=10), 5),
        "confusion_matrix": cm,
    }


def main() -> None:
    import yaml

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = p.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = Path(cfg["output_dir"])
    pred_dir = out_dir / "predictions"
    log_dir = out_dir / "logs"
    metrics_dir = out_dir / "metrics"
    plots_dir = out_dir / "plots"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    summary_path = log_dir / "training_summary.json"
    train_meta = {}
    if summary_path.exists():
        for entry in json.loads(summary_path.read_text(encoding="utf-8")):
            train_meta[(entry["model_name"], entry["seed"])] = entry

    seeds = cfg["training"].get("seeds", [42])
    rows = []
    cms = {}

    for seed in seeds:
        for m in MODELS:
            for split in ["val", "test"]:
                p_csv = pred_dir / f"{m}_seed{seed}_{split}_preds.csv"
                if not p_csv.exists():
                    continue
                df = pd.read_csv(p_csv)
                res = evaluate_predictions(df)
                res["model"] = m
                res["seed"] = seed
                res["split"] = split
                meta = train_meta.get((m, seed), {})
                res["train_seconds"] = meta.get("train_seconds")
                res["peak_vram_mb"] = meta.get("peak_vram_mb")
                res["optical_encoder_id"] = meta.get("optical_encoder_id")
                rows.append(res)
                if split == "test":
                    cms[f"{m} (seed {seed})"] = res["confusion_matrix"]

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(metrics_dir / "model_comparison.csv", index=False)
    with open(metrics_dir / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "caveat": "All metrics are against HEURISTIC DEM-DERIVED PSEUDO-LABELS, NOT verified crater/mound ground truth. DEM-using models receive information directly tied to the pseudo-label definition.",
                "results": rows,
            },
            f,
            indent=2,
        )

    # Learning curves plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    seed0 = seeds[0]
    for m in MODELS:
        h_csv = log_dir / f"{m}_seed{seed0}_history.csv"
        if h_csv.exists():
            hdf = pd.read_csv(h_csv)
            axes[0].plot(hdf["epoch"], hdf["val_loss"], marker="o", markersize=3, label=m)
            axes[1].plot(hdf["epoch"], hdf["val_bal_acc"], marker="o", markersize=3, label=m)
    axes[0].set_title("Validation Loss (pseudo-labels)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].set_title("Validation Balanced Accuracy (pseudo-labels)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Balanced Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(plots_dir / "learning_curves.png", dpi=150)
    plt.close()

    # Confusion matrices plot (test split)
    if cms:
        fig, axes = plt.subplots(1, len(cms), figsize=(4 * len(cms), 3.6))
        if len(cms) == 1:
            axes = [axes]
        for ax, (title, cm) in zip(axes, cms.items()):
            arr = np.array(cm)
            ax.imshow(arr, cmap="Blues")
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Pseudo-label")
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, str(arr[i, j]), ha="center", va="center", color="black", fontsize=11)
        plt.tight_layout()
        plt.savefig(plots_dir / "confusion_matrices_test.png", dpi=150)
        plt.close()

    print(comp_df[["model", "split", "accuracy", "balanced_accuracy", "macro_f1", "auroc", "auprc", "brier_score", "ece_10bin"]].to_string(index=False))
    print(f"\nSaved evaluation outputs to {metrics_dir} and {plots_dir}")


if __name__ == "__main__":
    main()
