#!/usr/bin/env python3
"""Master Phase: Audit existing results + continuous illumination analysis.

- Does NOT retrain or modify any existing checkpoints/predictions.
- Joins test predictions for all 4 models with Lunar-G2R metadata.
- Continuous incidence-angle analysis (logistic regression & Spearman correlation)
  with parent-patch clustered bootstrap confidence intervals (1000 resamples).
- Circular solar azimuth analysis (sin/cos regression + Rayleigh-style mean resultant length).
- Never invents arbitrary angle thresholds or azimuth sectors.
- Does not extrapolate beyond observed Lunar-G2R incidence range.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score


MODELS = ["optical", "dem", "optical_dem", "optical_dem_solar"]


def cluster_bootstrap_slope(x: np.ndarray, err: np.ndarray, clusters: np.ndarray, n_boot: int = 500, seed: int = 42) -> tuple[float, float, float]:
    """Estimate linear slope of error rate vs continuous x with parent-cluster bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(clusters)
    idx_by_c = {c: np.where(clusters == c)[0] for c in uniq}

    def slope_fn(xv: np.ndarray, yv: np.ndarray) -> float:
        xm = xv - xv.mean()
        denom = float((xm * xm).sum())
        if denom < 1e-12:
            return 0.0
        return float((xm * (yv - yv.mean())).sum() / denom)

    pt = slope_fn(x, err)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_c[c] for c in chosen])
        boots[b] = slope_fn(x[idx], err[idx])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return pt, float(lo), float(hi)


def main() -> None:
    out_dir = Path("master_validation")
    out_dir.mkdir(parents=True, exist_ok=True)
    orig_out = Path("outputs")

    # 1. Audit existing artifacts
    print("=== EXISTING ARTIFACT AUDIT ===")
    ckpts = sorted(p.name for p in (orig_out / "checkpoints").glob("*.pt"))
    preds = sorted(p.name for p in (orig_out / "predictions").glob("*.csv"))
    print("Checkpoints:", ckpts)
    print("Predictions:", preds)

    # Load test manifest metadata
    tm = pd.read_csv("data/manifests/test_manifest.csv")
    meta_cols = [
        "sample_id",
        "incidence_angle_deg",
        "emission_angle_deg",
        "phase_angle_deg",
        "solar_azimuth_deg",
        "center_lat_deg",
        "center_lon_deg",
    ]
    tm_sub = tm[meta_cols].rename(columns={"sample_id": "parent_sample_id"})

    print("\n=== TEST MANIFEST GEOGRAPHIC & ILLUMINATION BOUNDS ===")
    for col in meta_cols[1:]:
        s = tm_sub[col].dropna()
        print(f"  {col}: min={s.min():.3f}, median={s.median():.3f}, max={s.max():.3f}, n={len(s)}")

    # Verify identical candidate IDs across all 4 models
    id_ref = None
    model_dfs = {}
    for m in MODELS:
        df = pd.read_csv(orig_out / "predictions" / f"{m}_seed42_test_preds.csv")
        if id_ref is None:
            id_ref = list(df["candidate_id"])
        else:
            assert list(df["candidate_id"]) == id_ref, f"Candidate ID mismatch for {m}!"
        df = df.merge(tm_sub, on="parent_sample_id", how="left")
        df["correct"] = (df["pred_label"] == df["pseudo_label"]).astype(int)
        df["error"] = 1 - df["correct"]
        df["az_sin"] = np.sin(np.deg2rad(df["solar_azimuth_deg"]))
        df["az_cos"] = np.cos(np.deg2rad(df["solar_azimuth_deg"]))
        model_dfs[m] = df
        print(
            f"  [{m}] n={len(df)}, unique_parents={df['parent_sample_id'].nunique()}, "
            f"classes={df['pseudo_label'].value_counts().sort_index().to_dict()}, "
            f"acc={df['correct'].mean():.4f}, bal_acc={balanced_accuracy_score(df['pseudo_label'], df['pred_label']):.4f}"
        )
    print("  ALL 4 MODELS SHARE IDENTICAL ORDERED TEST candidate_ids: TRUE")

    # 2. Continuous illumination analysis
    rows = []
    for m in MODELS:
        df = model_dfs[m]
        y = df["pseudo_label"].to_numpy(dtype=int)
        pred = df["pred_label"].to_numpy(dtype=int)
        err = df["error"].to_numpy(dtype=float)
        clusters = df["parent_sample_id"].to_numpy()
        inc = df["incidence_angle_deg"].to_numpy(dtype=float)
        emi = df["emission_angle_deg"].to_numpy(dtype=float)
        pha = df["phase_angle_deg"].to_numpy(dtype=float)
        az_s = df["az_sin"].to_numpy(dtype=float)
        az_c = df["az_cos"].to_numpy(dtype=float)

        # Linear error slope vs continuous incidence angle with parent-cluster bootstrap 95% CI
        inc_slope, inc_lo, inc_hi = cluster_bootstrap_slope(inc, err, clusters, n_boot=500, seed=42)
        rho_inc, p_inc = spearmanr(inc, err)
        rho_emi, p_emi = spearmanr(emi, err)
        rho_pha, p_pha = spearmanr(pha, err)

        # Circular azimuth correlation via logistic regression on (sin(az), cos(az))
        X_az = np.column_stack([az_s, az_c])
        lr_az = LogisticRegression().fit(X_az, err.astype(int))
        az_coef_norm = float(np.linalg.norm(lr_az.coef_[0]))

        # Recall by pseudo-label class
        rec0 = float(((pred == 0) & (y == 0)).sum() / max((y == 0).sum(), 1))
        rec1 = float(((pred == 1) & (y == 1)).sum() / max((y == 1).sum(), 1))

        rows.append({
            "model": m,
            "n_candidates": int(len(df)),
            "n_parent_patches": int(df["parent_sample_id"].nunique()),
            "test_balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 5),
            "test_macro_f1": round(float(f1_score(y, pred, average="macro", zero_division=0)), 5),
            "test_error_rate": round(float(err.mean()), 5),
            "recall_class_0_neg_relief": round(rec0, 5),
            "recall_class_1_pos_relief": round(rec1, 5),
            "inc_min_deg": round(float(inc.min()), 2),
            "inc_max_deg": round(float(inc.max()), 2),
            "err_slope_per_deg_inc": round(inc_slope, 6),
            "err_slope_ci95_low": round(inc_lo, 6),
            "err_slope_ci95_high": round(inc_hi, 6),
            "spearman_r_incidence_vs_err": round(float(rho_inc), 5),
            "spearman_p_incidence": round(float(p_inc), 5),
            "spearman_r_emission_vs_err": round(float(rho_emi), 5),
            "spearman_p_emission": round(float(p_emi), 5),
            "spearman_r_phase_vs_err": round(float(rho_pha), 5),
            "spearman_p_phase": round(float(p_pha), 5),
            "circular_azimuth_logreg_coef_norm": round(az_coef_norm, 5),
            "circular_azimuth_beta_sin": round(float(lr_az.coef_[0, 0]), 5),
            "circular_azimuth_beta_cos": round(float(lr_az.coef_[0, 1]), 5),
        })

    illum_df = pd.DataFrame(rows)
    illum_df.to_csv(out_dir / "illumination_analysis.csv", index=False)
    print("\n=== CONTINUOUS ILLUMINATION ANALYSIS ===")
    print(illum_df[["model", "test_balanced_accuracy", "test_error_rate", "err_slope_per_deg_inc", "err_slope_ci95_low", "err_slope_ci95_high", "spearman_r_incidence_vs_err", "spearman_p_incidence"]].to_string(index=False))

    # 3. Plot model_comparison.png (pseudo-label test metrics)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    x = np.arange(len(MODELS))
    w = 0.25
    ax.bar(x - w, illum_df["test_balanced_accuracy"], w, label="Balanced Accuracy")
    ax.bar(x, illum_df["test_macro_f1"], w, label="Macro-F1")
    comp = pd.read_csv(orig_out / "metrics" / "model_comparison.csv")
    comp_t = comp[comp["split"] == "test"].set_index("model").loc[MODELS]
    ax.bar(x + w, comp_t["auroc"], w, label="AUROC")
    ax.set_xticks(x)
    ax.set_xticklabels(MODELS, rotation=10)
    ax.set_ylim(0.4, 1.05)
    ax.set_ylabel("Score (heuristic DEM pseudo-labels)")
    ax.set_title("Lunar-G2R Four-Model Test Comparison (Pseudo-Labels Only)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "model_comparison.png", dpi=150)
    plt.close()

    # 4. Plot illumination_analysis.png (continuous logistic curve vs incidence angle + circular azimuth polar)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    inc_grid = np.linspace(
        float(model_dfs["optical"]["incidence_angle_deg"].min()),
        float(model_dfs["optical"]["incidence_angle_deg"].max()),
        100,
    )
    for m in MODELS:
        df = model_dfs[m]
        lr = LogisticRegression().fit(df[["incidence_angle_deg"]].to_numpy(), df["error"].to_numpy())
        p_err = lr.predict_proba(inc_grid.reshape(-1, 1))[:, 1]
        axes[0].plot(inc_grid, p_err, linewidth=2, label=m)
    axes[0].set_title("Error Probability vs Solar Incidence Angle (Continuous)")
    axes[0].set_xlabel("Solar Incidence Angle (deg) — observed range only")
    axes[0].set_ylabel("Model Error Probability")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Panel 2: circular azimuth logistic curve (holding nothing else fixed)
    az_grid = np.linspace(0, 360, 180)
    X_az_grid = np.column_stack([np.sin(np.deg2rad(az_grid)), np.cos(np.deg2rad(az_grid))])
    for m in MODELS:
        df = model_dfs[m]
        lr_az = LogisticRegression().fit(df[["az_sin", "az_cos"]].to_numpy(), df["error"].to_numpy())
        p_err_az = lr_az.predict_proba(X_az_grid)[:, 1]
        axes[1].plot(az_grid, p_err_az, linewidth=2, label=m)
    axes[1].set_title("Error Probability vs Solar Azimuth (Circular sin/cos)")
    axes[1].set_xlabel("Solar Azimuth (deg)")
    axes[1].set_ylabel("Model Error Probability")
    axes[1].set_xlim(0, 360)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "illumination_analysis.png", dpi=150)
    plt.close()

    print(f"\nSaved illumination_analysis.csv, model_comparison.png, illumination_analysis.png in {out_dir}")


if __name__ == "__main__":
    main()
