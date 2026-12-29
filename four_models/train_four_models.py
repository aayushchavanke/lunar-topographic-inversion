#!/usr/bin/env python3
"""Train exactly FOUR exploratory models for lunar relief-sign discrimination.

Models (exact 4 configurations):
  1. optical           : Frozen DINOv3 ViT-S/16 (or documented DINOv2 ViT-S/14 fallback) + MLP head
  2. dem               : Compact CNN (3ch: residual, grad_x, grad_y) + MLP head
  3. optical_dem       : Frozen optical embedding + compact DEM CNN + fused MLP head
  4. optical_dem_solar : Frozen optical embedding + compact DEM CNN + solar MLP + fused MLP head

IMPORTANT:
- Labels are HEURISTIC PSEUDO-LABELS derived from DEM relief sign.
- DEM-using models (2, 3, 4) receive information directly related to the label definition.
  Their metrics MUST NOT be interpreted as independent proof of geological crater/mound recognition.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import get_token, model_info
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoImageProcessor, AutoModel


MODELS = ["optical", "dem", "optical_dem", "optical_dem_solar"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_optical_encoder(ecfg: dict) -> tuple[str, str]:
    """Resolve preferred DINOv3 or explicitly authorized DINOv2 fallback."""
    preferred = ecfg["preferred_model_id"]
    fallback = ecfg["fallback_model_id"]
    allow_fallback = bool(ecfg.get("allow_fallback", False))
    token = get_token()

    try:
        info = model_info(preferred, token=token)
        if not info.gated or token is not None:
            print(f"[Encoder] Using PREFERRED encoder: {preferred}")
            return preferred, "preferred_dinov3"
        reason = f"{preferred} is gated ({info.gated}) and no Hugging Face token is configured."
    except Exception as e:
        reason = f"Could not access {preferred}: {type(e).__name__}: {e}"

    if not allow_fallback:
        raise RuntimeError(f"Preferred encoder unavailable and allow_fallback=False. {reason}")

    print(f"[Encoder] WARNING: {reason}")
    print(f"[Encoder] Falling back to authorized pretrained encoder: {fallback}")
    return fallback, f"fallback_dinov2 ({reason})"


def normalize_optical_to_uint8_rgb(arr: np.ndarray) -> np.ndarray:
    """Convert (N, H, W) float32 grayscale optical crops to (N, H, W, 3) uint8 RGB."""
    n, h, w = arr.shape
    out = np.empty((n, h, w, 3), dtype=np.uint8)
    for i in range(n):
        img = arr[i]
        lo, hi = np.percentile(img, [1, 99])
        if hi - lo > 1e-6:
            scaled = np.clip((img - lo) / (hi - lo), 0.0, 1.0)
        else:
            scaled = np.zeros_like(img, dtype=np.float32)
        u8 = (scaled * 255.0).astype(np.uint8)
        out[i, :, :, 0] = u8
        out[i, :, :, 1] = u8
        out[i, :, :, 2] = u8
    return out


def extract_and_cache_optical_features(cfg: dict, device: torch.device) -> tuple[dict[str, np.ndarray], str, str]:
    dcfg = cfg["data"]
    ecfg = cfg["optical_encoder"]
    prep_dir = Path(dcfg["prepared_dir"])
    feat_dir = Path(cfg["output_dir"]) / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)

    model_id, encoder_note = resolve_optical_encoder(ecfg)
    input_size = int(ecfg.get("input_size", 224))
    batch_size = int(ecfg.get("extract_batch_size", 64))

    # Deterministic cache key
    key_raw = f"{model_id}|size={input_size}|crop={dcfg['crop_size']}|prep={prep_dir.resolve()}"
    cache_key = hashlib.sha1(key_raw.encode("utf-8")).hexdigest()[:12]
    meta_path = feat_dir / f"optical_features_{cache_key}_meta.json"

    paths = {s: feat_dir / f"optical_{s}_{cache_key}.npy" for s in ["train", "val", "test"]}
    if all(p.exists() for p in paths.values()) and meta_path.exists():
        print(f"[Cache] Reusing cached optical embeddings (key={cache_key}) from {feat_dir}")
        feats = {s: np.load(paths[s]) for s in ["train", "val", "test"]}
        return feats, model_id, encoder_note

    print(f"[Extract] Loading {model_id} onto {device} for frozen feature extraction...")
    processor = AutoImageProcessor.from_pretrained(model_id)
    backbone = AutoModel.from_pretrained(model_id).to(device)
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)

    mean = torch.tensor(processor.image_mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor(processor.image_std, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    feats = {}
    t0 = time.time()
    for split in ["train", "val", "test"]:
        raw = np.load(prep_dir / f"{split}_optical_{dcfg['crop_size']}.npy")
        n = len(raw)
        rgb = normalize_optical_to_uint8_rgb(raw)
        out_chunks = []

        bs = batch_size
        i = 0
        while i < n:
            j = min(i + bs, n)
            batch_np = rgb[i:j]  # (B, H, W, 3) uint8
            x = torch.from_numpy(batch_np).permute(0, 3, 1, 2).to(device, non_blocking=True).float() / 255.0
            x = F.interpolate(x, size=(input_size, input_size), mode="bicubic", align_corners=False)
            x = (x - mean) / std
            try:
                with torch.inference_mode():
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                        outputs = backbone(pixel_values=x)
                        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                            emb = outputs.pooler_output
                        else:
                            emb = outputs.last_hidden_state[:, 0]
                out_chunks.append(emb.float().cpu().numpy())
                i = j
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                bs = max(8, bs // 2)
                print(f"[Extract] CUDA OOM; reducing extract batch size to {bs}")

        arr = np.concatenate(out_chunks, axis=0).astype(np.float32)
        np.save(paths[split], arr)
        feats[split] = arr
        print(f"[Extract] {split}: {arr.shape} saved to {paths[split]}")

    del backbone
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_id": model_id,
                "encoder_note": encoder_note,
                "cache_key": cache_key,
                "input_size": input_size,
                "extraction_seconds": round(time.time() - t0, 2),
                "shapes": {k: list(v.shape) for k, v in feats.items()},
            },
            f,
            indent=2,
        )
    return feats, model_id, encoder_note


class CompactDEMCNN(nn.Module):
    """Compact 3-channel CNN for (residual, grad_x, grad_y) DEM crops."""

    def __init__(self, embed_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, embed_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SolarMLP(nn.Module):
    """Small MLP for (incidence_deg, emission_deg, sin_azimuth, cos_azimuth)."""

    def __init__(self, in_dim: int = 4, embed_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, embed_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FourModelNet(nn.Module):
    def __init__(
        self,
        model_name: str,
        opt_dim: int,
        dem_embed_dim: int = 128,
        solar_embed_dim: int = 32,
        head_hidden_dim: int = 128,
        dropout: float = 0.2,
        num_classes: int = 2,
    ):
        super().__init__()
        self.model_name = model_name
        self.use_opt = model_name in ("optical", "optical_dem", "optical_dem_solar")
        self.use_dem = model_name in ("dem", "optical_dem", "optical_dem_solar")
        self.use_solar = model_name == "optical_dem_solar"

        fused_dim = 0
        if self.use_opt:
            fused_dim += opt_dim
        if self.use_dem:
            self.dem_encoder = CompactDEMCNN(embed_dim=dem_embed_dim)
            fused_dim += dem_embed_dim
        if self.use_solar:
            self.solar_encoder = SolarMLP(in_dim=4, embed_dim=solar_embed_dim)
            fused_dim += solar_embed_dim

        self.head = nn.Sequential(
            nn.Linear(fused_dim, head_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(head_hidden_dim, num_classes),
        )

    def forward(
        self,
        opt_emb: torch.Tensor | None,
        dem: torch.Tensor | None,
        solar: torch.Tensor | None,
    ) -> torch.Tensor:
        parts = []
        if self.use_opt:
            parts.append(opt_emb)
        if self.use_dem:
            parts.append(self.dem_encoder(dem))
        if self.use_solar:
            parts.append(self.solar_encoder(solar))
        fused = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
        return self.head(fused)


def compute_val_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    preds = probs.argmax(axis=1)
    bal_acc = float(balanced_accuracy_score(y_true, preds))
    f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
    try:
        auroc = float(roc_auc_score(y_true, probs[:, 1]))
    except Exception:
        auroc = float("nan")
    acc = float((preds == y_true).mean())
    return {"accuracy": acc, "balanced_accuracy": bal_acc, "macro_f1": f1, "auroc": auroc}


def train_one_model(
    model_name: str,
    cfg: dict,
    seed: int,
    opt_feats: dict[str, np.ndarray],
    dem_data: dict[str, np.ndarray],
    solar_data: dict[str, np.ndarray],
    labels: dict[str, np.ndarray],
    device: torch.device,
    encoder_id: str,
    encoder_note: str,
) -> dict:
    set_seed(seed)
    tcfg = cfg["training"]
    mcfg = cfg["model"]
    out_dir = Path(cfg["output_dir"])
    ckpt_dir = out_dir / "checkpoints"
    log_dir = out_dir / "logs"
    pred_dir = out_dir / "predictions"
    for d in (ckpt_dir, log_dir, pred_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Standardize solar features using train split only
    s_mean = solar_data["train"].mean(axis=0, keepdims=True)
    s_std = np.maximum(solar_data["train"].std(axis=0, keepdims=True), 1e-6)
    solar_norm = {k: (v - s_mean) / s_std for k, v in solar_data.items()}

    # Build TensorDatasets
    def make_ds(split: str) -> TensorDataset:
        return TensorDataset(
            torch.from_numpy(opt_feats[split]),
            torch.from_numpy(dem_data[split]),
            torch.from_numpy(solar_norm[split]),
            torch.from_numpy(labels[split]),
        )

    batch_size = int(tcfg["batch_size"])
    use_pin = device.type == "cuda"
    train_loader = DataLoader(make_ds("train"), batch_size=batch_size, shuffle=True, pin_memory=use_pin)
    val_loader = DataLoader(make_ds("val"), batch_size=batch_size * 2, shuffle=False, pin_memory=use_pin)
    test_loader = DataLoader(make_ds("test"), batch_size=batch_size * 2, shuffle=False, pin_memory=use_pin)

    # Class-weighted CE if imbalanced
    counts = np.bincount(labels["train"], minlength=2).astype(np.float32)
    weights = counts.sum() / np.maximum(2.0 * counts, 1.0)
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    model = FourModelNet(
        model_name=model_name,
        opt_dim=opt_feats["train"].shape[1],
        dem_embed_dim=int(mcfg["dem_embed_dim"]),
        solar_embed_dim=int(mcfg["solar_embed_dim"]),
        head_hidden_dim=int(mcfg["head_hidden_dim"]),
        dropout=float(tcfg["dropout"]),
        num_classes=int(mcfg["num_classes"]),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg["learning_rate"]),
        weight_decay=float(tcfg["weight_decay"]),
    )
    use_amp = bool(tcfg.get("amp", True)) and (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    epochs = int(tcfg["epochs"])
    patience = int(tcfg["patience"])
    best_bal_acc = -1.0
    best_epoch = 0
    bad_epochs = 0
    history = []
    ckpt_path = ckpt_dir / f"{model_name}_seed{seed}.pt"

    print(f"\n========== Training {model_name} (seed={seed}, device={device}, amp={use_amp}) ==========")
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0
        for opt_b, dem_b, sol_b, y_b in train_loader:
            opt_b = opt_b.to(device, non_blocking=True)
            dem_b = dem_b.to(device, non_blocking=True)
            sol_b = sol_b.to(device, non_blocking=True)
            y_b = y_b.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(opt_b, dem_b, sol_b)
                loss = criterion(logits, y_b)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg.get("grad_clip_norm", 1.0)))
            scaler.step(optimizer)
            scaler.update()

            bs_cur = y_b.size(0)
            tr_loss_sum += float(loss.item()) * bs_cur
            tr_n += bs_cur

        tr_loss = tr_loss_sum / max(tr_n, 1)

        # Validation
        model.eval()
        val_loss_sum = 0.0
        val_n = 0
        val_probs = []
        val_y = []
        with torch.inference_mode():
            for opt_b, dem_b, sol_b, y_b in val_loader:
                opt_b = opt_b.to(device, non_blocking=True)
                dem_b = dem_b.to(device, non_blocking=True)
                sol_b = sol_b.to(device, non_blocking=True)
                y_b = y_b.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(opt_b, dem_b, sol_b)
                    loss = criterion(logits, y_b)
                probs = F.softmax(logits.float(), dim=1)
                val_loss_sum += float(loss.item()) * y_b.size(0)
                val_n += y_b.size(0)
                val_probs.append(probs.cpu().numpy())
                val_y.append(y_b.cpu().numpy())

        val_loss = val_loss_sum / max(val_n, 1)
        val_probs_np = np.concatenate(val_probs, axis=0)
        val_y_np = np.concatenate(val_y, axis=0)
        vm = compute_val_metrics(val_y_np, val_probs_np)

        row = {
            "epoch": epoch,
            "train_loss": round(tr_loss, 5),
            "val_loss": round(val_loss, 5),
            "val_acc": round(vm["accuracy"], 5),
            "val_bal_acc": round(vm["balanced_accuracy"], 5),
            "val_macro_f1": round(vm["macro_f1"], 5),
            "val_auroc": round(vm["auroc"], 5),
        }
        history.append(row)
        print(
            f"  ep {epoch:02d}/{epochs} | tr_loss={tr_loss:.4f} | val_loss={val_loss:.4f} "
            f"| val_bal_acc={vm['balanced_accuracy']:.4f} | val_f1={vm['macro_f1']:.4f} | val_auroc={vm['auroc']:.4f}"
        )

        if vm["balanced_accuracy"] > best_bal_acc:
            best_bal_acc = vm["balanced_accuracy"]
            best_epoch = epoch
            bad_epochs = 0
            torch.save(
                {
                    "model_name": model_name,
                    "seed": seed,
                    "epoch": epoch,
                    "val_balanced_accuracy": best_bal_acc,
                    "state_dict": model.state_dict(),
                    "solar_mean": s_mean,
                    "solar_std": s_std,
                    "optical_encoder_id": encoder_id,
                    "optical_encoder_note": encoder_note,
                    "config": cfg,
                },
                ckpt_path,
            )
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"  Early stopping at epoch {epoch} (best epoch={best_epoch}, val_bal_acc={best_bal_acc:.4f})")
                break

    train_seconds = time.time() - t_start
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2) if device.type == "cuda" else 0.0
    )

    # Save training log
    log_df = pd.DataFrame(history)
    log_df.to_csv(log_dir / f"{model_name}_seed{seed}_history.csv", index=False)

    # Load best checkpoint and export val & test predictions
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    t_inf = time.time()
    for split, loader in [("val", val_loader), ("test", test_loader)]:
        probs_list, y_list = [], []
        with torch.inference_mode():
            for opt_b, dem_b, sol_b, y_b in loader:
                opt_b = opt_b.to(device, non_blocking=True)
                dem_b = dem_b.to(device, non_blocking=True)
                sol_b = sol_b.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(opt_b, dem_b, sol_b)
                probs_list.append(F.softmax(logits.float(), dim=1).cpu().numpy())
                y_list.append(y_b.numpy())
        p_np = np.concatenate(probs_list, axis=0)
        y_np = np.concatenate(y_list, axis=0)
        manifest_s = pd.read_csv(Path(cfg["data"]["prepared_dir"]) / f"{split}_candidate_manifest.csv")
        pred_df = manifest_s[["candidate_id", "parent_sample_id", "x_px", "y_px", "pseudo_label", "split"]].copy()
        pred_df["prob_neg_relief_0"] = p_np[:, 0]
        pred_df["prob_pos_relief_1"] = p_np[:, 1]
        pred_df["pred_label"] = p_np.argmax(axis=1)
        pred_df["pred_confidence"] = p_np.max(axis=1)
        pred_df.to_csv(pred_dir / f"{model_name}_seed{seed}_{split}_preds.csv", index=False)
    inf_seconds = time.time() - t_inf

    summary = {
        "model_name": model_name,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_balanced_accuracy": round(best_bal_acc, 5),
        "train_seconds": round(train_seconds, 2),
        "inference_seconds_val_test": round(inf_seconds, 2),
        "peak_vram_mb": peak_vram_mb,
        "batch_size": batch_size,
        "checkpoint": str(ckpt_path),
        "optical_encoder_id": encoder_id,
        "optical_encoder_note": encoder_note,
    }
    return summary


def main() -> None:
    import yaml

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    p.add_argument("--model", choices=["all"] + MODELS, default="all")
    args = p.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config_snapshot.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)

    # 1. Extract/cache frozen optical embeddings once for Models 1, 3, 4
    opt_feats, encoder_id, encoder_note = extract_and_cache_optical_features(cfg, device)

    # 2. Load prepared DEM/solar/pseudo-label arrays (no TIFF decoding)
    prep_dir = Path(cfg["data"]["prepared_dir"])
    dem_data = {s: np.load(prep_dir / f"{s}_dem_3x64.npy") for s in ["train", "val", "test"]}
    solar_data = {s: np.load(prep_dir / f"{s}_solar_4.npy") for s in ["train", "val", "test"]}
    labels = {s: np.load(prep_dir / f"{s}_pseudo_labels.npy") for s in ["train", "val", "test"]}

    to_run = MODELS if args.model == "all" else [args.model]
    seeds = cfg["training"].get("seeds", [42])
    summaries = []
    for seed in seeds:
        for m in to_run:
            summaries.append(
                train_one_model(
                    m, cfg, seed, opt_feats, dem_data, solar_data, labels, device, encoder_id, encoder_note
                )
            )

    summary_path = out_dir / "logs" / "training_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)
    print(f"\nSaved training summary to {summary_path}")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
