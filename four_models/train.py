"""Train one or all four lunar relief classifiers."""
import argparse
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, classification_report

from dataset import LunarManifestDataset
from models import build_model


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, optimizer, criterion, device, model_name, scaler=None, train=False):
    model.train(train)
    losses, targets, predictions = [], [], []
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        label = batch["label"].to(device, non_blocking=True)
        dem = batch.get("dem")
        solar = batch.get("solar")
        dem = dem.to(device, non_blocking=True) if dem is not None else None
        solar = solar.to(device, non_blocking=True) if solar is not None else None
        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            with torch.autocast(device_type="cuda", dtype=torch.float16,
                                enabled=(device.type == "cuda" and scaler is not None)):
                logits = model(image=image, dem=dem, solar=solar)
                loss = criterion(logits, label)
            if train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        losses.append(loss.item())
        predictions.extend(logits.argmax(1).detach().cpu().tolist())
        targets.extend(label.detach().cpu().tolist())
    return {
        "loss": float(np.mean(losses)),
        "accuracy": accuracy_score(targets, predictions),
        "balanced_accuracy": balanced_accuracy_score(targets, predictions),
        "macro_f1": f1_score(targets, predictions, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(targets, predictions).tolist(),
        "report": classification_report(targets, predictions, zero_division=0),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="four_models/config.yaml")
    parser.add_argument("--model", choices=["all", "optical", "dem", "fusion", "solar_fusion"], default="all")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    seed_everything(cfg["training"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    d, t, m = cfg["data"], cfg["training"], cfg["model"]
    names = ["optical", "dem", "fusion", "solar_fusion"] if args.model == "all" else [args.model]
    output = Path(cfg["output_dir"])
    output.mkdir(parents=True, exist_ok=True)

    for name in names:
        needs_dem = name != "optical"
        needs_solar = name == "solar_fusion"
        train_ds = LunarManifestDataset(d["train_csv"], d["image_size"], needs_dem, needs_solar)
        val_ds = LunarManifestDataset(d["val_csv"], d["image_size"], needs_dem, needs_solar)
        train_loader = DataLoader(train_ds, batch_size=d["batch_size"], shuffle=True,
                                  num_workers=d["num_workers"], pin_memory=device.type == "cuda")
        val_loader = DataLoader(val_ds, batch_size=d["batch_size"], shuffle=False,
                                num_workers=d["num_workers"], pin_memory=device.type == "cuda")
        model = build_model(name, pretrained=m["pretrained"], num_classes=m["num_classes"]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=t["learning_rate"],
                                      weight_decay=t["weight_decay"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t["epochs"])
        criterion = nn.CrossEntropyLoss()
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and t["amp"]))
        best, stale = -1.0, 0
        model_dir = output / name
        model_dir.mkdir(parents=True, exist_ok=True)
        history = []

        print(f"\n=== Training {name} ===")
        for epoch in range(t["epochs"]):
            tr = run_epoch(model, train_loader, optimizer, criterion, device, name, scaler, train=True)
            va = run_epoch(model, val_loader, optimizer, criterion, device, name, scaler, train=False)
            scheduler.step()
            history.append({"epoch": epoch + 1, "train_loss": tr["loss"],
                             "val_loss": va["loss"], "val_balanced_accuracy": va["balanced_accuracy"],
                             "val_macro_f1": va["macro_f1"]})
            print(f"{epoch+1:03d}/{t['epochs']} train_loss={tr['loss']:.4f} "
                  f"val_loss={va['loss']:.4f} val_bal_acc={va['balanced_accuracy']:.4f}")
            if va["balanced_accuracy"] > best:
                best, stale = va["balanced_accuracy"], 0
                torch.save({"model_name": name, "model_state_dict": model.state_dict(),
                            "config": cfg, "best_val": va}, model_dir / "best.pt")
            else:
                stale += 1
                if stale >= t["patience"]:
                    print("Early stopping.")
                    break
        pd.DataFrame(history).to_csv(model_dir / "history.csv", index=False)

        test_csv = d.get("test_csv")
        if test_csv and Path(test_csv).exists():
            test_ds = LunarManifestDataset(test_csv, d["image_size"], needs_dem, needs_solar)
            test_loader = DataLoader(test_ds, batch_size=d["batch_size"], shuffle=False,
                                     num_workers=d["num_workers"])
            checkpoint = torch.load(model_dir / "best.pt", map_location=device)
            model.load_state_dict(checkpoint["model_state_dict"])
            result = run_epoch(model, test_loader, None, criterion, device, name, None, train=False)
            (model_dir / "test_metrics.txt").write_text(
                f"Balanced accuracy: {result['balanced_accuracy']:.4f}\n"
                f"Macro F1: {result['macro_f1']:.4f}\n"
                f"Accuracy: {result['accuracy']:.4f}\n"
                f"Confusion matrix: {result['confusion_matrix']}\n\n{result['report']}")
            print(f"Test balanced accuracy: {result['balanced_accuracy']:.4f}")


if __name__ == "__main__":
    main()
