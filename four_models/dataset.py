"""Manifest-based dataset loader. Expects pre-registered optical/DEM pairs."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
import torch.nn.functional as F

try:
    import rasterio
except ImportError:
    rasterio = None


def _resolve(base: Path, value: str) -> Path:
    p = Path(str(value))
    return p if p.is_absolute() else (base / p).resolve()


def _read_dem(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(path).astype(np.float32)
    elif suffix in {".tif", ".tiff"}:
        if rasterio is None:
            raise ImportError("Install rasterio to read GeoTIFF DEMs.")
        with rasterio.open(path) as src:
            arr = src.read(1).astype(np.float32)
            if src.nodata is not None:
                arr[arr == src.nodata] = np.nan
    else:
        arr = np.asarray(Image.open(path).convert("F"), dtype=np.float32)
    finite = np.isfinite(arr)
    fill = float(np.nanmedian(arr)) if finite.any() else 0.0
    arr = np.where(finite, arr, fill)
    # Robust per-patch scaling. Preserve signed shape around the median.
    med = np.median(arr)
    scale = np.percentile(np.abs(arr - med), 95)
    arr = (arr - med) / max(float(scale), 1e-6)
    return arr.astype(np.float32)


def _dem_channels(path: Path, size: int) -> torch.Tensor:
    z = torch.from_numpy(_read_dem(path))[None, None]
    z = F.interpolate(z, size=(size, size), mode="bilinear", align_corners=False)[0, 0]
    gy, gx = torch.gradient(z)
    channels = torch.stack([z, gx, gy], dim=0)
    # Keep derivative channels on a comparable robust scale.
    for i in (1, 2):
        s = torch.quantile(channels[i].abs().flatten(), 0.95).clamp_min(1e-6)
        channels[i] = channels[i] / s
    return channels.float()


class LunarManifestDataset(Dataset):
    def __init__(self, csv_path: str, image_size: int = 128, needs_dem: bool = False,
                 needs_solar: bool = False):
        self.csv_path = Path(csv_path).resolve()
        self.base = self.csv_path.parent
        self.frame = pd.read_csv(self.csv_path)
        required = {"image_path", "label"}
        if needs_dem:
            required.add("dem_path")
        if needs_solar:
            required.update({"incidence_deg", "solar_azimuth_deg", "emission_deg"})
        missing = required - set(self.frame.columns)
        if missing:
            raise ValueError(f"{self.csv_path}: missing columns {sorted(missing)}")
        self.image_size = image_size
        self.needs_dem = needs_dem
        self.needs_solar = needs_solar

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        image_path = _resolve(self.base, row.image_path)
        image = Image.open(image_path).convert("RGB").resize(
            (self.image_size, self.image_size), Image.Resampling.BILINEAR)
        image = np.asarray(image, dtype=np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1)
        sample = {"image": image, "label": torch.tensor(int(row.label), dtype=torch.long)}
        if self.needs_dem:
            dem_path = _resolve(self.base, row.dem_path)
            sample["dem"] = _dem_channels(dem_path, self.image_size)
        if self.needs_solar:
            az = np.deg2rad(float(row.solar_azimuth_deg))
            solar = [float(row.incidence_deg) / 90.0, np.sin(az), np.cos(az),
                     float(row.emission_deg) / 90.0]
            sample["solar"] = torch.tensor(solar, dtype=torch.float32)
        return sample
