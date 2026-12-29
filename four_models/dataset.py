"""Manifest dataset for aligned Lunar-G2R optical/DEM pairs."""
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
    rasterio=None

def _resolve(base,value):
    p=Path(str(value))
    return p if p.is_absolute() else (base/p).resolve()

def _read_raster(path):
    if path.suffix.lower()==".npy": return np.load(path).astype(np.float32)
    if path.suffix.lower()==".npz":
        z=np.load(path); return z[z.files[0]].astype(np.float32)
    if rasterio is not None:
        with rasterio.open(path) as src:
            a=src.read()
            if src.nodata is not None: a=a.astype(np.float32); a[a==src.nodata]=np.nan
        return a
    return np.asarray(Image.open(path),dtype=np.float32)

def _read_image(path,size):
    if path.suffix.lower() in {".img",".jp2",".tif",".tiff"} and rasterio is not None:
        a=_read_raster(path)
        if a.ndim==2:a=np.repeat(a[None,...],3,axis=0)
        elif a.shape[0]==1:a=np.repeat(a,3,axis=0)
        elif a.shape[0]>=3:a=a[:3]
        a=np.moveaxis(a,0,-1).astype(np.float32)
        lo=np.nanpercentile(a,1); hi=np.nanpercentile(a,99)
        a=np.clip((a-lo)/max(float(hi-lo),1e-6),0,1)
        im=Image.fromarray((a*255).astype(np.uint8))
    else: im=Image.open(path).convert("RGB")
    return im.convert("RGB").resize((size,size),Image.Resampling.BILINEAR)

def _read_dem(path):
    a=_read_raster(path)
    if a.ndim==3:a=a[0]
    a=a.astype(np.float32);a[~np.isfinite(a)]=np.nan
    finite=np.isfinite(a)
    if not finite.any():raise ValueError(f"No valid DEM pixels: {path}")
    a=np.where(finite,a,np.nanmedian(a))
    # Robust dimensionless shape normalization; physical relief remains in
    # manifest/candidate tables, not these network input channels.
    med=np.median(a);scale=np.percentile(np.abs(a-med),95)
    return ((a-med)/max(float(scale),1e-6)).astype(np.float32)

def _dem_channels(path,size):
    z=torch.from_numpy(_read_dem(path))[None,None]
    z=F.interpolate(z,size=(size,size),mode="bilinear",align_corners=False)[0,0]
    gy,gx=torch.gradient(z)
    channels=torch.stack([z,gx,gy],dim=0)
    for i in (1,2):
        s=torch.quantile(channels[i].abs().flatten(),.95).clamp_min(1e-6)
        channels[i]=channels[i]/s
    return channels.float()

class LunarManifestDataset(Dataset):
    def __init__(self,csv_path,image_size=128,needs_dem=False,needs_solar=False,
                 require_labels=True):
        self.csv_path=Path(csv_path).resolve();self.base=self.csv_path.parent
        frame=pd.read_csv(self.csv_path)
        required={"image_path","label"}
        if needs_dem:required.add("dem_path")
        if needs_solar:required.update({"incidence_deg","solar_azimuth_deg","emission_deg"})
        missing=required-set(frame.columns)
        if missing:raise ValueError(f"{self.csv_path}: missing columns {sorted(missing)}")
        frame=frame[frame.label.isin([0,1])].reset_index(drop=True)
        if require_labels and frame.empty:
            raise ValueError(f"{self.csv_path}: no reviewed labels 0/1. Unlabelled (-1) rows are excluded.")
        self.frame=frame;self.image_size=image_size
        self.needs_dem=needs_dem;self.needs_solar=needs_solar

    def __len__(self):return len(self.frame)
    def __getitem__(self,index):
        row=self.frame.iloc[index]
        ip=_resolve(self.base,row.image_path)
        image=_read_image(ip,self.image_size)
        image=torch.from_numpy(np.asarray(image,dtype=np.float32)/255).permute(2,0,1)
        out={"image":image,"label":torch.tensor(int(row.label),dtype=torch.long)}
        if self.needs_dem:out["dem"]=_dem_channels(_resolve(self.base,row.dem_path),self.image_size)
        if self.needs_solar:
            az=np.deg2rad(float(row.solar_azimuth_deg))
            out["solar"]=torch.tensor([float(row.incidence_deg)/90,np.sin(az),np.cos(az),
                                       float(row.emission_deg)/90],dtype=torch.float32)
        return out
