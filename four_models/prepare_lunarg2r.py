#!/usr/bin/env python3
"""Build Lunar-G2R manifests by joining split IDs, metadata, DEM and render files."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from typing import Optional
import pandas as pd

SPLITS=("train","val","test")
RASTER_EXTS={".tif",".tiff",".img",".jp2",".png",".jpg",".jpeg",".npy",".npz"}

def read_ids(path:Path)->list[str]:
    df=pd.read_csv(path,header=None,dtype=str,comment="#")
    return [x for x in df.iloc[:,0].dropna().astype(str).str.strip()
            if x and x.lower() not in {"id","sample_id"}]

def index_files(root:Optional[Path])->dict[str,Path]:
    out={}
    if root is None:return out
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in RASTER_EXTS:
            out.setdefault(p.stem,p)
    return out

def match(index:dict[str,Path],sid:str)->Optional[Path]:
    if sid in index:return index[sid]
    hits=[p for stem,p in index.items() if stem.endswith(sid) or sid.endswith(stem)]
    return hits[0] if len(hits)==1 else None

def meta_index(root:Path)->dict[str,Path]:
    out={}
    for p in root.rglob("*.json"):
        stem=p.stem
        sid=stem[len("metadata_"):] if stem.startswith("metadata_") else stem
        out[sid]=p
    return out

def fields(path:Optional[Path])->dict:
    if path is None:return {}
    m=json.loads(path.read_text(encoding="utf-8")); p=m.get("pds_metadata") or {}
    sun=m.get("sun_pos") or [None,None,None]
    return {
      "incidence_angle_deg":p.get("incidence_angle"),"incidence_deg":p.get("incidence_angle"),
      "emission_angle_deg":p.get("emission_angle"),"emission_deg":p.get("emission_angle"),
      "phase_angle_deg":p.get("phase_angle"),"solar_azimuth_deg":p.get("sub_solar_azm"),
      "north_azimuth_deg":p.get("north_azm"),"center_lat_deg":p.get("center_lat"),
      "center_lon_deg":p.get("center_lon"),"lro_image_id":p.get("name"),
      "acquisition_start":p.get("start_time"),"texture_file":m.get("texture_file"),
      "sun_pos_x":sun[0] if len(sun)>0 else None,"sun_pos_y":sun[1] if len(sun)>1 else None,
      "sun_pos_z":sun[2] if len(sun)>2 else None,
    }

def main():
    a=argparse.ArgumentParser(description=__doc__)
    for s in SPLITS:a.add_argument(f"--{s}-csv",type=Path,required=True)
    a.add_argument("--metadata-dir",type=Path,required=True)
    a.add_argument("--dem-dir",type=Path);a.add_argument("--image-dir",type=Path)
    a.add_argument("--output",type=Path,default=Path("data/manifests"))
    a.add_argument("--require-paired",action="store_true")
    x=a.parse_args()
    for p in [getattr(x,f"{s}_csv") for s in SPLITS]+[x.metadata_dir]:
        if not p.exists():a.error(f"Missing path: {p}")
    mi=meta_index(x.metadata_dir); di=index_files(x.dem_dir); ii=index_files(x.image_dir)
    x.output.mkdir(parents=True,exist_ok=True); seen=set(); missing={"metadata":0,"dem":0,"image":0}
    total=0
    for split in SPLITS:
        ids=read_ids(getattr(x,f"{split}_csv")); rows=[]
        if len(ids)!=len(set(ids)):raise ValueError(f"Duplicate IDs within {split}")
        for sid in ids:
            if sid in seen:raise ValueError(f"Split leakage: {sid}")
            seen.add(sid); total+=1
            mp=mi.get(sid); dp=match(di,sid) if x.dem_dir else None; ip=match(ii,sid) if x.image_dir else None
            if mp is None:missing["metadata"]+=1
            if x.dem_dir and dp is None:missing["dem"]+=1
            if x.image_dir and ip is None:missing["image"]+=1
            rows.append({"sample_id":sid,"split":split,
              "image_path":str(ip.resolve()) if ip else "",
              "dem_path":str(dp.resolve()) if dp else "",
              "metadata_path":str(mp.resolve()) if mp else "",
              "label":-1,"label_name":"unlabelled",**fields(mp)})
        out=x.output/f"{split}_manifest.csv";pd.DataFrame(rows).to_csv(out,index=False)
        print(f"{split}: {len(rows):,} -> {out}")
    print(f"Total unique samples: {total:,}; missing: {missing}")
    if x.require_paired and any(missing.values()):return 2
    return 0
if __name__=="__main__":
    try:raise SystemExit(main())
    except (ValueError,json.JSONDecodeError) as e:
        print(f"ERROR: {e}",file=sys.stderr);raise SystemExit(1)
