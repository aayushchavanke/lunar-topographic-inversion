#!/usr/bin/env python3
"""Propose topographic crater/depression and mound candidates from DEM patches.

This is a candidate generator, NOT an automatic scientific labeller. Every
proposal must be reviewed before assigning a class.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter

def read_dem(path):
    if path.suffix.lower()==".npy": arr=np.load(path).astype("float32")
    elif path.suffix.lower()==".npz":
        z=np.load(path); arr=z[z.files[0]].astype("float32")
    else:
        import rasterio
        with rasterio.open(path) as ds:
            arr=ds.read(1).astype("float32")
            if ds.nodata is not None: arr[arr==ds.nodata]=np.nan
    arr[~np.isfinite(arr)]=np.nan
    if np.isfinite(arr).mean()<.95: raise ValueError("More than 5% invalid DEM pixels")
    med=np.nanmedian(arr)
    return np.where(np.isfinite(arr),arr,med)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--output",type=Path,default=Path("data/candidate_review.csv"))
    p.add_argument("--scale-px",type=float,default=8.0)
    p.add_argument("--min-relief-m",type=float,default=3.0,
                   help="Proposal threshold; confirm DEM vertical units first")
    p.add_argument("--max-per-patch",type=int,default=4)
    a=p.parse_args(); df=pd.read_csv(a.manifest); rows=[]
    for _,r in df.iterrows():
        raw=r.get("dem_path","")
        if not isinstance(raw,str) or not raw: continue
        path=Path(raw)
        if not path.exists(): continue
        try:
            z=read_dem(path)
            residual=z-gaussian_filter(z,sigma=a.scale_px)
            radius=max(3,int(a.scale_px))
            for kind,mask,sign in [
                ("positive_relief_candidate",residual==maximum_filter(residual,size=2*radius+1),1),
                ("negative_relief_candidate",residual==minimum_filter(residual,size=2*radius+1),-1)]:
                yy,xx=np.where(mask & (sign*residual>=a.min_relief_m))
                vals=sorted([(float(sign*residual[y,x]),int(y),int(x))
                             for y,x in zip(yy,xx)],reverse=True)[:a.max_per_patch]
                for relief,y,x in vals:
                    rows.append({"sample_id":r.sample_id,"split":r.get("split",""),
                      "candidate_type":kind,"x_px":x,"y_px":y,
                      "relative_relief_m_approx":round(relief,3),
                      "dem_path":str(path),"image_path":r.get("image_path",""),
                      "incidence_angle_deg":r.get("incidence_angle_deg",np.nan),
                      "solar_azimuth_deg":r.get("solar_azimuth_deg",np.nan),
                      "label":-1,"review_status":"pending","reviewed_class":"",
                      "reviewer_notes":""})
        except Exception as e:
            rows.append({"sample_id":r.get("sample_id",""),"candidate_type":"read_error",
                         "dem_path":str(path),"label":-1,"review_status":"exclude",
                         "reviewer_notes":str(e)})
    a.output.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(a.output,index=False)
    print(f"Wrote {len(rows):,} proposals to {a.output}")
    print("Proposals are not labels. Review morphology, context, edge effects and registration.")
if __name__=="__main__":main()
