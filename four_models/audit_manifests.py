#!/usr/bin/env python3
"""Audit paired manifests for missing paths, duplicate IDs and label values."""
import argparse
from pathlib import Path
import pandas as pd

def main():
 p=argparse.ArgumentParser();p.add_argument("manifests",nargs="+",type=Path);a=p.parse_args()
 seen=set();errors=0
 for f in a.manifests:
  d=pd.read_csv(f);print(f"\n{f}: {len(d):,} rows")
  for c in ("sample_id","image_path","dem_path","label"):
   if c not in d: print(" missing column:",c);errors+=1
  if "sample_id" in d:
   dup=int(d.sample_id.duplicated().sum());overlap=len(set(d.sample_id.astype(str))&seen)
   print(f" duplicate IDs={dup}; cross-file overlap={overlap}")
   errors+=int(dup>0 or overlap>0);seen.update(d.sample_id.astype(str))
  for c in ("image_path","dem_path"):
   if c in d:
    missing=sum(not isinstance(v,str) or not v or not Path(v).exists() for v in d[c])
    print(f" {c} missing files={missing}");errors+=int(missing>0)
  if "label" in d:
   labels=set(d.label.dropna().astype(int));print(" labels:",sorted(labels))
   errors+=int(not labels.issubset({-1,0,1}))
 print("\n", "FAILED" if errors else "BASIC CHECKS PASSED")
 return int(errors>0)
if __name__=="__main__":raise SystemExit(main())
