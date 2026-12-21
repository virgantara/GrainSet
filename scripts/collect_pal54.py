#!/usr/bin/env python3
"""Collect only lightweight PAL54 analysis evidence, not checkpoints or features."""
from pathlib import Path
import datetime,zipfile
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/"runs/pal54_joint_reuse"
if not out.is_dir():raise SystemExit("PAL54 results missing")
dest=ROOT/f"PAL54_ANALYSIS_{datetime.datetime.now():%Y%m%d_%H%M%S}.zip"
with zipfile.ZipFile(dest,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for f in out.rglob("*"):
        if f.is_file() and f.suffix in (".csv",".json",".log") and "wandb" not in f.relative_to(out).parts:
            if f.name=="labeled_samples.csv":continue
            z.write(f,f.relative_to(ROOT))
    for folder in ("pal52_final_reuse","pal53_extra_reuse"):
        for f in (ROOT/"runs"/folder).glob("*"):
            if f.is_file() and f.suffix in (".csv",".json"):z.write(f,f.relative_to(ROOT))
    for f in (ROOT/"scripts").glob("*pal54*"):
        if f.is_file():z.write(f,f.relative_to(ROOT))
    for f in ROOT.glob("pal54*.log"):z.write(f,f.relative_to(ROOT))
    for f in ROOT.glob("README_PAL54*"):z.write(f,f.relative_to(ROOT))
    for f in (ROOT/"tests").glob("*pal54*"): 
        if f.is_file():z.write(f,f.relative_to(ROOT))
print(dest,f"{dest.stat().st_size/2**20:.2f} MiB")
