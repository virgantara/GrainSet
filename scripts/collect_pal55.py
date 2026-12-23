#!/usr/bin/env python3
"""Collect lightweight analysis evidence only; full replay needs workstation NPZ/checkpoints."""
from pathlib import Path
import datetime,zipfile
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/"runs/pal55_conditional_reuse"
if not out.is_dir():raise SystemExit("PAL55 results missing")
dest=ROOT/f"PAL55_ANALYSIS_{datetime.datetime.now():%Y%m%d_%H%M%S}.zip"
with zipfile.ZipFile(dest,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for f in out.rglob("*"):
        if f.is_file() and f.suffix in (".csv",".json",".log") and "wandb" not in f.relative_to(out).parts and f.name!="labeled_samples.csv":
            z.write(f,f.relative_to(ROOT))
    for name in ("pal52_final_reuse","pal53_extra_reuse","pal54_joint_reuse"):
        for f in (ROOT/"runs"/name).glob("*"):
            if f.is_file() and f.suffix in (".csv",".json"):z.write(f,f.relative_to(ROOT))
    for folder in ("scripts","tests"):
        for f in (ROOT/folder).glob("*pal55*"):
            if f.is_file():z.write(f,f.relative_to(ROOT))
    for pat in ("README_PAL55*","pal55*.log"):
        for f in ROOT.glob(pat):
            if f.is_file():z.write(f,f.relative_to(ROOT))
print(dest,f"{dest.stat().st_size/2**20:.2f} MiB")
