#!/usr/bin/env python3
"""Small analysis archive; no checkpoints, embeddings, datasets, or W&B internals."""
import argparse,zipfile,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
ap=argparse.ArgumentParser();ap.add_argument("--reference",choices=("reuse","rerun","fresh"),default="reuse");args=ap.parse_args()
out=ROOT/"runs"/("pal53_extra_"+args.reference)
ref=ROOT/"runs"/{"reuse":"pal52_final_reuse","rerun":"pal52_final","fresh":"pal52_final_fresh"}[args.reference]
if not out.is_dir():raise SystemExit("PAL53 results missing")
dest=ROOT/f"PAL53_ANALYSIS_{datetime.datetime.now():%Y%m%d_%H%M%S}.zip"
with zipfile.ZipFile(dest,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for f in out.rglob("*"):
        if f.is_file() and f.suffix in (".csv",".json",".log") and "wandb" not in f.relative_to(out).parts:z.write(f,f.relative_to(ROOT))
    for f in ref.iterdir():
        if f.is_file() and f.suffix in (".csv",".json"):z.write(f,f.relative_to(ROOT))
    for f in (ROOT/"scripts").glob("*pal53*"):
        if f.is_file():z.write(f,f.relative_to(ROOT))
    for f in ROOT.glob("pal53*.log"):z.write(f,f.relative_to(ROOT))
    for f in ROOT.glob("README_PAL53*"):z.write(f,f.relative_to(ROOT))
print(dest, f"{dest.stat().st_size/2**20:.2f} MiB")
