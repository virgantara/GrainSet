#!/usr/bin/env python3
"""Small analysis ZIP: CSV, JSON, logs and code; no weights, NPZ, dataset images or W&B secrets."""
import argparse,csv,datetime,json,zipfile
from pathlib import Path
import pal52_protocol as plan
ROOT=plan.ROOT
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cohort",choices=plan.COHORTS,default="pal50");ap.add_argument("--reuse-pal50",action="store_true")
    ap.add_argument("--output",type=Path)
    args=ap.parse_args();out=plan.output_dir(args.cohort,args.reuse_pal50)
    if not (out/"provenance.json").is_file():raise RuntimeError("Run PAL52 first")
    dest=args.output or ROOT/f"GrainSet_{out.name.upper()}_ANALYSIS_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.zip"
    paths=set()
    def add(f):
        f=f.resolve()
        if f.is_file() and ROOT.resolve() in f.parents and f.suffix in (".csv",".json",".log",".py",".sh",".md",".txt") and not any(part in ("wandb","__pycache__",".git") for part in f.parts):paths.add(f)
    for f in out.rglob("*"):add(f)
    logdir=ROOT/"logs"/("pal52_reuse" if args.reuse_pal50 else "pal52_fresh" if args.cohort=="fresh" else "pal52")
    for f in logdir.rglob("*"):add(f)
    for f in (ROOT/"scripts").glob("*pal52*"):add(f)
    for name in ("run_pal50_final.py","run_pal48b.py","run_pal48a.py","pal50_final_lock.json"):add(ROOT/"scripts"/name)
    add(ROOT/"README_PAL52.md");add(ROOT/"runs/pal51_dev/provenance.json");add(ROOT/"runs/pal51_dev/integrated.csv")
    for f in [out/"summary.csv"]:
        if not f.exists():continue
        with f.open(newline="") as h:
            for row in csv.DictReader(h):
                target=Path(row["result_path"])
                for name in ("result.json","selection.json","labeled_samples.csv","history.csv","val_confusion.csv","val_metrics.json"):add(target/name)
                acq=target.parent/"acquisition.json";add(acq);add(target.parent/"acquisition_digest.json")
                if acq.exists():
                    parent=json.loads(acq.read_text())["metadata"].get("parent")
                    if parent:
                        for name in ("result.json","selection.json","labeled_samples.csv","history.csv","val_confusion.csv","val_metrics.json"):add(Path(parent["path"])/name)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(dest,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in sorted(paths):z.write(f,f.relative_to(ROOT.resolve()))
    print("[ZIP]",dest,"files",len(paths),"MB",round(dest.stat().st_size/1024**2,2),flush=True)
if __name__=="__main__":main()
