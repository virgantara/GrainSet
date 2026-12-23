#!/usr/bin/env python3
"""Archive analysis evidence, including validation predictions; opt in to large state/checkpoints."""
import argparse,datetime,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"runs/pal56_ccma_reuse"
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--include-state",action="store_true",help="Include large CCMA feature replay NPZ")
    p.add_argument("--include-checkpoints",action="store_true",help="Include new best.pt (not optimizer checkpoints)")
    args=p.parse_args()
    if not OUT.is_dir():raise SystemExit("PAL56 results missing")
    dest=ROOT/f"PAL56_ANALYSIS_{datetime.datetime.now():%Y%m%d_%H%M%S_%f}.zip"
    sources=[]
    for f in OUT.rglob("*"):
        if not f.is_file() or "wandb" in f.relative_to(OUT).parts:continue
        if (f.suffix in (".csv",".json",".log") and f.name!="labeled_samples.csv") or f.name=="val_predictions.npz":
            sources.append(f)
        elif args.include_state and f.name=="ccma_state.npz":sources.append(f)
        elif args.include_checkpoints and f.name=="best.pt":sources.append(f)
    # Prior results are read-only; include comparison summaries/provenance.
    for name in ("pal52_final_reuse","pal53_extra_reuse","pal54_joint_reuse","pal55_conditional_reuse"):
        for f in (ROOT/"runs"/name).glob("*"):
            if f.is_file() and f.suffix in (".csv",".json"):sources.append(f)
    # Include shared prefix validation prediction evidence as available.
    for seed in (45,46,47,48,49):
        shared=ROOT/"runs/pal50_final"/f"seed_{seed}"/"shared"
        for sub in ("morph_only_margin_5pct/target_rgb","morph_only_fusion_selector_5pct"):
            for f in (shared/sub).glob("*"):
                if f.name in ("val_predictions.npz","val_metrics.json","val_confusion.csv","result.json","selection.json"):
                    sources.append(f)
                elif args.include_checkpoints and f.name=="best.pt":sources.append(f)
    for folder in ("scripts","tests"):
        sources.extend(f for f in (ROOT/folder).glob("*pal56*") if f.is_file())
    sources.extend(f for f in ROOT.glob("README_PAL56*") if f.is_file())
    sources.extend(f for f in ROOT.glob("pal56*.log") if f.is_file())
    upstream=ROOT/"external/CCMA/ALFM/src/query_strategies/disagreement.py"
    if upstream.is_file():sources.append(upstream)
    if (ROOT/"external/CCMA/LICENSE").is_file():sources.append(ROOT/"external/CCMA/LICENSE")
    with zipfile.ZipFile(dest,"w",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for f in dict.fromkeys(sources):z.write(f,f.relative_to(ROOT))
    print(dest,f"{dest.stat().st_size/2**20:.2f} MiB")
if __name__=="__main__":main()
