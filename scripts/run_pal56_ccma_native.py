#!/usr/bin/env python3
"""Optional native CCMA benchmark, separate from matched GrainSet PAL56."""
from __future__ import annotations
import argparse,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT/"external/CCMA"

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("cifar100","imagenet100"),default="cifar100")
    p.add_argument("--student",choices=("dino_vit_B14","dino_vit_L14","dino_vit_g14"),default="dino_vit_g14")
    p.add_argument("--teacher",choices=("openclip_vit_B16","openclip_vit_L14","openclip_vit_g14"),default="openclip_vit_L14")
    p.add_argument("--strategy",choices=("disagreement","badge","margins","random"),default="disagreement")
    p.add_argument("--seeds",type=int,nargs="+",default=[1,10,100,1000,10000])
    p.add_argument("--iterations",type=int,default=20)
    p.add_argument("--budget-init",type=int,default=1)
    p.add_argument("--budget-step",type=int,default=1)
    args=p.parse_args()
    if min(args.iterations,args.budget_init,args.budget_step)<=0:p.error("budgets and iterations must be positive")
    if len(set(args.seeds))!=len(args.seeds):p.error("duplicate seeds")
    if sys.version_info<(3,10):raise RuntimeError("Use separate upstream Python >=3.10 environment")
    os.chdir(REPO);sys.path.insert(0,str(REPO))
    import numpy as np
    import h5py
    from dotenv import dotenv_values
    from hydra import initialize_config_dir,compose
    from ALFM.src.run.al_train import al_train
    env=dotenv_values(REPO/".env")
    for key in ("FEATURE_CACHE_DIR","LOG_DIR"):
        if not env.get(key):raise RuntimeError(f"Set {key} in {REPO/'.env'}")
    features=Path(env["FEATURE_CACHE_DIR"]).expanduser().resolve()
    log_dir=Path(env["LOG_DIR"]).expanduser().resolve()
    os.environ["FEATURE_CACHE_DIR"]=str(features)
    file=features/args.dataset/(args.student+".hdf")
    with h5py.File(file,"r") as f:
        for key in ("train/features","train/labels","test/features","test/labels"):
            if key not in f:raise RuntimeError(f"Missing {key} in {file}")
        student_labels=np.asarray(f["train/labels"]).reshape(-1)
        if len(student_labels)!=f["train/features"].shape[0]:raise RuntimeError("student feature/label misalignment")
    if args.strategy=="disagreement":
        teacherfile=features/args.dataset/(args.teacher+".hdf")
        with h5py.File(teacherfile,"r") as f:
            for key in ("train/features","train/labels","text/features"):
                if key not in f:raise RuntimeError(f"Missing {key} in {teacherfile}; do not run without teacher")
            if f["train/features"].shape[0]!=len(student_labels) or not np.array_equal(np.asarray(f["train/labels"]).reshape(-1),student_labels):
                raise RuntimeError("Teacher/student example order or labels do not align")
            if f["text/features"].shape[0]!=100:raise RuntimeError("Expected 100 text prototypes")
            if f["train/features"].shape[-1]!=f["text/features"].shape[-1]:raise RuntimeError("Teacher feature dimensions mismatch")
    for seed in args.seeds:
        overrides=[f"dataset={args.dataset}",f"model={args.student}",f"query_strategy={args.strategy}",
                   "init_strategy=random_init",f"seed={seed}",f"iterations.n={args.iterations}",
                   f"budget.init={args.budget_init}",f"budget.step={args.budget_step}","ssl.enable=false"]
        if args.strategy=="disagreement":overrides += [f"query_strategy.params.teacher_model_name={args.teacher}"]
        with initialize_config_dir(config_dir=str(REPO/"ALFM/conf"),version_base="1.1"):
            cfg=compose(config_name="al_train",overrides=overrides)
        print("[NATIVE CCMA]",args.dataset,args.student,args.teacher,args.strategy,seed,flush=True)
        # Direct call avoids upstream CLI swallowing exceptions.
        al_train(str(file),str(log_dir),cfg)
        print("[NATIVE DONE]",seed,flush=True)
if __name__=="__main__":main()
