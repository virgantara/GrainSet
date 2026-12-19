#!/usr/bin/env python3
"""PAL53: supplemental BADGE and Core-Set under frozen PAL52 protocol."""
from __future__ import annotations
import argparse,fcntl,json,subprocess,sys,time,traceback,tempfile,shutil
from pathlib import Path
import numpy as np
import torch
import run_pal50_final as p
import run_pal52 as ref
import pal52_protocol as plan
from pal52_wandb import Tracker
import pal53_upstream as up
a=p.a;ROOT=p.ROOT;require,read,sha=p.require,p.read,p.sha
METHODS=("BADGE","CoreSet");BUDGETS=plan.BUDGETS
def paths(reference):
    cohort="fresh" if reference=="fresh" else "pal50"
    source=plan.output_dir(cohort,reference=="reuse")
    return source,ROOT/"runs"/("pal53_extra_"+reference),list(plan.COHORTS[cohort])
def load(reference,dry,allow_locked=False):
    source,out,seeds=paths(reference)
    proto,base,data,old,device=p.setup(dry)
    refctx=read(source/"provenance.json")
    expected=ref.freeze(proto,base,"fresh" if reference=="fresh" else "pal50",reference=="reuse")
    require(refctx==expected,"PAL52 provenance mismatch")
    sources=up.read_lock()
    require(not (out/"evaluation_lock.json").exists() or dry or allow_locked,"PAL53 already test-locked; no more training")
    ctx=dict(base,version="pal53_extra_baselines_v1",reference=reference,reference_path=str(source),
             reference_provenance_sha256=sha(source/"provenance.json"),planned_seeds=seeds,planned_methods=list(METHODS),
             planned_budgets=list(BUDGETS),candidate=plan.CANDIDATE,pal53_upstream=sources,
             pal53_code_sha256={n:sha(Path(__file__).with_name(n)) for n in ("run_pal53.py","pal53_upstream.py","evaluate_pal53.py","report_pal53.py")})
    if (out/"provenance.json").exists():require(read(out/"provenance.json")==ctx,"PAL53 provenance changed")
    return source,out,seeds,proto,ctx,data,old,device
def warmup(source,reference,seed,initial,proto,ctx):
    root=ROOT/"runs/pal50_final" if reference=="reuse" else source
    parent=root/f"seed_{seed}"/"shared/warmup/rgb"
    binding=a.parent_binding(parent);r=read(parent/"result.json");cfg=r["config"]
    require(read(parent/"selection.json")["labeled_indices"]==initial,"Warmup initial indices mismatch")
    require(cfg["single_pct"]==2 and cfg["pal48_variant"]=="rgb" and cfg["training_seed"]==seed and cfg["patience"]==50,"Invalid warmup")
    for name,value in proto.items():
        if name!="patience":require(cfg.get(name)==value,f"Warmup protocol mismatch: {name}")
    base=read(root/"provenance.json")
    require(cfg["context"]==dict(base,role="warmup") and cfg["binding"]=={"kind":"shared_random_initial"},"Warmup lineage mismatch")
    for name in ("runner_sha256","lock_sha256","manifest_sha256","cache_sha256","runtime"):require(base[name]==ctx[name],"Warmup source drift")
    return parent,r,binding
@torch.no_grad()
def features(parent,manifest,ids,proto,device):
    a.reset_peak(device);t=time.perf_counter()
    model=a.p47.make_model(a.al,"rgb",proto["backend"],False).to(device)
    a.al.load_weights(model,parent/"best.pt",device);model.eval();a.sync(device);load=time.perf_counter()-t
    _,tf=a.al.make_transforms(proto["image_size"])
    ds=a.al.UnlabeledDataset(manifest.paths,ids,tf,None)
    loader=a.al.make_loader(ds,proto["pool_batch_size"],0,device=device)
    hh=[];zz=[];seen=[];t=time.perf_counter()
    for x,i in loader:
        with torch.autocast(device_type="cuda",enabled=str(device).startswith("cuda")):
            z,h=a.forward_model(model,a.move_inputs(x,device),True)
        hh.append(h.float().cpu().numpy());zz.append(z.float().cpu().numpy());seen.extend(i.tolist())
    a.sync(device); elapsed=time.perf_counter()-t;alloc,reserved=a.peak(device)
    del model;torch.cuda.empty_cache()
    h=np.concatenate(hh);z=np.concatenate(zz)
    require(np.array_equal(seen,ids) and h.ndim==2 and z.shape==(len(ids),8) and np.isfinite(h).all() and np.isfinite(z).all(),"Invalid RGB feature extraction")
    return h,z,dict(model_load_seconds=load,inference_seconds=elapsed,pool_model_peak_allocated_bytes=alloc,pool_model_peak_reserved_bytes=reserved)
def acquire(path,parent,prev,initial,budget,seed,method,proto,ctx,data,device,timeout):
    path.mkdir(parents=True,exist_ok=True);manifest=data["rgb"][0];n=len(manifest)
    pool=a.al.complement(n,prev);k=round(n*budget/100)-len(prev)
    ids=np.arange(n,dtype=np.int64) if method=="CoreSet" else pool
    # BADGE's worker receives only unlabeled rows (empty labeled positions); Core-Set gets all rows and known labeled IDs.
    labeled=np.asarray(prev if method=="CoreSet" else [],dtype=np.int64)
    meta=dict(seed=seed,budget=budget,method=method,acquisition_model="rgb",context=ctx,protocol=proto,parent=a.parent_binding(parent))
    require(read(parent/"selection.json")["labeled_indices"]==prev,"Parent labels differ")
    file=path/"acquisition.json";receipt=path/"acquisition_digest.json";npz=path/"pool_features.npz"
    if file.exists():
        q=read(file);require(read(receipt)["sha256"]==sha(file),"Acquisition changed")
        require(q["metadata"]==meta and q["initial_indices"]==initial and q["previous_labeled_count"]==len(prev),"Acquisition config drift")
        a.cr.verify_hash(npz,q["artifact_sha256"]["pool_features.npz"])
        print("[SKIP QUERY]",path,flush=True)
    else:
        require(not (path/"target_rgb").exists(),"Orphan target")
        t=time.perf_counter()
        h,z,d=features(parent,manifest,ids,proto,device)
        a.save_npz(npz,indices=ids,features=h,logits=z,labeled=labeled)
        del h,z
        with tempfile.TemporaryDirectory(prefix="pal53_") as tmp:
            dest=Path(tmp)/"selected.json"
            subprocess.run([sys.executable,str(Path(up.__file__)),"--input",str(npz),"--output",str(dest),"--method",method,
                            "--count",str(k),"--seed",str(seed+10007*budget)],check=True,stdin=subprocess.DEVNULL,timeout=timeout)
            result=read(dest)
        chosen=result["queried_indices"];d.update(result["diagnostics"]);d["total_acquisition_seconds"]=time.perf_counter()-t
        q=dict(metadata=meta,initial_indices=initial,previous_labeled_count=len(prev),queried_indices=chosen,
               labeled_indices=prev+chosen,acquisition_executed=True,diagnostics=d,artifact_sha256={"pool_features.npz":sha(npz)})
        require(len(chosen)==len(set(chosen))==k and set(chosen)<=set(pool.tolist()),"Invalid acquisition")
        a.al.atomic_json(q,file);a.al.atomic_json(dict(sha256=sha(file)),receipt)
    chosen=q["queried_indices"]
    require(q["acquisition_executed"] is True and q["labeled_indices"]==prev+chosen and len(chosen)==len(set(chosen))==k and set(chosen)<=set(pool.tolist()),"Invalid nested selection")
    if (path/"failure.json").exists():(path/"failure.json").unlink()
    return q
def trajectory(out,seed,method,initial,parent,warm,bs,proto,ctx,data,device,logger,timeout):
    rr=[];prev=initial;root=out/f"seed_{seed}";branch=root/method;cc=dict(ctx,case=method)
    completion=branch/"completion.json"
    if completion.exists():
        old=read(completion)["requested_budgets"];require(old==list(BUDGETS[:len(old)]),"Invalid prior completion")
        if len(old)>len(bs):bs=old
    for budget in bs:
        path=branch/f"single_{budget}pct"
        print("[PAL53]",seed,method,budget,flush=True)
        try:
            q=acquire(path,parent,prev,initial,budget,seed,method,proto,cc,data,device,timeout)
            target=path/"target_rgb";r=p.train(target,"rgb",q["labeled_indices"],seed,budget,proto,cc,{"acquisition_sha256":sha(path/"acquisition.json")},data,device)
        except Exception as exc:
            path.mkdir(parents=True,exist_ok=True);a.al.atomic_json(dict(seed=seed,method=method,budget=budget,error=str(exc),traceback=traceback.format_exc(),status="failed_no_fallback"),path/"failure.json");raise
        row=p.row(seed,method,budget,target,r,q,warm["metrics"]["training_seconds"] if budget==5 else 0.,0.,warm["metrics"]["timing_partial"] if budget==5 else False)
        rr.append(dict(row,origin="pal53_new"));ref.save_curve(root,method,seed,rr,bs,origin="pal53_new");p.summarize(out);logger.log(row)
        prev=q["labeled_indices"];parent=target
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference",choices=("reuse","rerun","fresh"),default="reuse")
    ap.add_argument("--methods",nargs="+",choices=METHODS,default=list(METHODS));ap.add_argument("--seeds",nargs="+",type=int)
    ap.add_argument("--max-budget",type=int,choices=(10,40),default=40)
    mode=ap.add_mutually_exclusive_group();mode.add_argument("--dry-run",action="store_true");mode.add_argument("--preflight",action="store_true")
    ap.add_argument("--selector-timeout",type=int,default=14400)
    ap.add_argument("--wandb-mode",choices=("disabled","offline","online"),default="disabled");ap.add_argument("--wandb-project",default="GrainSet-PAL53");ap.add_argument("--wandb-entity")
    args=ap.parse_args()
    source,out,planned,proto,ctx,data,_,device=load(args.reference,args.dry_run)
    seeds=args.seeds or planned;bs=[x for x in BUDGETS if x<=args.max_budget]
    require(len(set(seeds))==len(seeds) and set(seeds)<=set(planned),"Invalid seed cohort")
    require(len(set(args.methods))==len(args.methods) and args.selector_timeout>0,"Duplicate methods or invalid timeout")
    if args.wandb_mode!="disabled":import wandb
    n=len(data["rgb"][0]);warms={}
    for seed in seeds:
        initial=a.base.initial_ids(n,seed);parent,w,binding=warmup(source,args.reference,seed,initial,proto,ctx)
        warms[seed]=(initial,parent,w,binding)
        print("[WARMUP PASS]",seed,parent,binding["checkpoint_sha256"],flush=True)
    print("[PLAN]",str(out),"methods",args.methods,"seeds",seeds,"budgets",bs,"stages",len(args.methods)*len(seeds)*len(bs),flush=True)
    previous=round(n*.02)
    for budget in bs:
        target=round(n*budget/100);print("[BUDGET]",budget,"total",target,"query",target-previous,flush=True);previous=target
    if args.dry_run:print("[PASS] Dry run: no training or result writes");return
    if args.preflight:
        subprocess.run([sys.executable,str(Path(up.__file__))],check=True,stdin=subprocess.DEVNULL,timeout=300)
        first=warms[seeds[0]];h,z,d=features(first[1],data["rgb"][0],np.arange(32),proto,device)
        print("[PASS] Actual GPU warmup inference",h.shape,z.shape,d,flush=True)
        with tempfile.TemporaryDirectory(prefix="pal53_preflight_") as temp:
            for method in args.methods:
                f=Path(temp)/"mini.npz";dest=Path(temp)/"query.json";ids=np.arange(32,dtype=np.int64)
                np.savez(f,indices=ids,features=h,logits=z,labeled=ids[:4])
                subprocess.run([sys.executable,str(Path(up.__file__)),"--input",str(f),"--output",str(dest),"--method",method,"--count","4","--seed","45"],check=True,stdin=subprocess.DEVNULL,timeout=300)
                print("[PASS] Real RGB features -> upstream",method,read(dest)["queried_indices"],flush=True)
        print("[DISK] Free GiB",round(shutil.disk_usage(ROOT).free/2**30,1),"; budget 40-60 GiB recommended")
        print("[PASS] Preflight: no training or result writes");return
    out.mkdir(parents=True,exist_ok=True)
    with (out/".run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);ref.prepare(out,ctx)
        require(not (out/"evaluation_lock.json").exists(),"Already test-locked")
        for seed in seeds:
            initial,parent,w,binding=warms[seed]
            root=out/f"seed_{seed}";root.mkdir(exist_ok=True);f=root/"warmup_receipt.json"
            record=dict(binding=binding,initial_indices=initial)
            if f.exists():require(read(f)==record,"Warmup changed")
            else:a.al.atomic_json(record,f)
            for method in args.methods:
                log=Tracker(args.wandb_mode,args.wandb_project,args.wandb_entity,args.reference,out,seed,method,sha(out/"provenance.json"))
                try:trajectory(out,seed,method,initial,parent,w,bs,proto,ctx,data,device,log,args.selector_timeout)
                finally:log.finish()
    print("[DONE] PAL53 validation")
if __name__=="__main__":main()
