#!/usr/bin/env python3
"""PAL55 RGB-only matched-prefix BADGE static vs conditional task-Fisher."""
from __future__ import annotations
import argparse,csv,fcntl,hashlib,io,json,shutil,time,traceback
from pathlib import Path
import numpy as np
import run_pal54 as old
import pal55_conditional as j

p,a,b,ref=old.p,old.a,old.b,old.ref
ROOT=old.ROOT; OUT=ROOT/"runs/pal55_conditional_reuse"
METHODS=j.METHODS; SEEDS=j.SEEDS; BUDGETS=j.BUDGETS
require,read,sha=old.require,old.read,old.sha
STATUS="validation_development_post_PAL54"

class Tracker(old.Tracker):
    def log(self,row):
        if self.run is None:return
        n=int(row["label_pct"])
        if n in self.sent or n<=self.last:return
        v={"budget_pct":n}
        for k,x in row.items():
            group=("val/" + k[4:] if k.startswith("val_") else
                   "cost/"+k if k in ("training_seconds","warmup_seconds","aux_training_seconds","total_acquisition_seconds","selector_wall_seconds") else
                   "acquisition/"+k if k in ("query_count","labeled_count","lambda_fisher","fisher_updates","proxy_variance_reduction_fraction","mean_selected_factor") else None)
            if group:
                try:v[group]=float(x)
                except (ValueError,TypeError):pass
        try:
            self.run.log(v);self.run.summary["last_budget_logged"]=n
            self.sent.add(n);self.last=n
        except Exception as e:print("[WARN] W&B logging:",e,flush=True)

def load(dry=False,allow_locked=False):
    proto,base,src,oldctx,data,test,device=old.load(dry=dry,allow_locked=True)
    require(read(old.OUT/"provenance.json")==oldctx,"PAL54 provenance drift")
    code={n:sha(Path(__file__).with_name(n)) for n in
          ("run_pal55.py","pal55_conditional.py","evaluate_pal55.py","report_pal55.py","audit_proxy_pal55.py")}
    deps={n:sha(Path(mod.__file__)) for n,mod in (("run_pal54",old),("pal54_joint",old.j),
          ("run_pal50_final",p),("run_pal52",ref),("quantification",b))}
    ctx=dict(base,version=j.VERSION,planned_seeds=list(SEEDS),planned_methods=list(METHODS),
             planned_budgets=list(BUDGETS),source=str(old.SOURCE),
             pal52_sha256=sha(old.SOURCE/"provenance.json"),
             pal53_sha256=sha(old.PAL53/"provenance.json"),
             pal54_sha256=sha(old.OUT/"provenance.json"),code_sha256=code,dependency_sha256=deps,
             candidate=j.CANDIDATE,prefix="PAL50/PAL52 morphology-margin 5%",
             acquisition_model="rgb",target_model="rgb",lambda_fisher=j.WEIGHT,
             normalization="round_initial_max_clip",rebase_interval=j.REBASE,
             first_center="original_BADGE_max_norm",classification_gradient="PAL54_factorized_alpha_zero",
             fisher_state="expected_rank_one_per_selected_candidate",quota=0,
             proxy_head="PAL48B_binary_impurity",test_evaluation=False,confirmatory=False)
    if (OUT/"provenance.json").exists():
        require(read(OUT/"provenance.json")==ctx,"PAL55 provenance drift; do not overwrite")
    require(not (OUT/"evaluation_lock.json").exists() or dry or allow_locked,"PAL55 evaluation locked")
    return proto,base,src,ctx,data,test,device

def prefix(seed,proto,src,ctx,data):
    initial,row,path,selector,record=old.prefix(seed,proto,src,ctx,data)
    return initial,row,path,record

def query(method,budget,seed,pool,h,logits,state,k,device):
    weight,conditional=j.policy(method)
    got,diag=j.select(pool,h,logits,k,seed+10007*budget,state if weight else None,
                      weight,conditional,device,ridge=b.PARAMS["ridge"])
    return got.tolist(),diag

def metadata(parent,method,budget,seed,proto,ctx):
    weight,conditional=j.policy(method)
    return dict(seed=seed,budget=budget,method=method,acquisition_model="rgb",
                context=dict(ctx,case=method),protocol=proto,parent=a.parent_binding(parent),
                params=dict(b.PARAMS,rho=0.),lambda_fisher=weight,conditional=conditional,
                quota_count=0,alpha=0.)

def verify_query(path,parent,prev,initial,budget,seed,method,proto,ctx,data,device,deep=False):
    f=path/"acquisition.json";q=read(f);art=path/"conditional_state.npz"
    require(read(path/"acquisition_digest.json")["sha256"]==sha(f),"query digest drift")
    require(q["metadata"]==metadata(parent,method,budget,seed,proto,ctx),"query metadata drift")
    require(read(parent/"selection.json")["labeled_indices"]==prev,"selector labels drift")
    a.cr.verify_hash(art,q["artifact_sha256"][art.name])
    n=len(data["rgb"][0]);pool=a.al.complement(n,prev);k=round(n*budget/100)-len(prev)
    got=q["queried_indices"]
    require(q["initial_indices"]==initial and q["previous_labeled_count"]==len(prev)
            and q["acquisition_executed"] is True and len(got)==len(set(got))==k
            and set(got)<=set(pool.tolist()) and q["labeled_indices"]==prev+got
            and q["classification_indices"]==got and q["quantification_indices"]==[],
            "invalid selection lineage")
    if deep:
        with np.load(art,allow_pickle=False) as fz:
            require(np.array_equal(fz["pool_indices"],pool) and np.array_equal(fz["previous_indices"],prev),
                    "stored feature index drift")
            state={s:fz[s] for s in fz.files if s not in ("pool_indices","previous_indices","features","logits")}
            replay,_=query(method,budget,seed,pool,fz["features"],fz["logits"],state,k,device)
            require(replay==got,"conditional selection replay differs")
    return q

def acquire(path,parent,prev,initial,budget,seed,method,proto,ctx,data,device):
    f=path/"acquisition.json";art=path/"conditional_state.npz"
    if f.exists():
        # Never trust an orphan acquisition without its checksum receipt.
        if not (path/"acquisition_digest.json").exists():
            # Do not authorize an unverified query: fail closed, operator audit needed.
            raise RuntimeError("orphan acquisition.json: inspect exact evidence before restoring digest")
        return verify_query(path,parent,prev,initial,budget,seed,method,proto,ctx,data,device)
    require(not (path/"target_rgb").exists(),"orphan target without acquisition")
    manifest=data["rgb"][0]; pool=a.al.complement(len(manifest),prev)
    k=round(len(manifest)*budget/100)-len(prev)
    meta=metadata(parent,method,budget,seed,proto,ctx)
    require(read(parent/"selection.json")["labeled_indices"]==prev,"selector labels differ")
    path.mkdir(parents=True,exist_ok=True)
    t=time.perf_counter()
    h,z,state,d=old.extract(parent,"rgb",manifest,pool,prev,proto,device,bool(meta["lambda_fisher"]),seed,budget)
    start=time.perf_counter();selected,diag=query(method,budget,seed,pool,h,z,state,k,device)
    d.update(diag,selector_wall_seconds=time.perf_counter()-start,
             classification_count=k,quantification_count=0)
    d["total_acquisition_seconds"]=time.perf_counter()-t
    # Same prefix, same RGB parent, same D² RNG: report control replay relative
    # to PAL54, without affecting choice or acquisition timing.
    if method==METHODS[0] and budget==10:
        previous=old.OUT/f"seed_{seed}"/"Morph-RGB-BADGE"/"single_10pct"/"acquisition.json"
        if previous.exists():
            legacy=read(previous)
            require(legacy["metadata"]["parent"]==meta["parent"],"PAL54 baseline parent mismatch")
            other=legacy["queried_indices"]
            d.update(pal54_control_exact_order=selected==other,
                     pal54_control_overlap=len(set(selected)&set(other)),
                     pal54_control_expected_count=len(other))
            if selected!=other:print("[WARN] PAL54 control differs; check numerical/inference reproducibility",flush=True)
    a.save_npz(art,pool_indices=pool,previous_indices=np.asarray(prev),features=h,logits=z,**state)
    q=dict(metadata=meta,initial_indices=initial,previous_labeled_count=len(prev),
           acquisition_executed=True,queried_indices=selected,labeled_indices=prev+selected,
           classification_indices=selected,quantification_indices=[],diagnostics=d,
           artifact_sha256={art.name:sha(art)})
    a.al.atomic_json(q,f)
    a.al.atomic_json(dict(sha256=sha(f)),path/"acquisition_digest.json")
    return verify_query(path,parent,prev,initial,budget,seed,method,proto,ctx,data,device)

def first_row(row,method):
    return dict(row,method=method,origin="pal50_reused",prefix_shared="true",
                lambda_fisher=0.,fisher_updates=0,alpha_selected=0.,rho_selected=0.,
                actual_quantification_fraction=0.,evaluation_status=STATUS)

def output_row(seed,method,budget,target,result,q):
    d=q["diagnostics"]
    return dict(p.row(seed,method,budget,target,result,q,0.,0.,False),
                origin="pal55_new",prefix_shared="false",lambda_fisher=q["metadata"]["lambda_fisher"],
                alpha_selected=0.,rho_selected=0.,actual_quantification_fraction=0.,
                selector_wall_seconds=d["selector_wall_seconds"],fisher_updates=d["fisher_updates"],
                proxy_variance_reduction_fraction=d.get("proxy_variance_reduction_fraction",""),
                mean_selected_factor=d.get("mean_selected_factor",1.),evaluation_status=STATUS)

def check_target(target,q,seed,method,budget,proto,ctx):
    r=read(target/"result.json");cfg=r["config"]
    require(cfg["context"]==dict(ctx,case=method) and cfg["pal48_variant"]=="rgb" and
            cfg["training_seed"]==seed and cfg["single_pct"]==budget and
            all(cfg.get(k)==v for k,v in proto.items()) and
            cfg["binding"]=={"acquisition_sha256":sha(target.parent/"acquisition.json")},
            "target configuration or acquisition binding drift")
    sel=read(target/"selection.json")
    require(sel["labeled_indices"]==q["labeled_indices"] and sel["config"]==cfg and int(sel["seed"])==seed,
            "target labels or selection config drift")
    return r,a.parent_binding(target)

def csv_write(path,rows):
    # Dict union for heterogeneous legacy-prefix/new-stage rows.
    fields=list(dict.fromkeys(k for row in rows for k in row))
    s=io.StringIO(newline="")
    w=csv.DictWriter(s,fieldnames=fields);w.writeheader();w.writerows(rows)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(s.getvalue());tmp.replace(path)

def plain(x):
    if isinstance(x,Path):return str(x)
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [plain(v) for v in x]
    return x

def stage_receipt(path,seed,method,budget,proto,ctx,q):
    target=path/"target_rgb";r,binding=check_target(target,q,seed,method,budget,proto,ctx)
    return plain(dict(version=j.VERSION,seed=seed,method=method,budget=budget,
                acquisition_sha256=sha(path/"acquisition.json"),target=binding,
                result_sha256=sha(target/"result.json"),
                row=output_row(seed,method,budget,target,r,q)))

def receipts(branch):
    return [b for b in BUDGETS[1:] if (branch/f"single_{b}pct"/"stage_receipt.json").exists()]

def rebuild(branch,rows,seed,method):
    branch.mkdir(parents=True,exist_ok=True)
    csv_write(branch/"curve.csv",rows)
    a.al.atomic_json(dict(version=j.VERSION,seed=seed,method=method,
        completed_budgets=[int(x["label_pct"]) for x in rows],
        status="complete" if len(rows)==len(BUDGETS) else "partial",
        curve_sha256=sha(branch/"curve.csv")),branch/"completion.json")

def verify_branch(seed,method,info,proto,ctx,data,device,deep=False,full=False):
    initial,row,oldpath,record=info
    root=OUT/f"seed_{seed}";branch=root/method
    require(read(root/"prefix_receipt.json")==record,"prefix receipt drift")
    expected=receipts(branch)
    require(expected==list(BUDGETS[1:1+len(expected)]) and expected,"missing/noncontiguous stages")
    require(not full or expected==list(BUDGETS[1:]),"incomplete full branch")
    rows=[first_row(row,method)]
    prev=read(oldpath/"acquisition.json")["labeled_indices"]
    for budget in expected:
        path=branch/f"single_{budget}pct";parent=oldpath/"target_rgb"
        q=verify_query(path,parent,prev,initial,budget,seed,method,proto,ctx,data,device,deep)
        fresh=stage_receipt(path,seed,method,budget,proto,ctx,q)
        require(read(path/"stage_receipt.json")==fresh,"stage receipt drift")
        rows.append(fresh["row"]);prev=q["labeled_indices"];oldpath=path
    completion=read(branch/"completion.json")
    require(completion["completed_budgets"]==[int(x["label_pct"]) for x in rows] and
            completion["curve_sha256"]==sha(branch/"curve.csv"),"derived curve drift")
    with (branch/"curve.csv").open(newline="") as fl:
        saved=list(csv.DictReader(fl))
    fields=list(dict.fromkeys(k for row in rows for k in row))
    serialized=[{k:"" if row.get(k) is None else str(row.get(k,"")) for k in fields} for row in rows]
    require(saved==serialized,"curve content differs from verified stage receipts")
    return rows

def trajectory(seed,method,info,bs,proto,ctx,data,device,log):
    initial,row,oldpath,record=info
    root=OUT/f"seed_{seed}";root.mkdir(parents=True,exist_ok=True);branch=root/method
    pr=root/"prefix_receipt.json"
    if pr.exists():require(read(pr)==record,"prefix receipt drift")
    else:a.al.atomic_json(record,pr)
    completed=receipts(branch)
    require(completed==list(BUDGETS[1:1+len(completed)]),"noncontiguous stage receipts")
    if completed and completed[-1]>bs[-1]:bs=[x for x in BUDGETS if x<=completed[-1]]
    rows=[first_row(row,method)];prev=read(oldpath/"acquisition.json")["labeled_indices"]
    log.log(rows[0])
    for budget in bs[1:]:
        path=branch/f"single_{budget}pct";parent=oldpath/"target_rgb"
        stamp=path/"stage_receipt.json"
        print("[PAL55]",seed,method,budget,flush=True)
        try:
            q=acquire(path,parent,prev,initial,budget,seed,method,proto,ctx,data,device)
            if not stamp.exists():
                p.train(path/"target_rgb","rgb",q["labeled_indices"],seed,budget,proto,dict(ctx,case=method),
                        {"acquisition_sha256":sha(path/"acquisition.json")},data,device)
            fresh=stage_receipt(path,seed,method,budget,proto,ctx,q)
            if stamp.exists():require(read(stamp)==fresh,"completed stage receipt drift")
            else:a.al.atomic_json(fresh,stamp)
        except Exception as e:
            path.mkdir(parents=True,exist_ok=True)
            a.al.atomic_json(dict(status="failed_no_fallback",error=str(e),traceback=traceback.format_exc()),path/"failure.json")
            raise
        if (path/"failure.json").exists():(path/"failure.json").unlink()
        rows.append(fresh["row"]);rebuild(branch,rows,seed,method)
        log.log(rows[-1]);prev=q["labeled_indices"];oldpath=path

def summarize():
    rows=[]
    for s in SEEDS:
        for m in METHODS:
            f=OUT/f"seed_{s}"/m/"curve.csv"
            if f.exists():
                with f.open(newline="") as fl:rows.extend(csv.DictReader(fl))
    require(rows,"no PAL55 curves")
    csv_write(OUT/"summary.csv",rows)
    return rows

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds",type=int,nargs="+",default=list(SEEDS))
    ap.add_argument("--methods",nargs="+",choices=METHODS,default=list(METHODS))
    ap.add_argument("--max-budget",type=int,choices=BUDGETS[1:],default=40)
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run",action="store_true")
    mode.add_argument("--preflight",action="store_true")
    mode.add_argument("--audit",action="store_true")
    ap.add_argument("--deep-audit",action="store_true")
    ap.add_argument("--wandb-mode",choices=("disabled","offline","online"),default="disabled")
    ap.add_argument("--wandb-project",default="GrainSet-PAL55")
    ap.add_argument("--wandb-entity")
    args=ap.parse_args()
    require(len(set(args.seeds))==len(args.seeds) and set(args.seeds)<=set(SEEDS)
            and len(set(args.methods))==len(args.methods),"invalid planned cohort")
    require(not args.deep_audit or args.audit,"--deep-audit requires --audit")
    proto,base,src,ctx,data,test,device=load(args.dry_run,allow_locked=args.audit or args.preflight)
    infos={s:prefix(s,proto,src,ctx,data) for s in args.seeds}
    bs=[x for x in BUDGETS if x<=args.max_budget]
    print("[PLAN]",args.seeds,args.methods,bs,"new RGB stages",len(args.seeds)*len(args.methods)*(len(bs)-1),flush=True)
    print("[POLICY] static and conditional lambda",j.WEIGHT,"prefix 5% reused; no aux model; validation-only",flush=True)
    for s,x in infos.items():print("[PREFIX PASS]",s,x[-1]["prefix_target"]["checkpoint_sha256"],flush=True)
    if args.dry_run:return
    if args.preflight:
        s=args.seeds[0];initial,row,oldpath,_=infos[s];parent=oldpath/"target_rgb"
        prev=read(oldpath/"acquisition.json")["labeled_indices"]
        manifest=data["rgb"][0];pool=a.al.complement(len(manifest),prev)
        # Use entire pool so surrogate proxy bags satisfy actual pool sampling protocol.
        # Fit once and query 8 IDs per arm; no training and no output writes.
        h,z,state,d=old.extract(parent,"rgb",manifest,pool,prev,proto,device,True,s,10)
        for m in args.methods:
            got,diag=query(m,10,s,pool,h,z,state,8,device)
            require(len(got)==len(set(got))==8 and set(got)<=set(pool.tolist()),"invalid preflight")
            print("[PREFLIGHT PASS]",m,got,diag,flush=True)
        print("[DISK GiB]",round(shutil.disk_usage(ROOT).free/2**30,1));return
    if args.audit:
        require(read(OUT/"provenance.json")==ctx,"no matching PAL55 run")
        for s in args.seeds:
            for m in args.methods:
                rr=verify_branch(s,m,infos[s],proto,ctx,data,device,args.deep_audit)
                print("[AUDIT PASS]",s,m,[int(x["label_pct"]) for x in rr],flush=True)
        return
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/".run.lock").open("a") as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not (OUT/"evaluation_lock.json").exists(),"already test locked")
        if (OUT/"provenance.json").exists():require(read(OUT/"provenance.json")==ctx,"provenance mismatch")
        else:a.al.atomic_json(ctx,OUT/"provenance.json")
        for s in args.seeds:
            for m in args.methods:
                log=Tracker(args.wandb_mode,args.wandb_project,args.wandb_entity,"reuse",OUT,s,m,sha(OUT/"provenance.json"))
                try:
                    trajectory(s,m,infos[s],bs,proto,ctx,data,device,log)
                    summarize()
                finally:log.finish()
    print("[DONE] PAL55 validation",flush=True)

if __name__=="__main__":main()
