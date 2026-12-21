#!/usr/bin/env python3
"""PAL54: four branches from the exact PAL52 morphology-margin 5% prefix."""
from __future__ import annotations
import argparse,fcntl,json,shutil,time,traceback
from pathlib import Path
import numpy as np
import torch
import run_pal50_final as p
import run_pal52 as ref
import pal54_joint as j
from pal52_wandb import Tracker

class JointTracker(Tracker):
    """Retain PAL52 tracking contract; also log joint alpha on each budget."""
    def log(self,row):
        if self.run is None: return
        budget=int(row["label_pct"])
        if budget in self.sent or budget<=self.last:return
        values={"budget_pct":budget}
        for key,value in row.items():
            group=("val/"+key[4:] if key.startswith("val_") else "cost/"+key if key in ("training_seconds","warmup_seconds","aux_training_seconds","total_acquisition_seconds") else "acquisition/"+key if key in ("query_count","quantification_count","labeled_count","rho_selected","alpha_selected","actual_quantification_fraction") else None)
            if group is not None:
                try:values[group]=float(value)
                except (ValueError,TypeError):pass
        try:
            self.run.log(values);self.run.summary["last_budget_logged"]=budget;self.sent.add(budget);self.last=budget
        except Exception as exc:print("[WARN] W&B logging:",exc,flush=True)
a,b=p.a,p.b
ROOT=p.ROOT;require,read,sha=p.require,p.read,p.sha
SOURCE=ROOT/"runs/pal52_final_reuse"
PAL53=ROOT/"runs/pal53_extra_reuse"
OUT=ROOT/"runs/pal54_joint_reuse"
METHODS=j.METHODS; BUDGETS=j.BUDGETS; SEEDS=j.SEEDS
BASE=ROOT/"runs/pal50_final"

def load(dry=False,allow_locked=False):
    proto,base,data,test,device=p.setup(dry)
    src=read(SOURCE/"provenance.json")
    require(src==ref.freeze(proto,base,"pal50",True),"PAL52 frozen context mismatch")
    extra=read(PAL53/"provenance.json")
    require(extra["reference_path"]==str(SOURCE) and extra["reference_provenance_sha256"]==sha(SOURCE/"provenance.json"),"PAL53 reference mismatch")
    for key in ("planned_seeds","planned_budgets","runtime","manifest_sha256","cache_sha256","lock_sha256"):
        require(extra[key]==src[key],"PAL53 cohort mismatch: "+key)
    code={n:sha(Path(__file__).with_name(n)) for n in ("run_pal54.py","pal54_joint.py","evaluate_pal54.py","report_pal54.py")}
    ctx=dict(base,version=j.VERSION,planned_seeds=list(SEEDS),planned_methods=list(METHODS),planned_budgets=list(BUDGETS),
             source=str(SOURCE),pal52_sha256=sha(SOURCE/"provenance.json"),pal53_sha256=sha(PAL53/"provenance.json"),
             candidate=j.CANDIDATE,decay={str(k):v for k,v in j.DECAY.items()},joint_code_sha256=code,
             inference="shared_selector_same_protocol",scale="pool_rms_norm",fisher_state="frozen_once_per_round",
             test_evaluation=False,confirmatory=False)
    if (OUT/"provenance.json").exists():require(read(OUT/"provenance.json")==ctx,"PAL54 provenance drift; do not overwrite")
    require(not (OUT/"evaluation_lock.json").exists() or dry or allow_locked,"PAL54 already evaluation locked")
    return proto,base,src,ctx,data,test,device

def prefix(seed,proto,src,ctx,data):
    n=len(data["rgb"][0]); initial=a.base.initial_ids(n,seed)
    branch=SOURCE/f"seed_{seed}"/"MQAL-Decay"
    done=ref.validate_completion(branch,seed,"MQAL-Decay")
    require(done["completed_budgets"]==list(BUDGETS),"Complete PAL52 MQAL-Decay required")
    row=next(x for x in ref.csv_read(branch/"curve.csv") if int(x["label_pct"])==5)
    ref.verify_rows([row],seed,initial,src,proto,n)
    shared=BASE/f"seed_{seed}"/"shared"
    path=shared/"morph_only_margin_5pct";target=path/"target_rgb"
    require(Path(row["result_path"]).resolve()==target.resolve(),"Unexpected shared prefix target")
    q=read(path/"acquisition.json")
    require(q["metadata"]["method"]=="margin" and q["metadata"]["acquisition_model"]=="morph_only","Wrong first acquisition")
    selector=shared/"morph_only_fusion_selector_5pct"; sel=a.parent_binding(selector)
    sr=read(selector/"result.json");cfg=sr["config"]
    require(cfg["context"]==dict(read(BASE/"provenance.json"),role="shared_fusion_selector",first="morph_only"),"Shared selector context mismatch")
    require(cfg["pal48_variant"]=="true_morph" and cfg["training_seed"]==seed and cfg["single_pct"]==5 and
        all(cfg.get(k)==v for k,v in proto.items()),"Shared selector protocol mismatch")
    require(read(selector/"selection.json")["labeled_indices"]==q["labeled_indices"] and
        cfg["binding"]==dict(parent_acquisition_sha256=sha(path/"acquisition.json"),target=a.parent_binding(target)),"Shared selector lineage mismatch")
    record=dict(initial_indices=initial,prefix_target=a.parent_binding(target),prefix_acquisition_sha256=sha(path/"acquisition.json"),
                shared_fusion_selector=sel)
    return initial,row,path,selector,record

@torch.no_grad()
def infer(parent,variant,manifest,ids,proto,device,model=None):
    _,tf=a.al.make_transforms(proto["image_size"])
    ds=a.al.UnlabeledDataset(manifest.paths,ids,tf,manifest.morphology if variant=="true_morph" else None)
    loader=a.al.make_loader(ds,proto["pool_batch_size"],0,device=device)
    hs=[];zs=[];seen=[]
    for x,i in loader:
        with torch.autocast(device_type="cuda",enabled=str(device).startswith("cuda")):
            z,h=a.forward_model(model,a.move_inputs(x,device),True)
        hs.append(h.float().cpu().numpy());zs.append(z.float().cpu().numpy());seen.extend(i.tolist())
    h,z=np.concatenate(hs),np.concatenate(zs)
    require(np.array_equal(seen,ids) and z.shape==(len(ids),8) and h.ndim==2 and np.isfinite(h).all() and np.isfinite(z).all(),"Feature inference invalid")
    return h,z

def extract(parent,variant,manifest,pool,prev,proto,device,need_q,seed,budget):
    a.reset_peak(device);t=time.perf_counter()
    model=a.p47.make_model(a.al,variant,proto["backend"],False).to(device)
    a.al.load_weights(model,parent/"best.pt",device);model.eval();a.sync(device);load_secs=time.perf_counter()-t
    t=time.perf_counter();h,z=infer(parent,variant,manifest,pool,proto,device,model);a.sync(device);pool_secs=time.perf_counter()-t
    state={};labeled_secs=0.;head_secs=0.
    if need_q:
        t=time.perf_counter()
        projection=np.random.default_rng(b.PARAMS["projection_seed"]).normal(0,1/np.sqrt(b.PARAMS["dimension"]),(h.shape[1],b.PARAMS["dimension"])).astype(np.float32)
        hu=h@projection
        hl,_=infer(parent,variant,manifest,np.asarray(prev,dtype=np.int64),proto,device,model);hl=hl@projection
        a.sync(device);labeled_secs=time.perf_counter()-t
        t=time.perf_counter()
        zl,zu,ql,qu,w,mean,scale=b.head_fit(hl,hu,np.asarray(manifest.labels)[prev],b.PARAMS)
        g,bagids,offsets=b.proxy_bags(zu,qu,b.PARAMS,seed+48000+budget)
        state=dict(z_labeled=zl,z_pool=zu,q_labeled=ql,q_pool=qu,bag_gradients=g,
                   bag_pool_positions=bagids,bag_offsets=offsets,head_weights=w,feature_mean=mean,feature_scale=scale,projection=projection)
        head_secs=time.perf_counter()-t
    alloc,reserved=a.peak(device);del model;torch.cuda.empty_cache()
    return h,z,state,dict(model_load_seconds=load_secs,inference_seconds=pool_secs,labeled_inference_seconds=labeled_secs,
                         surrogate_seconds=head_secs,pool_model_peak_allocated_bytes=alloc,pool_model_peak_reserved_bytes=reserved)

def policy(method,budget,k):
    rho=j.DECAY[budget] if method==METHODS[2] else 0.
    alpha=j.DECAY[budget] if method==j.CANDIDATE else 0.
    kq=j.quota_count(k,rho) if rho else 0
    return rho,alpha,k-kq,kq

def query(method,budget,seed,pool,h,z,state,k,device):
    rho,alpha,kc,kq=policy(method,budget,k)
    u=None;diag={}
    if alpha:
        prec=j.fisher_precision(state["z_labeled"],state["q_labeled"],b.PARAMS["ridge"])
        u=j.quant_embedding(state["z_pool"],state["q_pool"],prec,state["bag_gradients"])
        original=b.fisher_scores(state["z_pool"],state["q_pool"],prec,state["bag_gradients"])
        require(np.allclose((u*u).sum(1),original,rtol=1e-9,atol=1e-12),"Fisher embedding identity failed")
        diag["fisher_identity_max_abs_error"]=float(np.max(np.abs((u*u).sum(1)-original)))
    cls,sd=j.select(pool,h,z,kc,seed+10007*budget,u,alpha,device)
    qi=np.empty(0,dtype=np.int64)
    if kq:
        qi,_,_=b.quant_select(pool,state["z_pool"],state["q_pool"],state["z_labeled"],state["q_labeled"],
                              state["bag_gradients"],cls,kq,"fisher",dict(b.PARAMS,rho=rho))
    chosen=np.concatenate((cls,qi));diag.update(sd)
    # Proxy objective for all selected sets whenever a Fisher head was fitted.
    if state:
        zu,qu,g=state["z_pool"],state["q_pool"],state["bag_gradients"]
        prec=j.fisher_precision(state["z_labeled"],state["q_labeled"],b.PARAMS["ridge"])
        mask=np.isin(pool,chosen);after=prec+(zu[mask].T*(qu[mask]*(1-qu[mask])))@zu[mask]
        def var(p):return float(np.mean(np.einsum("ij,ij->i",g,np.linalg.solve(p,g.T).T)))
        diag.update(proxy_variance_before=var(prec),proxy_variance_after=var(after))
    return chosen.tolist(),cls.tolist(),qi.tolist(),diag

def acquire(path,parent,prev,initial,budget,seed,method,variant,proto,ctx,data,device):
    manifest=data["rgb" if variant=="rgb" else "morph"][0]
    pool=a.al.complement(len(manifest),prev);k=round(len(manifest)*budget/100)-len(prev)
    rho,alpha,kc,kq=policy(method,budget,k);need_q=bool(alpha or kq)
    meta=dict(seed=seed,budget=budget,method=method,acquisition_model=variant,context=ctx,protocol=proto,
              parent=a.parent_binding(parent),params=dict(b.PARAMS,rho=rho),alpha=alpha,quota_count=kq)
    require(read(parent/"selection.json")["labeled_indices"]==prev,"Selector labels differ")
    path.mkdir(parents=True,exist_ok=True)
    f=path/"acquisition.json";art=path/"joint_state.npz"
    if f.exists():
        q=read(f);require(q["metadata"]==meta and read(path/"acquisition_digest.json")["sha256"]==sha(f),"Query changed")
        a.cr.verify_hash(art,q["artifact_sha256"][art.name])
    else:
        require(not (path/"target_rgb").exists(),"Orphan target")
        t=time.perf_counter()
        h,z,state,d=extract(parent,variant,manifest,pool,prev,proto,device,need_q,seed,budget)
        start=time.perf_counter();selected,cls,qi,diag=query(method,budget,seed,pool,h,z,state,k,device)
        d.update(diag,selector_wall_seconds=time.perf_counter()-start,classification_count=kc,quantification_count=kq)
        d["total_acquisition_seconds"]=time.perf_counter()-t
        # Store actual features for exact replay; no unlabeled ground-truth labels.
        a.save_npz(art,pool_indices=pool,features=h,logits=z,previous_indices=np.asarray(prev),**state)
        q=dict(metadata=meta,initial_indices=initial,previous_labeled_count=len(prev),acquisition_executed=True,
               queried_indices=selected,labeled_indices=prev+selected,classification_indices=cls,quantification_indices=qi,
               diagnostics=d,artifact_sha256={art.name:sha(art)})
        a.al.atomic_json(q,f);a.al.atomic_json(dict(sha256=sha(f)),path/"acquisition_digest.json")
    chosen=q["queried_indices"]
    require(q["initial_indices"]==initial and q["previous_labeled_count"]==len(prev) and q["acquisition_executed"] is True and
            len(chosen)==len(set(chosen))==k and set(chosen)<=set(pool.tolist()) and q["labeled_indices"]==prev+chosen and
            chosen==q["classification_indices"]+q["quantification_indices"] and len(q["quantification_indices"])==kq,"Invalid selection")
    return q

def verify_branch(seed,method,rows,proto,src,ctx,data,deep=False,device="cpu"):
    initial,row,first,selector,_=prefix(seed,proto,src,ctx,data)
    require(rows and int(rows[0]["label_pct"])==5 and rows[0]["result_path"]==row["result_path"],"Wrong shared prefix")
    for key in (*a.cr.METRICS,"training_seconds","total_acquisition_seconds","warmup_seconds","aux_training_seconds","labeled_count","query_count"):
        require(float(rows[0][key])==float(row[key]),"Prefix metric changed: "+key)
    # ref.verify_rows understands PAL50-reused prefix and PAL54 newly generated context.
    ref.verify_rows(rows,seed,initial,ctx,proto,len(data["rgb"][0]))
    prev=read(first/"acquisition.json")["labeled_indices"];old=first
    for rr in rows[1:]:
        budget=int(rr["label_pct"]);target=OUT/f"seed_{seed}"/method/f"single_{budget}pct"/"target_rgb"
        require(Path(rr["result_path"])==target,"Unexpected target path")
        q=read(target.parent/"acquisition.json");meta=q["metadata"]
        variant="rgb" if method==METHODS[0] else "true_morph"
        oldbudget=int(rr["label_pct"]); previous_budget=BUDGETS[BUDGETS.index(oldbudget)-1]
        expected=old/"target_rgb" if variant=="rgb" else selector if previous_budget==5 else OUT/f"seed_{seed}"/method/f"selector_{previous_budget}pct"
        require(meta["method"]==method and meta["acquisition_model"]==variant and meta["parent"]==a.parent_binding(expected),"Branch selector mismatch")
        rho,alpha,kc,kq=policy(method,budget,len(q["queried_indices"]))
        require(meta["params"]==dict(b.PARAMS,rho=rho) and meta["alpha"]==alpha and len(q["quantification_indices"])==kq and q["queried_indices"]==q["classification_indices"]+q["quantification_indices"],"Wrong joint policy")
        if variant=="true_morph" and previous_budget>5:
            cfg=read(expected/"result.json")["config"]
            require(cfg["pal48_variant"]==variant and cfg["training_seed"]==seed and cfg["single_pct"]==previous_budget and cfg["context"]==dict(ctx,case=method,role="quantification_selector") and cfg["binding"]==dict(parent_acquisition_sha256=sha(old/"acquisition.json"),target=a.parent_binding(old/"target_rgb")),"Auxiliary selector lineage drift")
        if deep:
            with np.load(target.parent/"joint_state.npz",allow_pickle=False) as f:
                require(np.array_equal(f["pool_indices"],a.al.complement(len(data["rgb"][0]),prev)) and np.array_equal(f["previous_indices"],prev),"Stored feature IDs mismatch")
                state={k:f[k] for k in f.files if k not in ("pool_indices","features","logits","previous_indices")}
                got,_,_,_=query(method,budget,seed,f["pool_indices"],f["features"],f["logits"],state,len(q["queried_indices"]),device)
                require(got==q["queried_indices"],"Joint replay differs")
        prev=q["labeled_indices"];old=target.parent

def trajectory(seed,method,info,bs,proto,src,ctx,data,device,log):
    initial,row,old,selector,record=info
    root=OUT/f"seed_{seed}";branch=root/method;cc=dict(ctx,case=method)
    f=root/"prefix_receipt.json";root.mkdir(parents=True,exist_ok=True)
    if f.exists():require(read(f)==record,"Prefix receipt changed")
    else:a.al.atomic_json(record,f)
    if (branch/"completion.json").exists():
        oldbs=ref.validate_completion(branch,seed,method,allow_incomplete=False)["requested_budgets"]
        # Partial receipt must be valid prefix; preserve longer completed run.
        if len(oldbs)>len(bs):bs=oldbs
    rr=[dict(row,method=method,origin="pal50_reused",prefix_shared="true",alpha_selected=0.,rho_selected=0.)]
    prev=read(old/"acquisition.json")["labeled_indices"];oldbudget=5
    log.log(rr[0])
    for budget in bs[1:]:
        path=branch/f"single_{budget}pct";aux=0.;partial=False
        variant="rgb" if method==METHODS[0] else "true_morph"
        print("[PAL54]",seed,method,budget,flush=True)
        try:
            if variant=="rgb":parent=old/"target_rgb"
            elif oldbudget==5:
                parent=selector;sr=read(parent/"result.json");aux=sr["metrics"]["training_seconds"];partial=sr["metrics"]["timing_partial"]
            else:
                parent=branch/f"selector_{oldbudget}pct"
                sr=p.train(parent,variant,prev,seed,oldbudget,proto,dict(cc,role="quantification_selector"),
                    dict(parent_acquisition_sha256=sha(old/"acquisition.json"),target=a.parent_binding(old/"target_rgb")),data,device)
                aux=sr["metrics"]["training_seconds"];partial=sr["metrics"]["timing_partial"]
            q=acquire(path,parent,prev,initial,budget,seed,method,variant,proto,cc,data,device)
            r=p.train(path/"target_rgb","rgb",q["labeled_indices"],seed,budget,proto,cc,{"acquisition_sha256":sha(path/"acquisition.json")},data,device)
        except Exception as exc:
            path.mkdir(parents=True,exist_ok=True);a.al.atomic_json(dict(error=str(exc),traceback=traceback.format_exc(),status="failed_no_fallback"),path/"failure.json");raise
        if (path/"failure.json").exists():(path/"failure.json").unlink()
        rr.append(dict(p.row(seed,method,budget,path/"target_rgb",r,q,0.,aux,partial),origin="pal54_new",prefix_shared="false",
                       alpha_selected=q["metadata"]["alpha"],rho_selected=q["metadata"]["params"]["rho"],
                       actual_quantification_fraction=(len(q["quantification_indices"])/len(q["queried_indices"]) if method!=j.CANDIDATE else "")))
        # Each committed receipt uses only completed prefix, enabling resume without false failures.
        ref.save_curve(root,method,seed,rr,[int(x["label_pct"]) for x in rr],origin="pal54_new")
        log.log(rr[-1]);prev=q["labeled_indices"];old=path;oldbudget=budget
        p.summarize(OUT)
    ref.save_curve(root,method,seed,rr,bs,origin="pal54_new")

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--methods",nargs="+",choices=METHODS,default=list(METHODS));ap.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS))
    ap.add_argument("--max-budget",type=int,choices=(10,20,30,40),default=40)
    mode=ap.add_mutually_exclusive_group();mode.add_argument("--dry-run",action="store_true");mode.add_argument("--preflight",action="store_true");mode.add_argument("--audit",action="store_true")
    ap.add_argument("--deep-audit",action="store_true")
    ap.add_argument("--wandb-mode",choices=("disabled","offline","online"),default="disabled");ap.add_argument("--wandb-project",default="GrainSet-PAL54");ap.add_argument("--wandb-entity")
    args=ap.parse_args();require(len(set(args.seeds))==len(args.seeds) and set(args.seeds)<=set(SEEDS) and len(set(args.methods))==len(args.methods),"Bad plan")
    proto,base,src,ctx,data,_,device=load(args.dry_run,allow_locked=args.audit or args.preflight)
    bs=[x for x in BUDGETS if x<=args.max_budget];infos={}
    for seed in args.seeds:
        infos[seed]=prefix(seed,proto,src,ctx,data);print("[PREFIX PASS]",seed,infos[seed][-1]["prefix_target"]["checkpoint_sha256"],flush=True)
    print("[PLAN]",args.methods,args.seeds,bs,"new target stages",len(args.methods)*len(args.seeds)*(len(bs)-1),flush=True)
    n=len(data["rgb"][0]);previous=round(n*.02)
    for budget in bs:
        target=round(n*budget/100);k=target-previous
        print("[BUDGET]",budget,"total",target,"query",k, "shared prefix" if budget==5 else "rho/alpha", "" if budget==5 else j.DECAY[budget],flush=True)
        previous=target
    if args.dry_run:print("[PASS] No training or output writes");return
    if args.preflight:
        seed=args.seeds[0];initial,row,old,selector,record=infos[seed];prev=read(old/"acquisition.json")["labeled_indices"]
        pool=a.al.complement(len(data["rgb"][0]),prev)[:64]
        for variant in ("rgb","true_morph"):
            parent=old/"target_rgb" if variant=="rgb" else selector;manifest=data["rgb" if variant=="rgb" else "morph"][0]
            h,z,state,d=extract(parent,variant,manifest,pool,prev,proto,device,variant=="true_morph",seed,10)
            for method in args.methods:
                if (method==METHODS[0])!=(variant=="rgb"):continue
                got,_,_,diag=query(method,10,seed,pool,h,z,state,8,device)
                require(len(got)==len(set(got))==8 and set(got)<=set(pool.tolist()),"Invalid preflight query")
                print("[PASS] real-feature query",method,got,diag,flush=True)
        print("[DISK] free GiB",round(shutil.disk_usage(ROOT).free/2**30,1));print("[PASS] No training or output writes");return
    if args.audit:
        require(read(OUT/"provenance.json")==ctx,"No matching PAL54 run")
        for seed in args.seeds:
            for m in args.methods:
                branch=OUT/f"seed_{seed}"/m;ref.validate_completion(branch,seed,m)
                rows=ref.csv_read(branch/"curve.csv")
                verify_branch(seed,m,rows,proto,src,ctx,data,args.deep_audit,device)
                print("[AUDIT PASS]",seed,m,len(rows),flush=True)
        return
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/".run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);ref.prepare(OUT,ctx)
        require(not (OUT/"evaluation_lock.json").exists(),"Already evaluation locked")
        for seed in args.seeds:
            for method in args.methods:
                log=JointTracker(args.wandb_mode,args.wandb_project,args.wandb_entity,"reuse",OUT,seed,method,sha(OUT/"provenance.json"))
                try:trajectory(seed,method,infos[seed],bs,proto,src,ctx,data,device,log)
                finally:log.finish()
    print("[DONE] PAL54 validation",flush=True)
if __name__=="__main__":main()
