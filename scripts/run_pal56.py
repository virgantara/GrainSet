#!/usr/bin/env python3
"""PAL56: matched-prefix CCMA-inspired GrainSet AL; validation-only."""
from __future__ import annotations
import argparse,csv,fcntl,time,traceback,shutil
from pathlib import Path
import numpy as np
import run_pal54 as old
import run_pal55 as prev
import pal56_ccma as j
from al.data import CLASS_NAMES

p,a=old.p,old.a
ROOT=old.ROOT; OUT=ROOT/"runs/pal56_ccma_reuse"
require,read,sha=old.require,old.read,old.sha
METHODS,SEEDS,BUDGETS=j.METHODS,j.SEEDS,j.BUDGETS
STATUS="validation_development_post_PAL55"

def load(dry=False):
    proto,base,src,oldctx,data,test,device=old.load(dry=dry,allow_locked=True)
    require(read(old.OUT/"provenance.json")==oldctx,"PAL54 provenance drift")
    require(CLASS_NAMES[j.IM_CLASS]=="IM","GrainSet impurity class changed")
    ccma,_=j.source_tree(ROOT)
    code={f:sha(Path(__file__).with_name(f)) for f in
          ("run_pal56.py","pal56_ccma.py","report_pal56.py","collect_pal56.py","run_pal56_serial.sh")}
    deps={mod.__name__:sha(Path(mod.__file__)) for mod in (old,prev,old.p,old.j,old.ref,old.a,old.b)}
    ctx=dict(base,version=j.VERSION,planned_seeds=list(SEEDS),planned_methods=list(METHODS),
             planned_budgets=list(BUDGETS),code_sha256=code,dependency_sha256=deps,
             pal52_sha256=sha(old.SOURCE/"provenance.json"),pal53_sha256=sha(old.PAL53/"provenance.json"),
             pal54_sha256=sha(old.OUT/"provenance.json"),upstream_ccma=dict(path=j.CCMA_FILE,sha256=sha(ccma),
                source="https://github.com/Eric-nguyen1402/CCMA",functions=["joint_entropy","_js_divergence","_solve_q_for_target","_prediction_sets","_conformal_score"],
                compatibility="remove module-level staticmethod decorator for Python 3.9",
                thresholds="current_pool_target_size_not_split_conformal"),
             prefix="PAL50/PAL52 morphology-margin 5%",student="rgb",teacher="true_morph",
             target_model="rgb",candidate_multiplier=j.CANDIDATE_MULTIPLIER,
             target_set_student=j.STUDENT_SET,target_set_teacher=j.TEACHER_SET,
             quantification_weight=j.Q_WEIGHT,impurity_class=j.IM_CLASS,quota=0,
             diversity="teacher_cosine_kcenter_or_rgb_BADGE",test_evaluation=False,confirmatory=False)
    if (OUT/"provenance.json").exists():require(read(OUT/"provenance.json")==ctx,"PAL56 provenance drift; keep earlier run intact")
    return proto,src,ctx,data,device

def teacher_for(branch,parent,before,seed,method,info,proto,ctx,data,device,train):
    """Teacher and student trained on exactly the same revealed IDs."""
    initial,prerow,prefix,shared,record=info
    ids=read(parent/"target_rgb"/"selection.json")["labeled_indices"]
    if before==5:
        teacher=shared
        require(a.parent_binding(teacher)==record["shared_fusion_selector"],"shared teacher drift")
    else:
        teacher=branch/f"teacher_{before}pct"
        cc=dict(ctx,case=method,role="crossmodal_teacher")
        binding=dict(parent_acquisition_sha256=sha(parent/"acquisition.json"),target=a.parent_binding(parent/"target_rgb"))
        if train:
            p.train(teacher,"true_morph",ids,seed,before,proto,cc,binding,data,device)
        cfg=read(teacher/"result.json")["config"]
        require(cfg["context"]==cc and cfg["binding"]==binding and cfg["pal48_variant"]=="true_morph"
                and cfg["training_seed"]==seed and cfg["single_pct"]==before
                and all(cfg.get(k)==v for k,v in proto.items()),"teacher protocol/lineage drift")
    require(read(teacher/"selection.json")["labeled_indices"]==ids,"teacher and student label sets differ")
    a.parent_binding(teacher)
    return teacher

def metadata(parent,teacher,seed,method,budget,proto,ctx):
    return dict(seed=seed,method=method,budget=budget,protocol=proto,context=dict(ctx,case=method),
                acquisition_model="rgb_and_true_morph",parent=a.parent_binding(parent),
                teacher=a.parent_binding(teacher),quantification_weight=0. if method==METHODS[0] else j.Q_WEIGHT,
                candidate_multiplier=j.CANDIDATE_MULTIPLIER,quota_count=0)

def extract(parent,teacher,pool,previous,proto,data,device,seed,budget):
    h,z,_,d=old.extract(parent,"rgb",data["rgb"][0],pool,previous,proto,device,False,seed,budget)
    hm,zm,_,td=old.extract(teacher,"true_morph",data["morph"][0],pool,previous,proto,device,False,seed,budget)
    base,sd=j.upstream_score(ROOT,j.softmax(z),j.softmax(zm))
    diag=dict(sd,student_model_load_seconds=d["model_load_seconds"],student_inference_seconds=d["inference_seconds"],
              teacher_model_load_seconds=td["model_load_seconds"],teacher_inference_seconds=td["inference_seconds"],
              model_load_seconds=d["model_load_seconds"]+td["model_load_seconds"],
              inference_seconds=d["inference_seconds"]+td["inference_seconds"],
              pool_model_peak_allocated_bytes=max(d["pool_model_peak_allocated_bytes"],td["pool_model_peak_allocated_bytes"]),
              pool_model_peak_reserved_bytes=max(d["pool_model_peak_reserved_bytes"],td["pool_model_peak_reserved_bytes"]))
    return h,hm,z,zm,base,diag

def validate_query(path,parent,teacher,previous,initial,seed,method,budget,proto,ctx,data,device,deep=False):
    q=read(path/"acquisition.json")
    require(read(path/"acquisition_digest.json")["sha256"]==sha(path/"acquisition.json"),"acquisition checksum")
    require(q["metadata"]==metadata(parent,teacher,seed,method,budget,proto,ctx),"acquisition metadata changed")
    require(read(parent/"selection.json")["labeled_indices"]==read(teacher/"selection.json")["labeled_indices"]==previous,
            "parent IDs changed")
    pool=a.al.complement(len(data["rgb"][0]),previous)
    k=round(len(data["rgb"][0])*budget/100)-len(previous)
    ids=q["queried_indices"];art=path/"ccma_state.npz"
    require(q["initial_indices"]==initial and q["previous_labeled_count"]==len(previous) and q["acquisition_executed"] is True
            and len(ids)==len(set(ids))==k and set(ids)<=set(pool.tolist()) and q["labeled_indices"]==previous+ids
            and q["classification_indices"]==ids and q["quantification_indices"]==[],"invalid acquisition lineage")
    a.cr.verify_hash(art,q["artifact_sha256"][art.name])
    if deep:
        with np.load(art,allow_pickle=False) as f:
            require(np.array_equal(f["pool_indices"],pool) and np.array_equal(f["previous_indices"],previous),"state ID drift")
            base,_=j.upstream_score(ROOT,j.softmax(f["z_rgb"]),j.softmax(f["z_morph"]))
            require(np.allclose(base,f["ccma_score"],rtol=1e-6,atol=1e-8),"upstream score replay changed")
            got,_,score,rq,cand=j.select(method,pool,f["h_rgb"],f["h_morph"],f["z_rgb"],f["z_morph"],
                                       f["ccma_score"],k,seed+10007*budget,device)
            require(got==ids and np.array_equal(cand,f["candidate_ids"]) and np.allclose(score,f["score"]) and
                    np.allclose(rq,f["impurity_disagreement"]),"selection replay changed")
    return q

def acquire(path,parent,teacher,previous,initial,seed,method,budget,proto,ctx,data,device):
    f=path/"acquisition.json";art=path/"ccma_state.npz"
    if f.exists():
        require((path/"acquisition_digest.json").exists(),"orphan acquisition; move incomplete stage aside")
        return validate_query(path,parent,teacher,previous,initial,seed,method,budget,proto,ctx,data,device)
    require(not (path/"target_rgb").exists(),"orphan target")
    require(read(parent/"selection.json")["labeled_indices"]==read(teacher/"selection.json")["labeled_indices"]==previous,
            "acquisition parent mismatch")
    pool=a.al.complement(len(data["rgb"][0]),previous)
    k=round(len(data["rgb"][0])*budget/100)-len(previous)
    meta=metadata(parent,teacher,seed,method,budget,proto,ctx)
    path.mkdir(parents=True,exist_ok=True)
    t=time.perf_counter()
    h,hm,z,zm,base,d=extract(parent,teacher,pool,previous,proto,data,device,seed,budget)
    start=time.perf_counter()
    got,sd,score,rq,cand=j.select(method,pool,h,hm,z,zm,base,k,seed+10007*budget,device)
    d.update(sd,selector_wall_seconds=time.perf_counter()-start,classification_count=k,quantification_count=0)
    d["total_acquisition_seconds"]=time.perf_counter()-t
    a.save_npz(art,pool_indices=pool,previous_indices=np.asarray(previous),h_rgb=h,h_morph=hm,
               z_rgb=z,z_morph=zm,ccma_score=base,candidate_ids=cand,score=score,impurity_disagreement=rq)
    q=dict(metadata=meta,initial_indices=initial,previous_labeled_count=len(previous),
           acquisition_executed=True,queried_indices=got,labeled_indices=previous+got,
           classification_indices=got,quantification_indices=[],diagnostics=d,artifact_sha256={art.name:sha(art)})
    a.al.atomic_json(q,f);a.al.atomic_json(dict(sha256=sha(f)),path/"acquisition_digest.json")
    return validate_query(path,parent,teacher,previous,initial,seed,method,budget,proto,ctx,data,device)

def first_row(row,method):
    return dict(row,method=method,origin="pal50_reused",prefix_shared="true",evaluation_status=STATUS,
                quantification_weight=0.,actual_quantification_fraction=0.)

def stage_receipt(path,teacher,q,seed,method,budget,proto,ctx):
    target=path/"target_rgb"
    result,binding=prev.check_target(target,q,seed,method,budget,proto,ctx)
    tm=read(teacher/"result.json")["metrics"];d=q["diagnostics"]
    row=dict(p.row(seed,method,budget,target,result,q,0.,tm["training_seconds"],tm["timing_partial"]),
             origin="pal56_new",prefix_shared="false",evaluation_status=STATUS,
             quantification_weight=q["metadata"]["quantification_weight"],actual_quantification_fraction=0.,
             selector_wall_seconds=d["selector_wall_seconds"],teacher_inference_seconds=d["teacher_inference_seconds"],
             teacher_model_load_seconds=d["teacher_model_load_seconds"],candidate_count=d["candidate_count"],
             selected_ccma_mean=d["selected_ccma_mean"],pool_ccma_mean=d["pool_ccma_mean"],
             selected_impurity_disagreement=d["selected_impurity_disagreement"],pool_impurity_disagreement=d["pool_impurity_disagreement"],
             pool_top1_disagreement=d["pool_top1_disagreement"],selected_top1_disagreement=d["selected_top1_disagreement"],
             teacher_set_mean=d["teacher_set_mean"],student_set_mean=d["student_set_mean"])
    return prev.plain(dict(version=j.VERSION,seed=seed,method=method,budget=budget,
           acquisition_sha256=sha(path/"acquisition.json"),teacher=a.parent_binding(teacher),
           target=binding,result_sha256=sha(target/"result.json"),row=row))

def committed(branch):
    return [b for b in BUDGETS[1:] if (branch/f"single_{b}pct"/"stage_receipt.json").exists()]

def rebuild(branch,rows,seed,method):
    branch.mkdir(parents=True,exist_ok=True)
    prev.csv_write(branch/"curve.csv",rows)
    a.al.atomic_json(dict(version=j.VERSION,seed=seed,method=method,
        completed_budgets=[int(x["label_pct"]) for x in rows],
        status="complete" if len(rows)==len(BUDGETS) else "partial",
        curve_sha256=sha(branch/"curve.csv")),branch/"completion.json")

def verify_branch(seed,method,info,proto,ctx,data,device,deep=False,full=False):
    initial,row,parent,_,record=info
    root=OUT/f"seed_{seed}";branch=root/method
    require(read(root/"prefix_receipt.json")==record,"prefix receipt drift")
    budgets=committed(branch)
    require(budgets and budgets==list(BUDGETS[1:1+len(budgets)]),"noncontiguous receipts")
    require(not full or budgets==list(BUDGETS[1:]),"full branch not complete")
    rows=[first_row(row,method)];previous=read(parent/"acquisition.json")["labeled_indices"];before=5
    for budget in budgets:
        path=branch/f"single_{budget}pct"
        teacher=teacher_for(branch,parent,before,seed,method,info,proto,ctx,data,device,False)
        q=validate_query(path,parent/"target_rgb",teacher,previous,initial,seed,method,budget,proto,ctx,data,device,deep)
        fresh=stage_receipt(path,teacher,q,seed,method,budget,proto,ctx)
        require(read(path/"stage_receipt.json")==fresh,"stage receipt drift")
        rows.append(fresh["row"]);previous=q["labeled_indices"];parent=path;before=budget
    rec=read(branch/"completion.json")
    require(rec["completed_budgets"]==[int(r["label_pct"]) for r in rows] and rec["curve_sha256"]==sha(branch/"curve.csv"),"curve drift")
    with (branch/"curve.csv").open(newline="") as f: saved=list(csv.DictReader(f))
    keys=list(dict.fromkeys(k for r in rows for k in r))
    serialized=[{k:"" if r.get(k) is None else str(r.get(k,"")) for k in keys} for r in rows]
    require(saved==serialized,"curve differs from receipts")
    return rows

def trajectory(seed,method,info,budgets,proto,ctx,data,device,log):
    initial,row,parent,_,record=info;root=OUT/f"seed_{seed}";branch=root/method
    root.mkdir(parents=True,exist_ok=True);receipt=root/"prefix_receipt.json"
    if receipt.exists():require(read(receipt)==record,"prefix changed")
    else:a.al.atomic_json(record,receipt)
    done=committed(branch)
    require(done==list(BUDGETS[1:1+len(done)]),"noncontiguous completed stages")
    if done and done[-1]>budgets[-1]:budgets=[b for b in BUDGETS if b<=done[-1]]
    rows=[first_row(row,method)];previous=read(parent/"acquisition.json")["labeled_indices"];before=5
    log.log(rows[0])
    for budget in budgets[1:]:
        path=branch/f"single_{budget}pct";stamp=path/"stage_receipt.json"
        print("[PAL56]",seed,method,budget,flush=True)
        try:
            teacher=teacher_for(branch,parent,before,seed,method,info,proto,ctx,data,device,not stamp.exists())
            q=acquire(path,parent/"target_rgb",teacher,previous,initial,seed,method,budget,proto,ctx,data,device)
            if not stamp.exists():
                p.train(path/"target_rgb","rgb",q["labeled_indices"],seed,budget,proto,dict(ctx,case=method),
                        {"acquisition_sha256":sha(path/"acquisition.json")},data,device)
            fresh=stage_receipt(path,teacher,q,seed,method,budget,proto,ctx)
            if stamp.exists():require(read(stamp)==fresh,"completed stage changed")
            else:a.al.atomic_json(fresh,stamp)
        except Exception as exc:
            path.mkdir(parents=True,exist_ok=True)
            a.al.atomic_json(dict(status="failed_no_fallback",error=str(exc),traceback=traceback.format_exc()),path/"failure.json")
            raise
        if (path/"failure.json").exists():(path/"failure.json").unlink()
        rows.append(fresh["row"]);rebuild(branch,rows,seed,method)
        log.log(rows[-1]);previous=q["labeled_indices"];parent=path;before=budget
        summarize()

def summarize():
    rows=[]
    for seed in SEEDS:
        for method in METHODS:
            f=OUT/f"seed_{seed}"/method/"curve.csv"
            if f.exists():
                with f.open(newline="") as fl: rows.extend(csv.DictReader(fl))
    if rows:prev.csv_write(OUT/"summary.csv",rows)
    return rows

class Tracker(prev.Tracker):
    def log(self,row):
        if self.run is None:return
        n=int(row["label_pct"])
        if n in self.sent or n<=self.last:return
        values={"budget_pct":n}
        cost={"training_seconds","warmup_seconds","aux_training_seconds","total_acquisition_seconds",
              "teacher_inference_seconds","teacher_model_load_seconds","selector_wall_seconds"}
        for k,x in row.items():
            group=("val/"+k[4:] if k.startswith("val_") else "cost/"+k if k in cost else
                   "acquisition/"+k if k in ("query_count","labeled_count","quantification_weight","candidate_count",
                   "selected_ccma_mean","pool_ccma_mean","selected_impurity_disagreement","pool_impurity_disagreement",
                   "selected_top1_disagreement","pool_top1_disagreement","teacher_set_mean","student_set_mean") else None)
            if group:
                try:values[group]=float(x)
                except (ValueError,TypeError):pass
        try:
            self.run.log(values);self.run.summary["last_budget_logged"]=n
            self.sent.add(n);self.last=n
        except Exception as exc:print("[WARN] W&B:",exc,flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=list(SEEDS))
    ap.add_argument("--methods",nargs="+",choices=METHODS,default=list(METHODS))
    ap.add_argument("--max-budget",choices=BUDGETS[1:],type=int,default=40)
    mode=ap.add_mutually_exclusive_group()
    for m in ("dry-run","preflight","audit"):mode.add_argument("--"+m,action="store_true")
    ap.add_argument("--deep-audit",action="store_true")
    ap.add_argument("--wandb-mode",choices=("disabled","offline","online"),default="disabled")
    ap.add_argument("--wandb-project",default="GrainSet-PAL56")
    ap.add_argument("--wandb-entity")
    args=ap.parse_args()
    require(len(set(args.seeds))==len(args.seeds) and len(set(args.methods))==len(args.methods),"duplicate plan")
    require(not args.deep_audit or args.audit,"--deep-audit requires --audit")
    proto,src,ctx,data,device=load(args.dry_run)
    infos={s:old.prefix(s,proto,src,ctx,data) for s in args.seeds}
    budgets=[b for b in BUDGETS if b<=args.max_budget]
    branches=len(args.seeds)*len(args.methods)
    print("[PLAN]",args.seeds,args.methods,budgets,"new RGB models",branches*(len(budgets)-1),
          "new auxiliary teachers (maximum)",branches*max(0,len(budgets)-2),flush=True)
    print("[UPSTREAM PASS]",ctx["upstream_ccma"],flush=True)
    for s,info in infos.items():print("[PREFIX PASS]",s,info[-1]["prefix_target"]["checkpoint_sha256"],flush=True)
    print("[DISK GiB]",round(shutil.disk_usage(ROOT).free/2**30,1),flush=True)
    if args.dry_run:return
    if args.preflight:
        s=args.seeds[0];initial,_,parent,teacher,_=infos[s]
        previous=read(parent/"acquisition.json")["labeled_indices"]
        full=a.al.complement(len(data["rgb"][0]),previous)
        pool=np.sort(np.random.default_rng(s).choice(full,min(512,len(full)),replace=False))
        h,hm,z,zm,base,d=extract(parent/"target_rgb",teacher,pool,previous,proto,data,device,s,10)
        for m in args.methods:
            got,diag,_,_,_=j.select(m,pool,h,hm,z,zm,base,8,s+10007*10,device)
            print("[PREFLIGHT PASS]",m,got,dict(d,**diag),flush=True)
        return
    if args.audit:
        require(read(OUT/"provenance.json")==ctx,"missing or changed provenance")
        for s in args.seeds:
            for m in args.methods:
                rr=verify_branch(s,m,infos[s],proto,ctx,data,device,args.deep_audit)
                require(int(rr[-1]["label_pct"])>=args.max_budget,"requested audit budget not reached")
                print("[AUDIT PASS]",s,m,[int(x["label_pct"]) for x in rr],flush=True)
        return
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/".run.lock").open("a") as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        f=OUT/"provenance.json"
        if f.exists():require(read(f)==ctx,"provenance changed")
        else:a.al.atomic_json(ctx,f)
        for s in args.seeds:
            for m in args.methods:
                track=Tracker(args.wandb_mode,args.wandb_project,args.wandb_entity,"reuse",OUT,s,m,sha(f))
                try:trajectory(s,m,infos[s],budgets,proto,ctx,data,device,track)
                finally:track.finish()
    print("[DONE] PAL56 validation",flush=True)

if __name__=="__main__":main()
