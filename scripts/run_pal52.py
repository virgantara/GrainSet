#!/usr/bin/env python3
"""PAL52: locked comparison + ablation, with optional read-only audited PAL50 reuse."""
from __future__ import annotations
import argparse,csv,fcntl,hashlib,json,math
from pathlib import Path
import pal52_protocol as plan
from pal52_wandb import Tracker
import run_pal50_final as p

a,b=p.a,p.b
ROOT=p.ROOT; require,read,sha=p.require,p.read,p.sha
BUDGETS=plan.BUDGETS

def csv_read(path):
    with path.open(newline="") as f:return list(csv.DictReader(f))

def check_context(actual,base,where):
    require(all(actual.get(k)==v for k,v in base.items()),f"Context mismatch: {where}")

def freeze(proto,base,cohort,reuse):
    # Development data is required, but no selection is made using test results.
    dev=ROOT/"runs/pal51_dev"
    provenance=read(dev/"provenance.json")
    require(provenance["test_evaluation"] is False,"PAL51 was not validation-only")
    for k in ("runner_sha256","lock_sha256","runtime","manifest_sha256","cache_sha256","params"):
        require(provenance[k]==base[k],f"PAL51/PAL50 mismatch: {k}")
    require(provenance["policy"]["decay"]=={str(k):v for k,v in plan.DECAY.items()},"PAL51 decay differs")
    rows=csv_read(dev/"integrated.csv")
    index={(int(x["seed"]),x["method"],x["interval"]) for x in rows}
    require(len(index)==len(rows),"Duplicate PAL51 integrated rows")
    for seed in (51,52,53):
        for method in ("MQAL-Full","Full-RMS","MQAL-Decay","Full-FusionFirst-RMS","Full-FusionFirst-Fisher"):
            require((seed,method,"5-40") in index,f"Incomplete PAL51: {seed}/{method}")
    code={n:sha(Path(__file__).with_name(n)) for n in (
        "run_pal52.py","pal52_protocol.py","pal52_wandb.py","evaluate_pal52.py","report_pal52.py")}
    if reuse:
        require(read(ROOT/"runs/pal50_final/provenance.json")==base,"PAL50 reuse provenance differs")
    return dict(base,version=plan.VERSION,candidate=plan.CANDIDATE,cohort=cohort,
                reuse_pal50=reuse,planned_seeds=list(plan.COHORTS[cohort]),
                planned_methods=list(plan.ALL),planned_budgets=list(BUDGETS),decay={str(k):v for k,v in plan.DECAY.items()},
                development_integrated_sha256=sha(dev/"integrated.csv"),
                development_provenance_sha256=sha(dev/"provenance.json"),pal52_code_sha256=code,
                primary_family="test Macro-F1 nAULC 5-10: MQAL-Decay vs four author-selector baselines")

def prepare(out,ctx):
    out.mkdir(parents=True,exist_ok=True)
    f=out/"provenance.json"
    if f.exists():require(read(f)==ctx,"Frozen PAL52 provenance changed; use a new output or restore exact original code/data")
    else:a.al.atomic_json(ctx,f)

def validate_completion(directory,seed,method,allow_incomplete=False):
    c=read(directory/"completion.json")
    require(c["case"]==method and c["seed"]==seed, f"Bad completion identity {directory}")
    done=c["completed_budgets"]; req=c["requested_budgets"]
    require(req==list(BUDGETS[:len(req)]) and done==list(BUDGETS[:len(done)]) and len(done)<=len(req),"Noncontiguous schedule")
    if done!=req:
        require(allow_incomplete and method=="TypiClust" and
                (directory/f"single_{BUDGETS[len(done)]}pct/failure.json").is_file(),f"Incomplete trajectory: {directory}")
    return c

def verify_rows(rows,seed,initial,ctx,proto,n,source_method=None,deep=False):
    """Read-only checkpoint/acquisition lineage and exact initial set audit."""
    prev=list(initial); evidence=[]
    for row in rows:
        budget=int(row["label_pct"]); target=Path(row["result_path"]).resolve()
        require(target.is_relative_to(ROOT.resolve()) if hasattr(target,"is_relative_to") else ROOT.resolve() in target.parents,"Target outside project")
        acq=target.parent/"acquisition.json"; q=read(acq); meta=q["metadata"]
        r=read(target/"result.json"); binding=a.parent_binding(target); sel=read(target/"selection.json")
        # Fresh PAL52 may intentionally reference verified PAL50 prefixes.
        if row.get("origin")=="pal50_reused":
            stage_ctx=read(ROOT/"runs/pal50_final/provenance.json")
        else:stage_ctx=ctx
        check_context(meta["context"],stage_ctx,acq);check_context(r["config"]["context"],stage_ctx,target)
        require(meta["protocol"]==proto and all(r["config"].get(k)==v for k,v in proto.items()),"Protocol mismatch")
        require(meta["seed"]==seed and meta["budget"]==budget and int(row["seed"])==seed and
                r["config"]["training_seed"]==seed and r["config"]["single_pct"]==budget and
                r["config"]["pal48_variant"]=="rgb","Seed/budget/architecture mismatch")
        require(q["initial_indices"]==list(initial) and q["previous_labeled_count"]==len(prev)
                and q["acquisition_executed"] is True,"Initial pool or parent count mismatch")
        ids=q["labeled_indices"]; queried=q["queried_indices"]
        require(ids==prev+queried and len(ids)==round(n*budget/100) and len(set(ids))==len(ids)
                and all(0<=x<n for x in ids) and sel["labeled_indices"]==ids,"Invalid nested label IDs")
        require(r["config"]["binding"]["acquisition_sha256"]==sha(acq),"Target/acquisition hash mismatch")
        require(int(row["labeled_count"])==len(ids) and int(row["query_count"])==len(queried),"Label count mismatch")
        for k in (*a.cr.METRICS,"training_seconds"):
            require(math.isclose(float(row[k]),float(r["metrics"][k]),rel_tol=1e-12,abs_tol=1e-12),f"Metric mismatch {k}")
        require(math.isclose(float(row["total_acquisition_seconds"]),float(q["diagnostics"]["total_acquisition_seconds"]),rel_tol=1e-12,abs_tol=1e-12),"Acquisition timing mismatch")
        quant=q.get("quantification_indices",[])
        require(int(row["quantification_count"])==len(quant),"Fisher count mismatch")
        if quant:
            cls=q["classification_indices"]
            require(queried==cls+quant and len(quant)==plan.expected_q(len(queried),meta["params"]["rho"]),"Quota mismatch")
        parent=meta.get("parent")
        if parent:
            par=Path(parent["path"])
            require(read(par/"selection.json")["labeled_indices"]==prev,"Selector parent labels mismatch")
            require(a.parent_binding(par)==parent,"Selector checkpoint binding mismatch")
        for key,name in (("pool_predictions_sha256","pool_predictions.npz"),("quantification_state_sha256","quantification_state.npz")):
            if key in q:a.cr.verify_hash(target.parent/name,q[key])
        if "artifact_sha256" in q:
            for name,h in q["artifact_sha256"].items():a.cr.verify_hash(target.parent/name,h)
        if (target.parent/"acquisition_digest.json").exists():
            require(read(target.parent/"acquisition_digest.json")["sha256"]==sha(acq),"Native acquisition digest mismatch")
        # The original online source's full mathematical replay is optional in reuse mode.
        if deep and "objective" in meta:b.validate(target.parent,prev,list(initial),n,budget,meta)
        elif deep and "pool_predictions_sha256" in q:a.validate_query(q,prev,list(initial),n,budget,meta,target.parent)
        evidence.append(dict(budget=budget,target=str(target),acquisition_sha256=sha(acq),
                             result_sha256=binding["result_sha256"],checkpoint_sha256=binding["checkpoint_sha256"]))
        prev=ids
    return evidence

def save_curve(root,method,seed,rows,bs,**extra):
    path=root/method;path.mkdir(parents=True,exist_ok=True)
    if rows:a.cr.csv_atomic(path/"curve.csv",rows)
    elif (path/"curve.csv").exists():(path/"curve.csv").unlink()
    a.al.atomic_json(dict(case=method,seed=seed,completed_budgets=[int(x["label_pct"]) for x in rows],
                          requested_budgets=list(bs),**extra),path/"completion.json")

def verify_reuse_paths(rows,source,seed):
    sr=ROOT/"runs/pal50_final"/f"seed_{seed}"
    for row in rows:
        budget=int(row["label_pct"])
        if source in p.BASE or budget>5:
            expected=sr/source/f"single_{budget}pct"/"target_rgb"
        else:
            first=p.PROPOSED[source][0]
            expected=sr/"shared"/f"{first}_margin_5pct"/"target_rgb"
        require(Path(row["result_path"]).resolve()==expected.resolve(),"Reused curve points to wrong method/budget")
        q=read(expected.parent/"acquisition.json");meta=q["metadata"]
        if source in p.BASE:require(meta["method"]==p.BASE[source],"Reused native selector mismatch")
        elif budget==5:require(meta["method"]=="margin" and meta["acquisition_model"]==p.PROPOSED[source][0],"Reused initial selector mismatch")
        else:
            _,rep,kind=p.PROPOSED[source]
            require(meta["acquisition_model"]==rep,"Reused acquisition representation mismatch")
            if kind=="rms":require(meta["method"]==a.rms.METHOD,"Reused RMS selector mismatch")
            else:require(meta["objective"]==kind and meta["params"]==b.PARAMS,"Reused Fisher parameters mismatch")

def reuse_source(root,method,seed,initial,proto,base,ctx,data,deep=False):
    """Return None for incomplete TypiClust; all other incomplete/missing sources fail closed."""
    source=plan.REUSE_MAP[method];sp=ROOT/"runs/pal50_final"/f"seed_{seed}"/source
    c=validate_completion(sp,seed,source,allow_incomplete=True)
    if c["completed_budgets"]!=list(BUDGETS):
        require(method=="TypiClust",f"PAL50 not complete: {source}")
        return None
    rows=csv_read(sp/"curve.csv")
    require([int(x["label_pct"]) for x in rows]==list(BUDGETS) and all(x["method"]==source for x in rows),"Bad PAL50 curve")
    verify_reuse_paths(rows,source,seed)
    rows=[dict(x,method=method,origin="pal50_reused",source_method=source) for x in rows]
    ev=verify_rows(rows,seed,initial,ctx,proto,len(data["rgb"][0]),deep=deep)
    dest=root/method; receipt=dest/"reuse_receipt.json"
    record=dict(source=str(sp),source_method=source,source_curve_sha256=sha(sp/"curve.csv"),
                source_completion_sha256=sha(sp/"completion.json"),stages=ev)
    if receipt.exists():require(read(receipt)==record,"Previously reused PAL50 sources changed")
    save_curve(root,method,seed,rows,BUDGETS,origin="pal50_reused")
    a.al.atomic_json(record,receipt)
    return rows

def prefix_rows(root,method,seed,end,initial,ctx,proto,data):
    path=root/method; c=validate_completion(path,seed,method)
    require(end in c["completed_budgets"],f"Run {method} to {end}% first")
    rows=[x for x in csv_read(path/"curve.csv") if int(x["label_pct"])<=end]
    require([int(x["label_pct"]) for x in rows]==[x for x in BUDGETS if x<=end],"Invalid prefix")
    verify_rows(rows,seed,initial,ctx,proto,len(data["rgb"][0]))
    return rows

def new_branch(root,case,seed,initial,bs,proto,ctx,data,device,logger):
    # Reuse the exact full-model prefix (not merely same seed). Only future stages differ.
    upstream,end=plan.FRESH_PREFIX[case]
    rr=prefix_rows(root,upstream,seed,end,initial,ctx,proto,data)
    rr=[dict(x,method=case,prefix_method=upstream,prefix_shared="true") for x in rr if int(x["label_pct"])<=max(bs)]
    for x in rr: logger.log(x)
    old=Path(rr[-1]["result_path"]).parent; oldbudget=int(rr[-1]["label_pct"])
    prev=read(old/"acquisition.json")["labeled_indices"]
    path=root/case; cc=dict(ctx,case=case)
    for budget in bs:
        if budget<=oldbudget:continue
        rho=plan.DECAY[budget] if case==plan.CANDIDATE else 0.
        # Share the selector checkpoint at the first divergent acquisition too:
        # this isolates the Fisher quota from nondeterministic selector training.
        source_root=ROOT/"runs/pal50_final"/f"seed_{seed}" if rr[0].get("origin")=="pal50_reused" else root
        shared_selector=None
        if case=="Full-FusionFirst-RMS" and oldbudget==5:
            shared_selector=source_root/"shared"/"true_morph_fusion_selector_5pct"
        elif case==plan.CANDIDATE and oldbudget==10:
            shared_selector=source_root/"MQAL-Full"/"selector_10pct"
        if shared_selector is not None:
            selector=shared_selector
            require((selector/"result.json").exists(),"Missing shared selector at first divergent stage")
            sr=read(selector/"result.json");a.parent_binding(selector)
            require(read(selector/"selection.json")["labeled_indices"]==prev,"Shared selector ID mismatch")
            require(sr["config"]["binding"]["parent_acquisition_sha256"]==sha(old/"acquisition.json")
                    and sr["config"]["binding"]["target"]==a.parent_binding(old/"target_rgb"),"Shared selector lineage mismatch")
        else:
            selector=path/f"selector_{oldbudget}pct"
            sr=p.train(selector,"true_morph",prev,seed,oldbudget,proto,dict(cc,role="quantification_selector"),
                       dict(parent_acquisition_sha256=sha(old/"acquisition.json"),target=a.parent_binding(old/"target_rgb")),data,device)
        current=path/f"single_{budget}pct"
        if rho==0:
            q=a.acquire_online(current,selector,prev,list(initial),budget,seed,"true_morph",a.rms.METHOD,proto,cc,data,device)
        else:
            q=b.acquire(current,selector,prev,list(initial),budget,"true_morph","fisher",proto,cc,data,device,dict(b.PARAMS,rho=rho),seed=seed)
        r=p.train(current/"target_rgb","rgb",q["labeled_indices"],seed,budget,proto,cc,
                  {"acquisition_sha256":sha(current/"acquisition.json")},data,device)
        row=p.row(seed,case,budget,current/"target_rgb",r,q,0.,sr["metrics"]["training_seconds"],sr["metrics"]["timing_partial"])
        row.update(origin="pal52_new",rho_selected=rho,actual_quantification_fraction=len(q.get("quantification_indices",[]))/len(q["queried_indices"]))
        require(len(q.get("quantification_indices",[]))==plan.expected_q(len(q["queried_indices"]),rho),"Scheduled quota mismatch")
        rr.append(row);logger.log(row);save_curve(root,case,seed,rr,[x for x in bs if x<=budget])
        old=current;oldbudget=budget;prev=q["labeled_indices"]
    save_curve(root,case,seed,rr,bs)
    return rr

def run_case(root,case,seed,initial,bs,proto,base,ctx,data,device,logger,deep=False):
    path=root/case; completion=path/"completion.json"
    if completion.exists():
        old=read(completion)["requested_budgets"]
        if len(old)>len(bs):bs=old
    if ctx["reuse_pal50"] and case in plan.REUSE_MAP:
        reused=reuse_source(root,case,seed,initial,proto,base,ctx,data,deep=deep)
        if reused is not None:
            for x in reused:logger.log(x)
            return reused
        print("[RETRY TypiClust] PAL50 incomplete; run original selector from same initial seed, no fallback.",flush=True)
    if case in plan.FRESH_PREFIX:
        return new_branch(root,case,seed,initial,bs,proto,ctx,data,device,logger)
    # Original PAL50 runner for six baselines + Lite + Full + Full-RMS. Add only a
    # local alias for FusionFirst-Fisher, identical to PAL50 Full-FusionFirst.
    if case=="Full-FusionFirst-Fisher":p.PROPOSED[case]=p.PROPOSED["Full-FusionFirst"]
    original=p.row
    def tracked(*args,**kwargs):
        row=original(*args,**kwargs);row["origin"]="pal52_new";logger.log(row);return row
    p.row=tracked
    try:return p.trajectory(root,case,seed,initial,bs,proto,ctx,data,device)
    finally:p.row=original

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cohort",choices=plan.COHORTS,default="pal50")
    ap.add_argument("--reuse-pal50",action="store_true",help="Read-only reuse of complete PAL50 trajectories; new candidates branch from exact checkpoints")
    ap.add_argument("--deep-reuse-audit",action="store_true",help="Also replay saved original Fisher/Margin/RMS selection")
    ap.add_argument("--group",choices=("comparison","ablation","all"),default="all")
    ap.add_argument("--seeds",nargs="+",type=int)
    ap.add_argument("--max-budget",type=int,choices=(10,40),default=40)
    ap.add_argument("--dry-run",action="store_true")
    ap.add_argument("--wandb-mode",choices=("disabled","offline","online"),default="disabled")
    ap.add_argument("--wandb-project",default="GrainSet-PAL52")
    ap.add_argument("--wandb-entity")
    args=ap.parse_args()
    cohort=plan.COHORTS[args.cohort];seeds=args.seeds or list(cohort);bs=plan.requested_budget(args.max_budget)
    require(len(set(seeds))==len(seeds) and set(seeds)<=set(cohort),"Invalid or duplicate seed")
    out=plan.output_dir(args.cohort,args.reuse_pal50)
    methods=plan.cases(args.group);proto,base,data,_,device=p.setup(args.dry_run)
    ctx=freeze(proto,base,args.cohort,args.reuse_pal50)
    # TypiClust preflight uses its separate GPU-FAISS Python, no replacement selector.
    p.preflight(list(methods)); require(tuple(p.BUDGETS)==BUDGETS,"Budget lock changed")
    print("[PLAN]",out,methods,seeds,bs,"reuse",args.reuse_pal50,"validation ONLY",flush=True)
    if args.dry_run:
        if args.reuse_pal50:
            for seed in seeds:
                for method in methods:
                    if method not in plan.REUSE_MAP:continue
                    source=plan.REUSE_MAP[method];path=ROOT/"runs/pal50_final"/f"seed_{seed}"/source
                    c=validate_completion(path,seed,source,allow_incomplete=True)
                    if c["completed_budgets"]!=list(BUDGETS):
                        require(method=="TypiClust","Incomplete PAL50 reuse source")
                    else:
                        initial=a.base.initial_ids(len(data["rgb"][0]),seed)
                        raw=csv_read(path/"curve.csv");verify_reuse_paths(raw,source,seed)
                        rows=[dict(x,method=method,origin="pal50_reused") for x in raw]
                        verify_rows(rows,seed,initial,ctx,proto,len(data["rgb"][0]),deep=args.deep_reuse_audit)
        print("[PASS] Preflight; no training written.",flush=True);return
    out.mkdir(parents=True,exist_ok=True)
    with (out/".run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);prepare(out,ctx)
        require(not (out/"evaluation_lock.json").exists(),"Test evaluation already locked; training prohibited")
        digest=sha(out/"provenance.json")
        for seed in seeds:
            root=out/f"seed_{seed}";initial=a.base.initial_ids(len(data["rgb"][0]),seed)
            for case in methods:
                print("[PAL52]",seed,case,flush=True)
                logger=Tracker(args.wandb_mode,args.wandb_project,args.wandb_entity,args.cohort,out,seed,case,digest)
                try:
                    run_case(root,case,seed,initial,bs,proto,base,ctx,data,device,logger,args.deep_reuse_audit)
                    p.summarize(out)
                finally:logger.finish()
    print("[DONE] PAL52 validation. Run report then explicitly choose test evaluation.",flush=True)

if __name__=="__main__":main()
