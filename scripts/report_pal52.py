#!/usr/bin/env python3
"""Paper-ready PAL52 mean±SD and paired contrasts, including incomplete handling."""
from __future__ import annotations
import argparse,csv,json,math,statistics,hashlib
from pathlib import Path
from scipy.stats import t,binomtest
import pal52_protocol as plan

METRICS=("macro_f1","top1","balanced_accuracy","recall_im","impurity_mae_pp_soft","impurity_mae_pp_hard","im_brier","im_ece_pp","multiclass_ece_pp")
COST="trajectory_seconds_excluding_cache_and_audit"

def read_csv(f):
    with f.open(newline="") as h:return list(csv.DictReader(h))
def write(f,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r));tmp=f.with_suffix(".tmp")
    with tmp.open("w",newline="") as h:w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerows(rows)
    tmp.replace(f)
def stats(v):
    return dict(n=len(v),mean=statistics.mean(v) if v else "",sd=statistics.stdev(v) if len(v)>1 else "")
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def effects(values,n_planned):
    n=len(values);s=stats(values);m=s["mean"];sd=s["sd"]
    q=float(t.ppf(.975,n-1))*sd/math.sqrt(n) if n>1 else None
    w=sum(x>1e-12 for x in values);loss=sum(x< -1e-12 for x in values);ties=n-w-loss
    return dict(**s,ci95_low=m-q if q is not None else "",ci95_high=m+q if q is not None else "",
                wins=w,ties=ties,losses=loss,sign_p=(float(binomtest(w,w+loss,.5).pvalue) if w+loss else 1.) if n==n_planned else "",
                holm_primary_p="",status="complete" if n==n_planned else "incomplete_descriptive_only")

def summarize(rows,split,seeds,methods):
    ix={(int(x["seed"]),x["method"],x["interval"]):x for x in rows}
    if len(ix)!=len(rows):raise ValueError("Duplicate integrated rows")
    if any(s not in seeds or m not in methods for s,m,_ in ix):raise ValueError("Unplanned integrated records")
    sums=[];pairs=[];raw=[];interactions=[]
    # Decay against every comparator plus factorial component controls.
    controls=[("Full-RMS","Full-FusionFirst-RMS","early_morph_no_fisher"),
              ("MQAL-Full","Full-FusionFirst-Fisher","early_morph_with_fisher"),
              ("Full-FusionFirst-Fisher","Full-FusionFirst-RMS","fisher_without_early_morph"),
              ("MQAL-Full","Full-RMS","fisher_with_early_morph")]
    for interval in ("5-10","5-40"):
        for metric in (*METRICS,*((COST,) if split=="val" else ())):
            key=metric if metric==COST else f"nAULC_{split}_{metric}"
            direction=-1 if metric==COST or any(v in metric for v in ("mae","brier","ece")) else 1
            for m in methods:
                ok=[s for s in seeds if (s,m,interval) in ix]
                val=[float(ix[s,m,interval][key]) for s in ok]
                sums.append(dict(split=split,interval=interval,metric=metric,method=m,seeds=";".join(map(str,ok)),planned_n=len(seeds),
                                 **stats(val),status="complete" if len(ok)==len(seeds) else "incomplete_not_ranked"))
            for x,y,tag in [(plan.CANDIDATE,m,"candidate_comparison") for m in methods if m!=plan.CANDIDATE]+controls:
                ok=[s for s in seeds if (s,x,interval) in ix and (s,y,interval) in ix]
                v=[direction*(float(ix[s,x,interval][key])-float(ix[s,y,interval][key])) for s in ok]
                family="primary_sota" if split=="test" and metric=="macro_f1" and interval=="5-10" and x==plan.CANDIDATE and y in plan.SOTA else tag
                pairs.append(dict(split=split,interval=interval,metric=metric,method=x,reference=y,family=family,seeds=";".join(map(str,ok)),planned_n=len(seeds),**effects(v,len(seeds))))
                raw.extend(dict(split=split,interval=interval,metric=metric,method=x,reference=y,seed=s,favorable_difference=d) for s,d in zip(ok,v))
            quad=("MQAL-Full","Full-RMS","Full-FusionFirst-Fisher","Full-FusionFirst-RMS")
            ok=[s for s in seeds if all((s,m,interval) in ix for m in quad)]
            vals=[direction*sum(sign*float(ix[s,m,interval][key]) for m,sign in zip(quad,(1,-1,-1,1))) for s in ok]
            interactions.append(dict(split=split,interval=interval,metric=metric,interaction="morphology_x_fisher",seeds=";".join(map(str,ok)),planned_n=len(seeds),**effects(vals,len(seeds))))
    fam=[x for x in pairs if x["family"]=="primary_sota"]
    if len(fam)==4 and all(x["sign_p"]!="" for x in fam):
        mx=0.
        for i,x in enumerate(sorted(fam,key=lambda z:z["sign_p"])):
            mx=max(mx,min(1.,(4-i)*x["sign_p"]));x["holm_primary_p"]=mx
    return sums,pairs,raw,interactions

def per_budget(rows,split,seeds,methods):
    index={(int(x["seed"]),x["method"],int(x["label_pct"])):x for x in rows}
    if len(index)!=len(rows):raise ValueError("Duplicate budget rows")
    out=[]
    for m in methods:
        for budget in plan.BUDGETS:
            for metric in METRICS:
                ok=[s for s in seeds if (s,m,budget) in index]
                v=[float(index[s,m,budget][split+"_"+metric]) for s in ok]
                out.append(dict(split=split,method=m,budget=budget,metric=metric,planned_n=len(seeds),seeds=";".join(map(str,ok)),
                                **stats(v),status="complete" if len(ok)==len(seeds) else "incomplete_not_ranked"))
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cohort",choices=plan.COHORTS,default="pal50");ap.add_argument("--reuse-pal50",action="store_true")
    ap.add_argument("--split",choices=("val","test"),default="val")
    ap.add_argument("--wandb-mode",choices=("disabled","offline","online"),default="disabled")
    ap.add_argument("--wandb-project",default="GrainSet-PAL52")
    args=ap.parse_args();out=plan.output_dir(args.cohort,args.reuse_pal50)
    lock=json.loads((out/"provenance.json").read_text());seeds=lock["planned_seeds"];methods=lock["planned_methods"]
    prefix="test_" if args.split=="test" else ""
    if args.split=="test":
        c=json.loads((out/"evaluation_complete.json").read_text())
        if c["test_summary_sha256"]!=sha(out/"test_summary.csv") or c["test_integrated_sha256"]!=sha(out/"test_integrated.csv"):raise ValueError("Test report incomplete or changed")
    rows=read_csv(out/(prefix+"integrated.csv"))
    s,e,raw,i=summarize(rows,args.split,seeds,methods)
    arr=read_csv(out/(prefix+"summary.csv"))
    budget=per_budget(arr,args.split,seeds,methods)
    status="validation_development" if args.split=="val" else json.loads((out/"evaluation_lock.json").read_text())["status"]
    for name,records in [("method_summary",s),("paired_effects",e),("paired_seed_effects",raw),("factorial_interactions",i),("budget_summary",budget)]:
        for row in records:row["evaluation_status"]=status
        write(out/(args.split+"_"+name+".csv"),records)
    if args.split=="val":
        quota=[]
        for m in methods:
            for seed in seeds:
                rr=[x for x in arr if x["method"]==m and int(x["seed"])==seed]
                if not rr:continue
                q=sum(int(x["quantification_count"]) for x in rr); k=sum(int(x["query_count"]) for x in rr if int(x["label_pct"])>5)
                quota.append(dict(method=m,seed=seed,stages=len(rr),last_budget=max(int(x["label_pct"]) for x in rr),fisher_queries=q,
                                  new_queries=sum(int(x["query_count"]) for x in rr),post5_fisher_share=q/k if k else "",
                                  acquisition_seconds=sum(float(x["total_acquisition_seconds"]) for x in rr)))
        write(out/"val_quota_summary.csv",quota)
    if args.wandb_mode!="disabled":
        try:
            import wandb
            run=wandb.init(project=args.wandb_project,mode=args.wandb_mode,group=f"{out.name}/{args.cohort}",job_type=f"{args.split}_report",
                           name=f"{out.name}-{args.split}-report",dir=str(out),config=dict(evaluation_status=status,cohort=args.cohort))
            for name,records in [("method_summary",s),("paired_effects",e),("budget_summary",budget)]:
                cols=list(records[0]);table=wandb.Table(columns=cols,data=[[r.get(c) for c in cols] for r in records])
                run.log({f"{args.split}/{name}":table})
            run.finish()
        except Exception as exc:print("[WARN] W&B report failed; CSVs saved:",exc,flush=True)
    print("[REPORT]",status,"Positive difference=favorable; pointwise CI; Holm only frozen primary complete test family.",flush=True)
    for x in s:
        if x["metric"] in ("macro_f1","impurity_mae_pp_soft"):
            print(x["method"],x["interval"],x["metric"],x["mean"],x["sd"],x["n"],x["status"],flush=True)
    print("[NOTE] 5 paired seeds: exact two-sided sign test minimum p=0.0625. Do not claim statistical superiority from small differences.",flush=True)
if __name__=="__main__":main()
