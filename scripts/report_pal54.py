#!/usr/bin/env python3
"""PAL54 exploratory comparison, paired seeds; no primary-superiority claim."""
import argparse,json
from pathlib import Path
import report_pal52 as rep
import pal54_joint as j
ROOT=Path(__file__).resolve().parents[1]
SOURCES=(ROOT/"runs/pal52_final_reuse",ROOT/"runs/pal53_extra_reuse",ROOT/"runs/pal54_joint_reuse")

def require(x,m):
    if not x:raise ValueError(m)

def read(f):return json.loads(f.read_text())

def verify_test(directory):
    lock=read(directory/"evaluation_lock.json");done=read(directory/"evaluation_complete.json")
    require(done["status"]=="complete","Incomplete test")
    for n in ("test_summary","test_integrated"):
        require(done[n+"_sha256"]==rep.sha(directory/(n+".csv")),"Test digest mismatch")
    require(lock["provenance_sha256"]==rep.sha(directory/"provenance.json") and
            lock["summary_sha256"]==rep.sha(directory/"summary.csv"),"Test input drift")
    return lock

def summarize(rows,split,methods,seeds):
    ix={(int(x["seed"]),x["method"],x["interval"]):x for x in rows}
    require(len(ix)==len(rows),"Duplicate integrated rows")
    pairs=[];raw=[];sums=[]
    controls=[(j.METHODS[1],j.METHODS[0],"fusion_representation"),(j.METHODS[2],j.METHODS[1],"fisher_quota"),
              (j.CANDIDATE,j.METHODS[1],"joint_quantification_vs_no_quantification"),
              (j.CANDIDATE,j.METHODS[2],"joint_vs_separate_quota"),(j.METHODS[0],"BADGE","early_morph_plus_sampler_implementation"),
              (j.METHODS[2],"MQAL-Decay","BADGE_instead_of_RankedMS")]
    for interval in ("5-10","5-40"):
        for metric in (*rep.METRICS,*((rep.COST,) if split=="val" else ())):
            key=metric if metric==rep.COST else f"nAULC_{split}_{metric}"
            direction=-1 if metric==rep.COST or any(x in metric for x in ("mae","brier","ece")) else 1
            for m in methods:
                ok=[s for s in seeds if (s,m,interval) in ix]
                vals=[float(ix[s,m,interval][key]) for s in ok]
                sums.append(dict(split=split,interval=interval,metric=metric,method=m,seeds=";".join(map(str,ok)),planned_n=len(seeds),
                    **rep.stats(vals),status="complete" if len(ok)==len(seeds) else "incomplete_not_ranked"))
            for x,y,tag in [(j.CANDIDATE,m,"exploratory_comparison") for m in methods if m!=j.CANDIDATE]+controls:
                if x not in methods or y not in methods:continue
                ok=[s for s in seeds if (s,x,interval) in ix and (s,y,interval) in ix]
                v=[direction*(float(ix[s,x,interval][key])-float(ix[s,y,interval][key])) for s in ok]
                d=dict(split=split,interval=interval,metric=metric,method=x,reference=y,contrast=tag)
                pairs.append(dict(d,seeds=";".join(map(str,ok)),planned_n=len(seeds),**rep.effects(v,len(seeds))))
                raw.extend(dict(d,seed=s,favorable_difference=z) for s,z in zip(ok,v))
    return sums,pairs,raw

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--split",choices=("val","test"),default="val");args=ap.parse_args()
    dirs=SOURCES;prov=[read(d/"provenance.json") for d in dirs];seeds=list(j.SEEDS)
    require(prov[1]["reference_provenance_sha256"]==rep.sha(dirs[0]/"provenance.json") and
            prov[2]["pal52_sha256"]==rep.sha(dirs[0]/"provenance.json") and prov[2]["pal53_sha256"]==rep.sha(dirs[1]/"provenance.json"),"Wrong reference lineage")
    for p in prov:
        require(p["planned_seeds"]==seeds and p["planned_budgets"]==list(j.BUDGETS),"Mismatched plan")
        for key in ("runtime","manifest_sha256","cache_sha256","lock_sha256"):require(p[key]==prov[0][key],"Mismatched "+key)
    status="validation_development_post_PAL53"
    if args.split=="test":
        locks=[verify_test(d) for d in dirs]
        status="reused_pal50_test_NOT_new_independent_confirmation"
        require(all(l["status"]==status and l["test_sha256"]==locks[0]["test_sha256"] for l in locks),"Different holdouts")
        require(locks[2]["pal52_evaluation_lock_sha256"]==rep.sha(dirs[0]/"evaluation_lock.json") and
                locks[2]["pal53_evaluation_lock_sha256"]==rep.sha(dirs[1]/"evaluation_lock.json"),"Evaluation lineage changed")
    pre="test_" if args.split=="test" else ""
    methods=[m for p in prov for m in p["planned_methods"]];require(len(set(methods))==len(methods),"Duplicate method")
    merged={};inputs={}
    for n in ("summary","integrated"):
        rows=[]
        for i,(d,p) in enumerate(zip(dirs,prov),52):
            f=d/(pre+n+".csv");inputs[str(f)]=rep.sha(f)
            for row in rep.read_csv(f):
                require(int(row["seed"]) in seeds and row["method"] in p["planned_methods"],"Unplanned row")
                rows.append(dict(row,experiment=f"PAL{i}"))
        merged[n]=rows
    sums,pairs,raw=summarize(merged["integrated"],args.split,methods,seeds)
    budget=rep.per_budget(merged["summary"],args.split,seeds,methods)
    out=dirs[-1]/"comparison";out.mkdir(exist_ok=True)
    for n,rows in (("method_summary",sums),("paired_effects",pairs),("paired_seed_effects",raw),("budget_summary",budget),
                  ("combined_summary",merged["summary"]),("combined_integrated",merged["integrated"])):
        for row in rows:row["evaluation_status"]=status
        rep.write(out/(args.split+"_"+n+".csv"),rows)
    (out/(args.split+"_report_receipt.json")).write_text(json.dumps(dict(status=status,methods=methods,seeds=seeds,inputs=inputs,
        interpretation="Exploratory after inspecting PAL53 test. Pointwise intervals; incomplete methods not ranked; paired sign p descriptive; no primary Holm family."),indent=2)+"\n")
    for row in sums:
        if row["metric"] in ("macro_f1","impurity_mae_pp_soft"):
            print(row["method"],row["interval"],row["metric"],row["mean"],row["sd"],row["n"],row["status"])
    print("[DONE]",out,status)
if __name__=="__main__":main()
