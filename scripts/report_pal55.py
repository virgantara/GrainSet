#!/usr/bin/env python3
"""PAL55 learning curves, paired contrasts, and costs; pilot-aware, no rankings."""
import argparse,csv,hashlib,json,math,statistics
from pathlib import Path
import numpy as np
from scipy.stats import t
import pal55_conditional as j

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"runs/pal55_conditional_reuse"
HISTORY=(ROOT/"runs/pal52_final_reuse",ROOT/"runs/pal53_extra_reuse",ROOT/"runs/pal54_joint_reuse")
METRICS=("macro_f1","top1","balanced_accuracy","recall_im","impurity_mae_pp_soft","impurity_mae_pp_hard",
         "im_brier","im_ece_pp","multiclass_ece_pp")
INTERVALS=((5,10),(5,20),(10,20),(5,30),(10,30),(5,40),(10,40))
COSTS=("total_acquisition_seconds","training_seconds","warmup_seconds","aux_training_seconds","trajectory_seconds")
STATUS={"val":"validation_development_post_PAL54","test":"reused_pal50_test_NOT_new_independent_confirmation"}

def require(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def csvread(p):
    with p.open(newline="") as f:return list(csv.DictReader(f))
def write(p,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for x in rows for k in x))
    tmp=p.with_suffix(p.suffix+".tmp")
    with tmp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    tmp.replace(p)
def stat(vals):
    return dict(n=len(vals),mean=statistics.mean(vals) if vals else "",
                sd=statistics.stdev(vals) if len(vals)>1 else "")
def effects(vals):
    d=stat(vals);w=sum(x>1e-12 for x in vals);l=sum(x< -1e-12 for x in vals);n=w+l
    p=min(1.,2*sum(math.comb(n,k) for k in range(min(w,l)+1))/2**n) if n else 1.
    lo=hi=""
    if len(vals)>1:
        m=d["mean"];h=float(t.ppf(.975,len(vals)-1))*d["sd"]/math.sqrt(len(vals));lo=m-h;hi=m+h
    return dict(d,wins=w,losses=l,ties=len(vals)-w-l,sign_p=p,ci95_low=lo,ci95_high=hi)
def fval(row,key):
    x=row.get(key,"")
    if x in ("",None):return None
    v=float(x);require(math.isfinite(v),"nonfinite metric "+key);return v
def integrate(rows,split):
    groups={}
    for row in rows:
        key=(int(row["seed"]),row["method"]);b=int(row["label_pct"])
        require(b not in groups.setdefault(key,{}),"duplicate curve point")
        groups[key][b]=row
    integrated=[]
    for (s,m),d in groups.items():
        for b0,b1 in INTERVALS:
            bs=[b for b in j.BUDGETS if b0<=b<=b1]
            if not all(b in d for b in bs):continue
            r=dict(seed=s,method=m,interval=f"{b0}-{b1}",experiment=d[bs[0]]["experiment"])
            for metric in METRICS:
                y=[fval(d[b],split+"_"+metric) for b in bs]
                if all(x is not None for x in y):
                    y=np.asarray(y);r["nAULC_"+metric]=float(np.sum(np.diff(bs)*(y[:-1]+y[1:])/2)/(b1-b0))
            integrated.append(r)
    return integrated,groups

def load(split):
    pre="test_" if split=="test" else ""
    rows=[];inputs={};ctx=read(OUT/"provenance.json")
    require(ctx["planned_seeds"]==list(j.SEEDS) and ctx["planned_methods"]==list(j.METHODS),"PAL55 plan drift")
    for d,key in zip(HISTORY,("pal52_sha256","pal53_sha256","pal54_sha256")):
        require(ctx[key]==sha(d/"provenance.json"),"prior provenance drift")
    locks=[]
    for i,d in enumerate((*HISTORY,OUT),52):
        source=d/(pre+"summary.csv");prov=read(d/"provenance.json")
        for k in ("runtime","manifest_sha256","cache_sha256","lock_sha256"):
            require(prov[k]==ctx[k],"cohort drift "+k)
        if split=="test":
            lock=read(d/"evaluation_lock.json");done=read(d/"evaluation_complete.json")
            require(lock["status"]==STATUS["test"] and done["status"]=="complete"
                    and lock["provenance_sha256"]==sha(d/"provenance.json")
                    and lock["summary_sha256"]==sha(d/"summary.csv")
                    and done["test_summary_sha256"]==sha(source),"unverified test result")
            locks.append(lock["test_sha256"])
            require(len(set(locks))==1,"different test holdout")
        if d==OUT and split=="val":
            # Use authoritative stage receipts rather than stale derived summary after interruption.
            stage_rows=[]
            for s in j.SEEDS:
                for m in j.METHODS:
                    branch=OUT/f"seed_{s}"/m;curve=branch/"curve.csv";completion=branch/"completion.json"
                    if not curve.exists():continue
                    rec=read(completion)
                    require(rec["curve_sha256"]==sha(curve),"curve checksum drift")
                    rr=csvread(curve)
                    require([int(x["label_pct"]) for x in rr]==rec["completed_budgets"],"curve budget drift")
                    stage_rows.extend(rr);inputs[str(curve)]=sha(curve)
            data=stage_rows
        else:
            data=csvread(source);inputs[str(source)]=sha(source)
        for row in data:
            require(row["method"] in prov["planned_methods"] and int(row["seed"]) in j.SEEDS,"unexpected row")
            rows.append(dict(row,experiment="PAL"+str(i),evaluation_status=STATUS[split]))
    return rows,inputs

def build(rows,split):
    raw,groups=integrate(rows,split)
    ix={(int(x["seed"]),x["method"],x["interval"]):x for x in raw}
    methods=list(dict.fromkeys(x["method"] for x in rows))
    summaries=[];pairs=[];pair_seed=[];budgets=[];costs=[]
    active_seeds=sorted({int(x["seed"]) for x in rows if x["method"] in j.METHODS})
    contrasts=[(j.METHODS[1],j.METHODS[0],"static_vs_original"),
               (j.CANDIDATE,j.METHODS[0],"conditional_vs_original"),
               (j.CANDIDATE,j.METHODS[1],"conditional_vs_static")]
    contrasts.extend((j.CANDIDATE,m,"historical_exploratory") for m in
                     ("BADGE","Morph-RGB-BADGE","Morph-Fusion-BADGE","MQAL++","MQAL-Decay","Full-RMS") if m in methods)
    for lo,hi in INTERVALS:
        interval=f"{lo}-{hi}"
        for metric in METRICS:
            key="nAULC_"+metric;direction=-1 if any(x in metric for x in ("mae","brier","ece")) else 1
            for m in methods:
                ss=[s for s in j.SEEDS if (s,m,interval) in ix and key in ix[s,m,interval]]
                if not ss:continue
                summaries.append(dict(split=split,interval=interval,metric=metric,method=m,
                    planned_n=len(j.SEEDS),seeds=";".join(map(str,ss)),**stat([ix[s,m,interval][key] for s in ss]),
                    status="complete" if len(ss)==len(j.SEEDS) else "incomplete_not_ranked"))
            for m,n,tag in contrasts:
                ss=[s for s in active_seeds if (s,m,interval) in ix and (s,n,interval) in ix and key in ix[s,m,interval] and key in ix[s,n,interval]]
                if not ss:continue
                vals=[direction*(ix[s,m,interval][key]-ix[s,n,interval][key]) for s in ss]
                d=dict(split=split,interval=interval,metric=metric,method=m,reference=n,contrast=tag,
                       planned_n=len(j.SEEDS))
                pairs.append(dict(d,seeds=";".join(map(str,ss)),**effects(vals),
                                  status="complete" if len(ss)==len(j.SEEDS) else "incomplete_not_ranked"))
                pair_seed.extend(dict(d,seed=s,favorable_difference=v) for s,v in zip(ss,vals))
    for m in methods:
        for b in j.BUDGETS:
            for metric in METRICS:
                vals=[v for s in j.SEEDS if (s,m) in groups and b in groups[s,m]
                      for v in [fval(groups[s,m][b],split+"_"+metric)] if v is not None]
                if vals:budgets.append(dict(method=m,budget=b,metric=metric,planned_n=len(j.SEEDS),**stat(vals),
                                            status="complete" if len(vals)==len(j.SEEDS) else "incomplete_not_ranked"))
        if split=="val":
            for end in j.BUDGETS[1:]:
                bs=[b for b in j.BUDGETS if b<=end]
                for key in COSTS:
                    vals=[]
                    for s in j.SEEDS:
                        d=groups.get((s,m),{})
                        if not all(b in d for b in bs):continue
                        # Total only if all inputs exist; never silently impute missing.
                        keys=COSTS[:-1] if key=="trajectory_seconds" else (key,)
                        v=[fval(d[b],k) for b in bs for k in keys]
                        if all(x is not None for x in v):vals.append(sum(v))
                    if vals:costs.append(dict(method=m,end_budget=end,metric=key,planned_n=len(j.SEEDS),**stat(vals),
                                             status="complete" if len(vals)==len(j.SEEDS) else "incomplete_not_ranked"))
    return {"combined_summary":rows,"combined_integrated":raw,"method_summary":summaries,"paired_effects":pairs,
            "paired_seed_effects":pair_seed,"budget_summary":budgets,"cost_summary":costs}

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--split",choices=("val","test"),default="val")
    args=ap.parse_args();rows,inputs=load(args.split);tables=build(rows,args.split)
    out=OUT/"comparison";out.mkdir(exist_ok=True)
    for n,rs in tables.items():
        for row in rs:row["evaluation_status"]=STATUS[args.split]
        if rs:write(out/(args.split+"_"+n+".csv"),rs)
    (out/(args.split+"_report_receipt.json")).write_text(json.dumps(dict(status=STATUS[args.split],inputs=inputs,
        interpretation="Exploratory paired contrasts; incomplete cohorts not ranked; no global superiority or significance claim. Exact sign p descriptive."),indent=2)+"\n")
    for row in tables["method_summary"]:
        if row["method"] in j.METHODS and row["metric"] in ("macro_f1","impurity_mae_pp_soft"):
            print(row["method"],row["interval"],row["metric"],row["mean"],row["n"],row["status"])
    print("[DONE]",out,STATUS[args.split])
if __name__=="__main__":main()
