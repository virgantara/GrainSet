#!/usr/bin/env python3
"""PAL56 validation-only reports, seed-paired metrics and observed costs."""
from pathlib import Path
import csv,json,hashlib
import report_pal55 as stat
import pal56_ccma as j

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"runs/pal56_ccma_reuse"
REF=ROOT/"runs/pal55_conditional_reuse"
METHODS=j.METHODS
REF_METHODS=("PAL55-BADGE-Control","PAL55-BADGE-StaticQ","PAL55-BADGE-ConditionalQ")
STATUS="validation_development_post_PAL55"

def load_curves(folder,methods,seeds):
    rows=[];inputs={}
    for seed in seeds:
        for m in methods:
            branch=folder/f"seed_{seed}"/m
            f=branch/"curve.csv"
            if not f.exists():continue
            rec=stat.read(branch/"completion.json");stat.require(rec["curve_sha256"]==stat.sha(f),"curve checksum drift")
            rr=stat.csvread(f)
            bs=[int(x["label_pct"]) for x in rr]
            stat.require(bs==rec["completed_budgets"]==list(j.BUDGETS[:len(rr)]),"budget drift")
            stat.require(all(int(x["seed"])==seed and x["method"]==m for x in rr),"curve ID drift")
            experiment="PAL56" if folder==OUT else "PAL55"
            rows.extend(dict(x,experiment=experiment,evaluation_status=STATUS if experiment=="PAL56" else x.get("evaluation_status","validation")) for x in rr)
            inputs[str(f.relative_to(ROOT))]=stat.sha(f)
    return rows,inputs

def load():
    ctx=stat.read(OUT/"provenance.json")
    stat.require(ctx["version"]==j.VERSION and ctx["planned_methods"]==list(METHODS),"version drift")
    rows,inputs=load_curves(OUT,METHODS,j.SEEDS)
    stat.require(rows,"PAL56 curve missing")
    active=sorted({int(x["seed"]) for x in rows})
    if (REF/"provenance.json").exists():
        ref=stat.read(REF/"provenance.json")
        for k in ("manifest_sha256","cache_sha256","runtime","lock_sha256","pal54_sha256"):
            stat.require(ref[k]==ctx[k],"PAL55 cohort mismatch "+k)
        rr,ii=load_curves(REF,REF_METHODS,active)
        by_seed={int(x["seed"]):x for x in rows if int(x["label_pct"])==5}
        for row in rr:
            if int(row["label_pct"])==5:
                p=by_seed[int(row["seed"])]
                stat.require(p["result_path"]==row["result_path"] and all(float(p["val_"+m])==float(row["val_"+m]) for m in stat.METRICS),"different shared prefix")
        rows+=rr;inputs.update(ii)
        inputs[str((REF/"provenance.json").relative_to(ROOT))]=stat.sha(REF/"provenance.json")
    return rows,inputs

def build(rows):
    raw,groups=stat.integrate(rows,"val")
    idx={(int(x["seed"]),x["method"],x["interval"]):x for x in raw}
    methods=list(dict.fromkeys(x["method"] for x in rows))
    sums=[];pairs=[];seed_effects=[];budget=[];cost=[]
    contrasts=[(METHODS[1],METHODS[0],"quantification_disagreement"),(METHODS[2],METHODS[1],"diversity_mechanism")]
    contrasts.extend((m,n,"matched_prefix_reference") for m in METHODS for n in REF_METHODS if n in methods)
    for lo,hi in stat.INTERVALS:
        iv=f"{lo}-{hi}"
        for metric in stat.METRICS:
            key="nAULC_"+metric; direction=-1 if any(s in metric for s in ("mae","brier","ece")) else 1
            for m in methods:
                ss=[s for s in j.SEEDS if (s,m,iv) in idx and key in idx[s,m,iv]]
                if ss:sums.append(dict(method=m,interval=iv,metric=metric,seeds=";".join(map(str,ss)),planned_n=5,
                                        status="complete" if len(ss)==5 else "partial",**stat.stat([idx[s,m,iv][key] for s in ss])))
            for m,n,tag in contrasts:
                ss=[s for s in j.SEEDS if all((s,v,iv) in idx and key in idx[s,v,iv] for v in (m,n))]
                if not ss:continue
                vals=[direction*(idx[s,m,iv][key]-idx[s,n,iv][key]) for s in ss]
                d=dict(method=m,reference=n,contrast=tag,interval=iv,metric=metric,planned_n=5)
                pairs.append(dict(d,seeds=";".join(map(str,ss)),status="complete" if len(ss)==5 else "partial",**stat.effects(vals)))
                seed_effects.extend(dict(d,seed=s,favorable_difference=v) for s,v in zip(ss,vals))
    for m in methods:
        for b in j.BUDGETS:
            for met in stat.METRICS:
                vals=[stat.fval(groups[s,m][b],"val_"+met) for s in j.SEEDS if (s,m) in groups and b in groups[s,m]]
                vals=[v for v in vals if v is not None]
                if vals:budget.append(dict(method=m,budget=b,metric=met,planned_n=5,**stat.stat(vals)))
        for end in j.BUDGETS[1:]:
            bs=[b for b in j.BUDGETS if b<=end]
            for metric in stat.COSTS:
                vals=[]
                for s in j.SEEDS:
                    d=groups.get((s,m),{})
                    if all(b in d for b in bs):
                        keys=stat.COSTS[:-1] if metric=="trajectory_seconds" else (metric,)
                        vs=[stat.fval(d[b],k) for b in bs for k in keys]
                        if all(v is not None for v in vs):vals.append(sum(vs))
                if vals:cost.append(dict(method=m,end_budget=end,metric=metric,planned_n=5,**stat.stat(vals)))
    return dict(combined_summary=rows,combined_integrated=raw,method_summary=sums,
                paired_effects=pairs,paired_seed_effects=seed_effects,budget_summary=budget,cost_summary=cost)

def main():
    rows,inputs=load();out=OUT/"comparison";out.mkdir(exist_ok=True)
    tables=build(rows)
    for name,rr in tables.items():
        if rr:stat.write(out/(name+".csv"),rr)
    (out/"report_provenance.json").write_text(json.dumps(dict(status=STATUS,inputs_sha256=inputs,
        note="Positive paired difference favors first method. Partial cohort not a final ranking. Teacher training charged per trajectory; historical PAL55 has no teacher."),indent=2))
    print("[REPORT]",out)
    for m in tables["method_summary"]:
        if m["interval"]=="5-40" and m["metric"] in ("macro_f1","impurity_mae_pp_soft"):
            print(m["method"],m["metric"],m["n"],m["mean"],m["sd"])
if __name__=="__main__":main()
