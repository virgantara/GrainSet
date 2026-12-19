#!/usr/bin/env python3
"""PAL53-C: join paired PAL52/PAL53, preserve the four-comparator primary family."""
import argparse,json
from pathlib import Path
import report_pal52 as report
import pal52_protocol as plan
ROOT=Path(__file__).resolve().parents[1]
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def read(p):return json.loads(p.read_text())
def check_test(directory):
    lock=read(directory/"evaluation_lock.json");done=read(directory/"evaluation_complete.json")
    require(done["status"]=="complete","Incomplete test")
    for n in ("test_summary","test_integrated"):require(done[n+"_sha256"]==report.sha(directory/(n+".csv")),"Test digest mismatch")
    require(lock["provenance_sha256"]==report.sha(directory/"provenance.json") and lock["summary_sha256"]==report.sha(directory/"summary.csv"),"Test inputs changed")
    return lock
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--reference",choices=("reuse","rerun","fresh"),default="reuse");ap.add_argument("--split",choices=("val","test"),default="val");args=ap.parse_args()
    src=plan.output_dir("fresh" if args.reference=="fresh" else "pal50",args.reference=="reuse");out=ROOT/"runs"/("pal53_extra_"+args.reference)
    old=read(src/"provenance.json");new=read(out/"provenance.json")
    require(new["reference_provenance_sha256"]==report.sha(src/"provenance.json") and new["reference_path"]==str(src),"Wrong PAL52 provenance")
    for k in ("candidate","planned_seeds","planned_budgets","runtime","manifest_sha256","cache_sha256","lock_sha256"):
        require(old[k]==new[k],f"Cohort mismatch: {k}")
    status="validation_only"
    if args.split=="test":
        x,y=check_test(src),check_test(out)
        require(x["test_sha256"]==y["test_sha256"] and x["status"]==y["status"] and y["pal52_evaluation_lock_sha256"]==report.sha(src/"evaluation_lock.json"),"Non-identical holdout")
        status=x["status"]
    pre="test_" if args.split=="test" else "";seeds=old["planned_seeds"];methods=old["planned_methods"]+new["planned_methods"]
    merged={}
    for name in ("summary","integrated"):
        rows=[]
        for origin,directory,prov in (("PAL52",src,old),("PAL53",out,new)):
            for row in report.read_csv(directory/(pre+name+".csv")):
                require(int(row["seed"]) in seeds and row["method"] in prov["planned_methods"],"Unplanned row")
                rows.append(dict(row,experiment=origin))
        merged[name]=rows
    s,e,raw,i=report.summarize(merged["integrated"],args.split,seeds,methods)
    for row in e:
        if row["reference"] in new["planned_methods"]:row["family"]="supplemental_post_PAL52";row["holm_primary_p"]=""
    budget=report.per_budget(merged["summary"],args.split,seeds,methods)
    dest=out/"comparison";dest.mkdir(exist_ok=True)
    for name,rows in [("method_summary",s),("paired_effects",e),("paired_seed_effects",raw),("factorial_interactions",i),("budget_summary",budget),
                      ("combined_summary",merged["summary"]),("combined_integrated",merged["integrated"])]:
        for row in rows:row["evaluation_status"]=status
        report.write(dest/(args.split+"_"+name+".csv"),rows)
    receipt=dict(status=status,reference=str(src),seeds=seeds,methods=methods,
                 pal52_provenance_sha256=report.sha(src/"provenance.json"),pal53_provenance_sha256=report.sha(out/"provenance.json"),
                 inputs={str(d/(pre+n+".csv")):report.sha(d/(pre+n+".csv")) for d in (src,out) for n in ("summary","integrated")},
                 caveat="BADGE/CoreSet supplemental comparisons; original four-method primary Holm family unchanged. Incomplete trajectories are not ranked.")
    (dest/(args.split+"_report_receipt.json")).write_text(json.dumps(receipt,indent=2)+"\n")
    print("[DONE]",dest,status)
if __name__=="__main__":main()
