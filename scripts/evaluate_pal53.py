#!/usr/bin/env python3
"""Evaluate PAL53 only on exactly the holdout already locked in PAL52."""
import argparse,fcntl,hashlib,json
from pathlib import Path
import numpy as np
import run_pal53 as r
import evaluate_pal52 as ev
p,a=r.p,r.a
def verify_eval(directory):
    lock=r.read(directory/"evaluation_lock.json");done=r.read(directory/"evaluation_complete.json")
    r.require(done["status"]=="complete","Evaluation incomplete")
    for n in ("test_summary","test_integrated"):r.require(done[n+"_sha256"]==r.sha(directory/(n+".csv")),"Test report changed")
    r.require(lock["provenance_sha256"]==r.sha(directory/"provenance.json") and lock["summary_sha256"]==r.sha(directory/"summary.csv"),"Test input drift")
    return lock
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--reference",choices=("reuse","rerun","fresh"),default="reuse")
    ap.add_argument("--fresh-test-manifest",type=Path);ap.add_argument("--attest-group-independent",action="store_true")
    ap.add_argument("--acknowledge-reused-pal50-test",action="store_true");args=ap.parse_args()
    source,out,seeds,proto,ctx,data,old,device=r.load(args.reference,False,allow_locked=True)
    oldlock=verify_eval(source);status=oldlock["status"]
    if status=="fresh_holdout_user_attested_group_independent":
        r.require(args.fresh_test_manifest and args.attest_group_independent,"Provide same fresh manifest and attest group independence")
        test=ev.fresh_manifest(args.fresh_test_manifest,old,data)
        payload=[list(test.paths),test.labels.tolist(),[r.sha(Path(x)) for x in test.paths]]
    else:
        r.require(status=="reused_pal50_test_NOT_new_independent_confirmation" and args.acknowledge_reused_pal50_test and not args.fresh_test_manifest,"Explicit reused-test acknowledgement required")
        test=old;payload=[list(test.paths),test.labels.tolist()]
    digest=hashlib.sha256(json.dumps(payload,separators=(",",":")).encode()).hexdigest()
    r.require(digest==oldlock["test_sha256"],"Test manifest differs from PAL52")
    with (out/".run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        r.require(r.read(out/"provenance.json")==ctx,"PAL53 provenance mismatch")
        for seed in seeds:
            initial=a.base.initial_ids(len(data["rgb"][0]),seed)
            for m in r.METHODS:
                branch=out/f"seed_{seed}"/m
                c=r.ref.validate_completion(branch,seed,m)
                r.require(c["completed_budgets"]==list(r.BUDGETS),"Finish every method and seed through 40%")
                rows=r.ref.csv_read(branch/"curve.csv")
                r.require([int(x["label_pct"]) for x in rows]==list(r.BUDGETS),"Curve mismatch")
                r.ref.verify_rows(rows,seed,initial,ctx,proto,len(data["rgb"][0]))
                for row in rows:
                    b=int(row["label_pct"]);target=branch/f"single_{b}pct"/"target_rgb"
                    r.require(Path(row["result_path"])==target,"Wrong PAL53 checkpoint")
                    q=r.read(target.parent/"acquisition.json");meta=q["metadata"]
                    r.require(meta["method"]==m and meta["context"]==dict(ctx,case=m),"PAL53 method mismatch")
        # Freeze exact validation summary. On resume don't mutate a locked input.
        if not (out/"evaluation_lock.json").exists():p.summarize(out)
        meta=dict(status=status,test_sha256=digest,provenance_sha256=r.sha(out/"provenance.json"),summary_sha256=r.sha(out/"summary.csv"),
                  pal52_evaluation_lock_sha256=r.sha(source/"evaluation_lock.json"),evaluator_sha256=r.sha(Path(__file__)))
        f=out/"evaluation_lock.json"
        if f.exists():r.require(r.read(f)==meta,"PAL53 evaluation lock changed")
        else:a.al.atomic_json(meta,f)
        rows=[]
        for row in r.ref.csv_read(out/"summary.csv"):
            seed=int(row["seed"]);m=row["method"];b=int(row["label_pct"]);target=Path(row["result_path"])
            sub=out/"test_artifacts"/f"seed_{seed}"/m/f"single_{b}pct"
            metrics=ev.evaluate(target,sub,test,proto,digest,device)
            rows.append(dict(seed=seed,method=m,label_pct=b,labeled_count=int(row["labeled_count"]),result_path=str(target),
                             test_artifact_path=str(sub),origin="pal53_new",evaluation_status=status,**{"test_"+k:v for k,v in metrics.items()}))
            a.cr.csv_atomic(out/"test_summary.csv",rows);print("[TEST]",seed,m,b,metrics["macro_f1"],flush=True)
        integrated=[]
        for seed in seeds:
            for m in r.METHODS:
                rr={x["label_pct"]:x for x in rows if x["seed"]==seed and x["method"]==m}
                for end in (10,40):
                    bs=[x for x in r.BUDGETS if x<=end]
                    result=dict(seed=seed,method=m,interval=f"5-{end}",evaluation_status=status)
                    for k in a.cr.METRICS:
                        key=k.replace("val_","test_",1);y=np.asarray([rr[x][key] for x in bs])
                        result["nAULC_"+key]=float(np.sum(np.diff(bs)*(y[:-1]+y[1:])/2)/(end-5))
                    integrated.append(result)
        a.cr.csv_atomic(out/"test_integrated.csv",integrated)
        a.al.atomic_json(dict(status="complete",test_rows=len(rows),integrated_rows=len(integrated),test_summary_sha256=r.sha(out/"test_summary.csv"),
                              test_integrated_sha256=r.sha(out/"test_integrated.csv")),out/"evaluation_complete.json")
    print("[DONE]",status)
if __name__=="__main__":main()
