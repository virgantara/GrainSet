#!/usr/bin/env python3
"""Frozen PAL54 evaluation on exactly the PAL52/PAL53 reused holdout."""
import argparse,fcntl,hashlib,json
from pathlib import Path
import numpy as np
import run_pal54 as r
import evaluate_pal52 as ev
import evaluate_pal53 as prior
p,a=r.p,r.a

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--acknowledge-reused-pal50-test",action="store_true",required=True)
    args=ap.parse_args()
    proto,base,src,ctx,data,test,device=r.load(False,allow_locked=True)
    oldlock=prior.verify_eval(r.SOURCE);extra=prior.verify_eval(r.PAL53)
    status="reused_pal50_test_NOT_new_independent_confirmation"
    digest=hashlib.sha256(json.dumps([list(test.paths),test.labels.tolist()],separators=(",",":")).encode()).hexdigest()
    r.require(oldlock["status"]==extra["status"]==status and oldlock["test_sha256"]==extra["test_sha256"]==digest and
              extra["pal52_evaluation_lock_sha256"]==r.sha(r.SOURCE/"evaluation_lock.json"),"Prior test locks differ")
    out=r.OUT
    with (out/".run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        r.require(r.read(out/"provenance.json")==ctx,"PAL54 provenance mismatch")
        for seed in r.SEEDS:
            for method in r.METHODS:
                branch=out/f"seed_{seed}"/method
                c=r.ref.validate_completion(branch,seed,method)
                r.require(c["completed_budgets"]==list(r.BUDGETS),"Finish all branches through 40% first")
                rows=r.ref.csv_read(branch/"curve.csv")
                r.require([int(x["label_pct"]) for x in rows]==list(r.BUDGETS),"Incomplete curve")
                r.verify_branch(seed,method,rows,proto,src,ctx,data)
        f=out/"evaluation_lock.json"
        if not f.exists():p.summarize(out)
        meta=dict(status=status,test_sha256=digest,provenance_sha256=r.sha(out/"provenance.json"),
                  summary_sha256=r.sha(out/"summary.csv"),pal52_evaluation_lock_sha256=r.sha(r.SOURCE/"evaluation_lock.json"),
                  pal53_evaluation_lock_sha256=r.sha(r.PAL53/"evaluation_lock.json"),evaluator_sha256=r.sha(Path(__file__)),
                  interpretation="post-PAL53 exploratory; not independent confirmation")
        if f.exists():r.require(r.read(f)==meta,"PAL54 test lock changed")
        else:a.al.atomic_json(meta,f)
        rows=[]
        for row in r.ref.csv_read(out/"summary.csv"):
            seed=int(row["seed"]);method=row["method"];budget=int(row["label_pct"]);target=Path(row["result_path"])
            # Share the 5% test evaluation (same exact checkpoint).
            sub=out/"test_artifacts"/f"seed_{seed}"/("shared_prefix" if budget==5 else method)/f"single_{budget}pct"
            metrics=ev.evaluate(target,sub,test,proto,digest,device)
            rows.append(dict(seed=seed,method=method,label_pct=budget,labeled_count=int(row["labeled_count"]),
                result_path=str(target),test_artifact_path=str(sub),origin=row["origin"],evaluation_status=status,**{"test_"+k:v for k,v in metrics.items()}))
            a.cr.csv_atomic(out/"test_summary.csv",rows);print("[TEST]",seed,method,budget,metrics["macro_f1"],flush=True)
        integrated=[]
        for seed in r.SEEDS:
            for method in r.METHODS:
                rr={x["label_pct"]:x for x in rows if x["seed"]==seed and x["method"]==method}
                for end in (10,40):
                    bs=[x for x in r.BUDGETS if x<=end]
                    result=dict(seed=seed,method=method,interval=f"5-{end}",evaluation_status=status)
                    for key in a.cr.METRICS:
                        k=key.replace("val_","test_",1);y=np.array([rr[x][k] for x in bs])
                        result["nAULC_"+k]=float(np.sum(np.diff(bs)*(y[:-1]+y[1:])/2)/(end-5))
                    integrated.append(result)
        a.cr.csv_atomic(out/"test_integrated.csv",integrated)
        a.al.atomic_json(dict(status="complete",test_rows=len(rows),integrated_rows=len(integrated),
            test_summary_sha256=r.sha(out/"test_summary.csv"),test_integrated_sha256=r.sha(out/"test_integrated.csv")),out/"evaluation_complete.json")
    print("[DONE]",status)
if __name__=="__main__":main()
