#!/usr/bin/env python3
"""Explicitly opt into exploratory old-holdout evaluation only after full PAL55."""
import argparse,fcntl,hashlib,json
from pathlib import Path
import run_pal55 as r
import evaluate_pal52 as ev
import report_pal54 as prev_report

STATUS="reused_pal50_test_NOT_new_independent_confirmation"

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--acknowledge-reused-pal50-test",action="store_true",required=True)
    ap.parse_args()
    proto,base,src,ctx,data,test,device=r.load(False,allow_locked=True)
    digest=hashlib.sha256(json.dumps([list(test.paths),test.labels.tolist()],separators=(",",":")).encode()).hexdigest()
    dirs=(r.old.SOURCE,r.old.PAL53,r.old.OUT)
    oldlocks=[prev_report.verify_test(d) for d in dirs]
    r.require(all(x["status"]==STATUS and x["test_sha256"]==digest for x in oldlocks),"prior holdout mismatch")
    out=r.OUT
    with (out/".run.lock").open("a") as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        r.require(r.read(out/"provenance.json")==ctx,"PAL55 context drift")
        allrows=[]
        for seed in r.SEEDS:
            info=r.prefix(seed,proto,src,ctx,data)
            for method in r.METHODS:
                allrows.extend(r.verify_branch(seed,method,info,proto,ctx,data,device,full=True))
        f=out/"evaluation_lock.json"
        # Summary is a deterministic view, frozen before any test inference.
        if not f.exists():r.csv_write(out/"summary.csv",allrows)
        meta=dict(status=STATUS,test_sha256=digest,provenance_sha256=r.sha(out/"provenance.json"),
                  summary_sha256=r.sha(out/"summary.csv"),
                  prior_evaluation_lock_sha256={d.name:r.sha(d/"evaluation_lock.json") for d in dirs},
                  evaluator_sha256=r.sha(Path(__file__)),
                  interpretation="post-PAL54 exploratory, no independent confirmation")
        if f.exists():r.require(r.read(f)==meta,"PAL55 test lock drift")
        else:r.a.al.atomic_json(meta,f)
        done=out/"evaluation_complete.json"
        if done.exists():
            old=r.read(done)
            r.require(old["status"]=="complete" and old["test_summary_sha256"]==r.sha(out/"test_summary.csv"),
                      "test completion drift")
            print("[DONE] PAL55 test already complete");return
        rows=[]
        for row in allrows:
            seed=int(row["seed"]);method=row["method"];budget=int(row["label_pct"])
            sub=out/"test_artifacts"/f"seed_{seed}"/("shared_prefix" if budget==5 else method)/f"single_{budget}pct"
            metrics=ev.evaluate(Path(row["result_path"]),sub,test,proto,digest,device)
            rows.append(dict(seed=seed,method=method,label_pct=budget,labeled_count=int(row["labeled_count"]),
                result_path=row["result_path"],test_artifact_path=str(sub),origin=row["origin"],
                evaluation_status=STATUS,**{"test_"+k:v for k,v in metrics.items()}))
            r.csv_write(out/"test_summary.csv",rows)
            print("[TEST]",seed,method,budget,metrics["macro_f1"],flush=True)
        r.a.al.atomic_json(dict(status="complete",test_rows=len(rows),test_summary_sha256=r.sha(out/"test_summary.csv")),done)
    print("[DONE]",STATUS)

if __name__=="__main__":main()
