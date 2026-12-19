#!/usr/bin/env python3
"""Frozen PAL52 test evaluator; never changes PAL50 checkpoint directories."""
from __future__ import annotations
import argparse,fcntl,hashlib,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import pal52_protocol as plan
import run_pal52 as r
p=r.p;a=r.a;ROOT=r.ROOT

def fresh_manifest(file,old,data):
    from al.data import Manifest
    paths=[];ys=[]
    for n,line in enumerate(file.read_text().splitlines(),1):
        if not line.strip() or line.lstrip().startswith("#"):continue
        try:
            pp,y=line.rsplit(maxsplit=1);path=Path(pp).expanduser()
            if not path.is_absolute():path=file.parent/path
            paths.append(str(path.resolve()));ys.append(int(y))
        except Exception as exc:raise ValueError(f"Invalid manifest row {n}") from exc
    r.require(len(paths)==len(set(paths)) and all(Path(x).is_file() for x in paths),"Duplicate/missing fresh images")
    r.require(set(ys)==set(range(8)),"Fresh test must contain all eight classes")
    known={str(Path(x).resolve()) for m in (data["rgb"][0],data["rgb"][1],old) for x in m.paths}
    r.require(not known.intersection(paths),"Fresh holdout overlaps existing split by path")
    # Exact content duplicate test on fresh files vs old splits is also needed.
    # Stream SHA256; grouping by physical seed/specimen/lot must be attested by user.
    hashes=set()
    for x in paths:
        h=r.sha(Path(x));r.require(h not in hashes,"Duplicate fresh image content");hashes.add(h)
    for x in known:r.require(r.sha(Path(x)) not in hashes,"Fresh content duplicates an existing split")
    return Manifest(tuple(paths),np.asarray(ys,dtype=np.int64))

def evaluate(target,out,test,proto,digest,device):
    binding=a.parent_binding(target);meta=dict(checkpoint=binding,test_manifest_sha256=digest,protocol=proto,evaluator_sha256=r.sha(Path(__file__)))
    out.mkdir(parents=True,exist_ok=True);f=out/"test_result.json"
    if f.exists():
        saved=r.read(f);r.require(saved["binding"]==meta,"Test artifact binding changed")
        for n,h in saved["artifacts"].items():a.cr.verify_hash(out/n,h)
        return saved["metrics"]
    r.require(r.read(target/"result.json")["config"]["pal48_variant"]=="rgb","Unexpected test architecture")
    model=a.p47.make_model(a.al,"rgb",proto["backend"],False).to(device);a.al.load_weights(model,target/"best.pt",device)
    _,tf=a.al.make_transforms(proto["image_size"]);args=SimpleNamespace(**proto,workers=0)
    m=a.al.evaluate_and_save(model,test,tf,args,device,out,"test",2026)
    with np.load(out/"test_predictions.npz",allow_pickle=False) as z:
        r.require(np.array_equal(z["y_true"],test.labels) and np.array_equal(z["paths"],test.paths),"Test manifest order mismatch")
        m.update(a.calibration(z["y_true"],z["probabilities"]))
    a.al.atomic_json(dict(binding=meta,metrics=m,artifacts={n:r.sha(out/n) for n in ("test_predictions.npz","test_metrics.json","test_confusion.csv")}),f)
    del model;torch.cuda.empty_cache()
    return m

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cohort",choices=plan.COHORTS,default="pal50")
    ap.add_argument("--reuse-pal50",action="store_true")
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--fresh-test-manifest",type=Path)
    group.add_argument("--acknowledge-reused-pal50-test",action="store_true")
    ap.add_argument("--attest-group-independent",action="store_true",help="Required for fresh holdout: no shared specimen/lot/group with prior data.")
    ap.add_argument("--allow-incomplete-typiclust",action="store_true",help="Explicitly allow documented original selector failures; incomplete rows not ranked")
    args=ap.parse_args()
    out=plan.output_dir(args.cohort,args.reuse_pal50); proto,base,data,old,device=p.setup(False)
    ctx=r.freeze(proto,base,args.cohort,args.reuse_pal50);r.require(r.read(out/"provenance.json")==ctx,"Frozen provenance changed")
    if args.fresh_test_manifest:
        r.require(args.attest_group_independent,"Fresh test requires group/lot/specimen disjointness attestation")
        test=fresh_manifest(args.fresh_test_manifest,old,data);status="fresh_holdout_user_attested_group_independent"
    else:test=old;status="reused_pal50_test_NOT_new_independent_confirmation"
    payload=[list(test.paths),test.labels.tolist()]
    if args.fresh_test_manifest:payload.append([r.sha(Path(x)) for x in test.paths])
    digest=hashlib.sha256(json.dumps(payload,separators=(",",":")).encode()).hexdigest()
    # The original locked bag protocol must be feasible on fresh holdout too.
    for size in proto["bag_sizes"]:
        for rate in proto["bag_rates"]:
            k=round(size*rate)
            r.require(int((test.labels==7).sum())>=k and int((test.labels!=7).sum())>=size-k,"Insufficient fresh test samples for locked bag protocol")
    with (out/".run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for seed in ctx["planned_seeds"]:
            initial=a.base.initial_ids(len(data["rgb"][0]),seed)
            for method in ctx["planned_methods"]:
                path=out/f"seed_{seed}"/method
                c=r.validate_completion(path,seed,method,args.allow_incomplete_typiclust)
                r.require(c["requested_budgets"]==list(plan.BUDGETS),f"Finish 40% first: {seed}/{method}")
                rows=r.csv_read(path/"curve.csv") if c["completed_budgets"] else []
                r.require([int(x["label_pct"]) for x in rows]==c["completed_budgets"],"Curve/completion mismatch")
                ev=r.verify_rows(rows,seed,initial,ctx,proto,len(data["rgb"][0]))
                receipt=path/"reuse_receipt.json"
                if args.reuse_pal50 and method in plan.REUSE_MAP and rows and all(x.get("origin")=="pal50_reused" for x in rows):
                    r.require(receipt.exists(),"Missing reused source receipt")
                if receipt.exists():r.require(r.read(receipt)["stages"]==ev,"Reused source changed after training")
                if method in plan.FRESH_PREFIX:
                    upstream,limit=plan.FRESH_PREFIX[method]
                    prefix={int(x["label_pct"]):x for x in r.csv_read(out/f"seed_{seed}"/upstream/"curve.csv")}
                    for row in rows:
                        budget=int(row["label_pct"])
                        if budget<=limit:r.require(row["result_path"]==prefix[budget]["result_path"],"Prefix is no longer identical")
                        else:
                            rho=plan.DECAY[budget] if method==plan.CANDIDATE else 0.
                            r.require(int(row["quantification_count"])==plan.expected_q(int(row["query_count"]),rho),"Frozen schedule mismatch")
        p.summarize(out)
        sources=r.csv_read(out/"summary.csv")
        # Freeze inputs before opening the test results. Training runner rejects future writes.
        meta=dict(test_sha256=digest,status=status,candidate=plan.CANDIDATE,
                  provenance_sha256=r.sha(out/"provenance.json"),summary_sha256=r.sha(out/"summary.csv"),
                  evaluator_sha256=r.sha(Path(__file__)),allow_incomplete_typiclust=args.allow_incomplete_typiclust)
        f=out/"evaluation_lock.json"
        if f.exists():r.require(r.read(f)==meta,"Evaluation already locked: do not switch test or training results")
        else:a.al.atomic_json(meta,f)
        rows=[];cache={}
        for row in sources:
            seed=int(row["seed"]);method=row["method"];budget=int(row["label_pct"]);target=Path(row["result_path"])
            # Evaluate shared paths exactly once, even for many logical methods.
            key=str(target.resolve())
            sub=out/"test_artifacts"/hashlib.sha256(key.encode()).hexdigest()[:24]
            if key not in cache:cache[key]=evaluate(target,sub,test,proto,digest,device)
            m=cache[key]
            rows.append(dict(seed=seed,method=method,label_pct=budget,labeled_count=int(row["labeled_count"]),result_path=str(target),
                             test_artifact_path=str(sub),origin=row.get("origin","pal52_new"),evaluation_status=status,**{"test_"+k:v for k,v in m.items()}))
            print("[TEST]",seed,method,budget,m["macro_f1"],flush=True)
            a.cr.csv_atomic(out/"test_summary.csv",rows)
        integrated=[]
        for seed,method in sorted({(x["seed"],x["method"]) for x in rows}):
            rr={x["label_pct"]:x for x in rows if x["seed"]==seed and x["method"]==method}
            for end in (10,40):
                bs=[x for x in plan.BUDGETS if x<=end]
                if not all(x in rr for x in bs):continue
                row=dict(seed=seed,method=method,interval=f"5-{end}",evaluation_status=status)
                for k in a.cr.METRICS:
                    key=k.replace("val_","test_",1);y=np.asarray([rr[x][key] for x in bs])
                    row["nAULC_"+key]=float(np.sum(np.diff(bs)*(y[:-1]+y[1:])/2)/(end-5))
                integrated.append(row)
        a.cr.csv_atomic(out/"test_integrated.csv",integrated)
        a.al.atomic_json(dict(status="complete",test_rows=len(rows),integrated_rows=len(integrated),
                              test_summary_sha256=r.sha(out/"test_summary.csv"),test_integrated_sha256=r.sha(out/"test_integrated.csv")),out/"evaluation_complete.json")
    print("[DONE]",status,flush=True)
if __name__=="__main__":main()
