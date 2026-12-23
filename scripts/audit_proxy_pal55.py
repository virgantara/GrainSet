#!/usr/bin/env python3
"""Same 5→10% reference-proxy comparison, using saved static-arm feature state.

Does NOT fit new models, use labels of candidates, alter selection, or evaluate
test data. Later rounds have different trajectories and are not compared on
a shared proxy as if they shared the same starting state.
"""
import csv,hashlib,json
from pathlib import Path
import numpy as np
import pal55_conditional as j
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"runs/pal55_conditional_reuse"

def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
    return h.hexdigest()
def check(ok,msg):
    if not ok:raise ValueError(msg)

def get(path):
    f=path/"acquisition.json";q=read(f);art=path/"conditional_state.npz"
    check(read(path/"acquisition_digest.json")["sha256"]==sha(f),"acquisition digest mismatch")
    check(q["artifact_sha256"][art.name]==sha(art),"feature state hash mismatch")
    return q,art

def main():
    rows=[]
    for seed in j.SEEDS:
        paths={m:OUT/f"seed_{seed}"/m/"single_10pct" for m in j.METHODS}
        if not all((p/"stage_receipt.json").exists() for p in paths.values()):continue
        qa={m:get(p) for m,p in paths.items()}
        q,art=qa[j.METHODS[1]]
        with np.load(art,allow_pickle=False) as a:
            state={k:a[k] for k in ("pool_indices","previous_indices","z_labeled","q_labeled","z_pool","q_pool","bag_gradients")}
        P=j.precision(state["z_labeled"],state["q_labeled"],q["metadata"]["params"]["ridge"])
        R=state["bag_gradients"];before=j.proxy_variance(P,R)
        idx={int(v):i for i,v in enumerate(state["pool_indices"])}
        check(len(idx)==len(state["pool_indices"]),"duplicate pool ID")
        base=set(qa[j.METHODS[0]][0]["queried_indices"])
        for m,(other,file) in qa.items():
            check(other["metadata"]["parent"]==q["metadata"]["parent"],"selectors not shared")
            check(other["initial_indices"]==q["initial_indices"],"initial IDs differ")
            with np.load(file,allow_pickle=False) as a:
                check(np.array_equal(a["previous_indices"],state["previous_indices"]) and
                      np.array_equal(a["pool_indices"],state["pool_indices"]),"pool/prefix mismatch")
                # Both weighted arms should use a common frozen proxy before selection.
                if m!=j.METHODS[0]:
                    check(all(np.array_equal(a[k],v) for k,v in state.items()),
                          "proxy states not identical across weighted arms: do not compare as common proxy")
            ids=other["queried_indices"];check(len(ids)==len(set(ids)),"duplicate acquisition IDs")
            pos=[idx[i] for i in ids];z=state["z_pool"][pos];qp=state["q_pool"][pos]
            after=j.proxy_variance(P+(z.T*(qp*(1-qp)))@z,R)
            rows.append(dict(seed=seed,method=m,target_budget=10,selected_count=len(ids),
                             overlap_with_control=len(base&set(ids)),shared_proxy_variance_before=before,
                             shared_proxy_variance_after=after,
                             shared_proxy_reduction_fraction=(before-after)/before if before else 0.,
                             reference_state_sha256=q["artifact_sha256"]["conditional_state.npz"]))
    if not rows:raise SystemExit("No seed has all three completed 10% stages")
    out=OUT/"comparison";out.mkdir(exist_ok=True)
    p=out/"shared_proxy_5_to_10.csv"
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print("[PROXY AUDIT]",p,len(rows),"rows; frozen surrogate objective, not actual impurity MAE")
if __name__=="__main__":main()
