#!/usr/bin/env python3
"""Evaluate frozen PAL52 only after all planned trajectories; prefer a genuinely fresh holdout."""
from __future__ import annotations
import argparse,csv,fcntl,hashlib,json
from pathlib import Path
import numpy as np
import run_pal52 as r
from evaluate_pal50_final_test import evaluate
d=r.d;a=d.a;ROOT=d.ROOT

def load_fresh(file,old,data):
    paths=[];ys=[]
    for line in file.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith('#'):continue
        pp,y=line.rsplit(maxsplit=1);p=Path(pp).expanduser()
        if not p.is_absolute():p=file.parent/p
        paths.append(str(p.resolve()));ys.append(int(y))
    d.require(len(paths)>0 and len(paths)==len(set(paths)) and set(ys)<=set(range(8)),'invalid fresh manifest')
    known={str(Path(p).resolve()) for m in (data['rgb'][0],data['rgb'][1],old) for p in m.paths}
    d.require(not known.intersection(paths),'fresh manifest overlaps an existing split by path')
    d.require(all(Path(p).is_file() for p in paths),'fresh holdout missing files')
    # Path disjointness is necessary, not proof of specimen/source independence.
    from al.data import Manifest
    return Manifest(tuple(paths),np.asarray(ys,dtype=np.int64))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--fresh-test-manifest',type=Path)
    group.add_argument('--acknowledge-reused-pal50-test',action='store_true')
    args=ap.parse_args()
    proto,ctx,data,old,device=d.setup(False)
    out=ROOT/'runs/pal52_frozen';saved=d.read(out/'provenance.json')
    candidate=saved['candidate'];methods=list(dict.fromkeys([*r.BASE,'MQAL-Full','Full-RMS',candidate]))
    expected=dict(ctx,version='pal52_frozen_v1',candidate=candidate,planned_seeds=list(r.SEEDS),planned_methods=methods,
                  pal52_runner_sha256=d.sha(Path(r.__file__)))
    d.require(saved==expected,'PAL52 provenance changed')
    if args.fresh_test_manifest:
        test=load_fresh(args.fresh_test_manifest,old,data);label='fresh_holdout_path_disjoint_user_must_verify_group_independence'
    else:test=old;label='reused_pal50_test_NOT_new_independent_confirmation'
    digest=hashlib.sha256(json.dumps([list(test.paths),test.labels.tolist()],separators=(',',':')).encode()).hexdigest()
    ev=dict(ctx,manifest_sha256=dict(ctx['manifest_sha256'],test=digest))
    with (out/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for s in r.SEEDS:
            for m in methods:
                path=out/f'seed_{s}'/m;c=d.read(path/'completion.json')
                done=c['completed_budgets']
                d.require(c['requested_budgets']==list(d.BUDGETS) and done==list(d.BUDGETS[:len(done)]),'incomplete requested schedule')
                if done!=list(d.BUDGETS):
                    d.require(m=='TypiClust' and (path/f'single_{d.BUDGETS[len(done)]}pct'/'failure.json').exists(),'undocumented incomplete case')
        efile=out/'evaluation_lock.json';meta=dict(test_sha256=digest,status=label,candidate=candidate,evaluator_sha256=d.sha(Path(__file__)))
        if efile.exists():d.require(d.read(efile)==meta,'evaluation split already locked; no second test on this run')
        else:a.al.atomic_json(meta,efile)
        r.p.summarize(out)
        rows=[]
        with (out/'summary.csv').open(newline='') as f: sources=list(csv.DictReader(f))
        for row in sources:
            m=evaluate(Path(row['result_path']),test,proto,ev,device)
            rows.append(dict(seed=int(row['seed']),method=row['method'],label_pct=int(row['label_pct']),result_path=row['result_path'],
                             evaluation_status=label,**{'test_'+k:v for k,v in m.items()}))
            print('[PAL52 TEST]',row['seed'],row['method'],row['label_pct'],m['macro_f1'],flush=True)
        a.cr.csv_atomic(out/'test_summary.csv',rows)
        integrated=[]
        for s,m in sorted({(x['seed'],x['method']) for x in rows}):
            rr={x['label_pct']:x for x in rows if x['seed']==s and x['method']==m}
            for end in (10,40):
                bs=[x for x in d.BUDGETS if x<=end]
                if not all(x in rr for x in bs):continue
                row=dict(seed=s,method=m,interval=f'5-{end}',evaluation_status=label)
                for k in a.cr.METRICS:
                    key=k.replace('val_','test_',1);y=np.array([rr[x][key] for x in bs]);row['nAULC_'+key]=float(np.sum(np.diff(bs)*(y[:-1]+y[1:])/2)/(end-5))
                integrated.append(row)
        a.cr.csv_atomic(out/'test_integrated.csv',integrated)
    print('[DONE]',label)
if __name__=='__main__':main()
