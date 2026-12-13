#!/usr/bin/env python3
"""Evaluate locked PAL50 checkpoints on independent test split, no retraining/tuning."""
from __future__ import annotations
import csv, fcntl
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import run_pal50_final as p

a=p.a; ROOT=p.ROOT; read,require,sha=p.read,p.require,p.sha


def evaluate(path,manifest,proto,ctx,device):
    binding=a.parent_binding(path); out=path/'independent_test'; meta=dict(checkpoint=binding,test_manifest=ctx['manifest_sha256']['test'],protocol=proto,runner_sha256=sha(Path(__file__)))
    f=out/'test_result.json'
    if f.exists():
        saved=read(f); require(saved['binding']==meta,'Test binding changed')
        for name,h in saved['artifacts'].items():a.cr.verify_hash(out/name,h)
        return saved['metrics']
    require(read(path/'result.json')['config']['pal48_variant']=='rgb','Unexpected target architecture')
    out.mkdir(parents=True,exist_ok=True); model=a.p47.make_model(a.al,'rgb',proto['backend'],False).to(device); a.al.load_weights(model,path/'best.pt',device); _,tf=a.al.make_transforms(proto['image_size'])
    args=SimpleNamespace(**proto,workers=0); m=a.al.evaluate_and_save(model,manifest,tf,args,device,out,'test',2026)
    with np.load(out/'test_predictions.npz',allow_pickle=False) as z:
        require(np.array_equal(z['y_true'],manifest.labels) and np.array_equal(z['paths'],manifest.paths),'Test manifest order mismatch');m.update(a.calibration(z['y_true'],z['probabilities']))
    a.al.atomic_json(dict(binding=meta,metrics=m,artifacts={name:sha(out/name) for name in ('test_predictions.npz','test_metrics.json','test_confusion.csv')}),f)
    del model;torch.cuda.empty_cache();return m


def main():
    proto,ctx,data,test,device=p.setup(False);out=ROOT/'runs/pal50_final';require(read(out/'provenance.json')==ctx,'Locked development provenance changed')
    with (out/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # Only after every predeclared method/seed has finished or documented a TypiClust subprocess failure.
        for seed in p.SEEDS:
            for method in p.ALL:
                path=out/f'seed_{seed}'/method; c=read(path/'completion.json'); require(c['requested_budgets']==list(p.BUDGETS),'Run all PAL50 trajectories to 40% before independent test')
                done=c['completed_budgets'];require(done==list(p.BUDGETS[:len(done)]),'Noncontiguous budgets')
                if done!=list(p.BUDGETS):require(method=='TypiClust' and (path/f'single_{p.BUDGETS[len(done)]}pct/failure.json').exists(),'Incomplete trajectory')
        p.summarize(out)
        with (out/'summary.csv').open(newline='') as f:rows=list(csv.DictReader(f))
        test_rows=[]
        for r in rows:
            m=evaluate(Path(r['result_path']),test,proto,ctx,device); test_rows.append(dict(seed=int(r['seed']),method=r['method'],label_pct=int(r['label_pct']),result_path=r['result_path'],**{'test_'+k:v for k,v in m.items()}));print('[TEST]',r['seed'],r['method'],r['label_pct'],m['macro_f1'],flush=True)
        a.cr.csv_atomic(out/'test_summary.csv',test_rows); integrated=[]
        for seed,method in sorted({(r['seed'],r['method']) for r in test_rows}):
            rs={r['label_pct']:r for r in test_rows if (r['seed'],r['method'])==(seed,method)}
            for end in (10,40):
                bs=[x for x in p.BUDGETS if x<=end]
                if not all(x in rs for x in bs):continue
                w=np.diff(bs)/(end-5); row=dict(seed=seed,method=method,interval=f'5-{end}')
                for k in a.cr.METRICS:
                    key=k.replace('val_','test_',1); y=np.array([rs[x][key] for x in bs]);row['nAULC_'+key]=float(np.sum(w*(y[:-1]+y[1:])/2))
                integrated.append(row)
        a.cr.csv_atomic(out/'test_integrated.csv',integrated)
    print('[DONE] Independent test. Do not use these results to tune MQAL.',flush=True)
if __name__=='__main__':main()
