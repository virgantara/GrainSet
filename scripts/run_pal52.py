#!/usr/bin/env python3
"""Optional frozen follow-up benchmark; new seeds; no automatic test evaluation."""
from __future__ import annotations
import argparse,fcntl
from pathlib import Path
import run_pal51 as d
p=d.p;a=d.a;ROOT=d.ROOT
SEEDS=(61,62,63,64,65)
CANDIDATES=('MQAL-Full','MQAL-Decay','MQAL-AdaptiveQ','MQAL-AdaptiveSwitch','AMQAL','Full-RMS')
BASE=tuple(p.BASE)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--candidate',required=True,choices=CANDIDATES)
    ap.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=list(SEEDS))
    ap.add_argument('--max-budget',choices=(10,40),type=int,default=40)
    ap.add_argument('--dry-run',action='store_true');args=ap.parse_args()
    d.require(len(args.seeds)==len(set(args.seeds)),'duplicate seeds')
    methods=list(dict.fromkeys([*BASE,'MQAL-Full','Full-RMS',args.candidate]))
    proto,ctx,data,_,device=d.setup(args.dry_run);p.preflight(BASE)
    ctx=dict(ctx,version='pal52_frozen_v1',candidate=args.candidate,planned_seeds=list(SEEDS),planned_methods=methods,
             pal52_runner_sha256=d.sha(Path(__file__)))
    bs=[x for x in d.BUDGETS if x<=args.max_budget]
    print('[PLAN PAL52]',args.candidate,methods,args.seeds,bs,'validation only; no independent-test scoring',flush=True)
    # Refuse to open a final benchmark with a candidate not compared to the same controls in development.
    if not args.dry_run:
        import csv
        with (ROOT/'runs/pal51_dev'/'integrated.csv').open(newline='') as f:
            index={(int(r['seed']),r['method'],r['interval']) for r in csv.DictReader(f)}
        d.require(all((s,m,'5-40') in index for s in d.SEEDS for m in {args.candidate,'MQAL-Full','Full-RMS'}),
                  'Complete PAL51 development for candidate and controls (all 3 seeds, 40%) before freezing PAL52')
    if args.dry_run:return
    out=ROOT/'runs/pal52_frozen';out.mkdir(parents=True,exist_ok=True)
    with (out/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);d.prepare_output(out,ctx)
        for seed in args.seeds:
            root=out/f'seed_{seed}';initial=a.base.initial_ids(len(data['rgb'][0]),seed)
            for case in methods:
                print('[PAL52]',seed,case,flush=True)
                if case in BASE:
                    f=root/case/'completion.json'
                    effective=bs
                    if f.exists() and len(d.read(f)['requested_budgets'])>len(bs):effective=d.read(f)['requested_budgets']
                    p.trajectory(root,case,seed,initial,effective,proto,ctx,data,device)
                else:d.trajectory(root,case,seed,initial,bs,proto,ctx,data,device)
                p.summarize(out)
    print('[DONE] PAL52 frozen comparison. Original PAL50 test was previously viewed.')
if __name__=='__main__':main()
