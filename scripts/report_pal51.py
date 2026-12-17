#!/usr/bin/env python3
"""Report seed-paired effects and factorial interaction, with no imputation."""
from __future__ import annotations
import argparse,csv,math,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
METRICS=('nAULC_val_macro_f1','nAULC_val_impurity_mae_pp_soft','trajectory_seconds_excluding_cache_and_audit')
PAIRS=[
 ('Full-RMS','Full-FusionFirst-RMS','early_morph_no_fisher'),
 ('MQAL-Full','Full-FusionFirst-Fisher','early_morph_with_fisher'),
 ('Full-FusionFirst-Fisher','Full-FusionFirst-RMS','fisher_without_early_morph'),
 ('MQAL-Full','Full-RMS','fisher_with_early_morph'),
 ('MQAL-Decay','MQAL-Full','decay_vs_fixed'),
 ('MQAL-AdaptiveQ','MQAL-Full','adaptive_quota_vs_fixed'),
 ('MQAL-AdaptiveQ','Full-RMS','adaptive_quota_vs_no_fisher'),
 ('MQAL-AdaptiveSwitch','MQAL-Full','adaptive_switch_vs_fixed'),
 ('AMQAL','MQAL-AdaptiveQ','adaptive_switch_given_adaptive_quota'),
 ('AMQAL','MQAL-AdaptiveSwitch','adaptive_quota_given_adaptive_switch'),
 ('AMQAL','MQAL-Full','joint_adaptation'),
 ('Full-RMS','Morph-Always-RMS','switch_vs_always_morph'),
]
FACTORS=[
 ('morphology_x_fisher','MQAL-Full','Full-RMS','Full-FusionFirst-Fisher','Full-FusionFirst-RMS'),
 ('switch_x_quota','AMQAL','MQAL-AdaptiveSwitch','MQAL-AdaptiveQ','MQAL-Full'),
]

def csv_out(file,rows):
    if not rows:return
    cols=list(dict.fromkeys(k for r in rows for k in r))
    tmp=file.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)
    tmp.replace(file)
def stats(x,planned):
    return dict(n=len(x),planned_n=planned,mean=statistics.mean(x) if x else '',
                sd=statistics.stdev(x) if len(x)>1 else '',
                status='complete' if len(x)==planned else 'incomplete_descriptive_only')
def report(root,seeds):
    with (root/'integrated.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    ix={(int(r['seed']),r['method'],r['interval']):r for r in rows}
    if len(ix)!=len(rows):raise ValueError('duplicate integrated rows')
    by=[];effects=[];interactions=[];raw=[]
    for interval in ('5-10','5-40'):
        for metric in METRICS:
            direction=1 if metric.endswith('macro_f1') else -1
            for method in sorted({r['method'] for r in rows}):
                ok=[s for s in seeds if (s,method,interval) in ix]
                vals=[float(ix[s,method,interval][metric]) for s in ok]
                by.append(dict(method=method,interval=interval,metric=metric,seeds=';'.join(map(str,ok)),**stats(vals,len(seeds))))
            for x,y,tag in PAIRS:
                ok=[s for s in seeds if (s,x,interval) in ix and (s,y,interval) in ix]
                if not ok:continue
                v=[direction*(float(ix[s,x,interval][metric])-float(ix[s,y,interval][metric])) for s in ok]
                effects.append(dict(contrast=tag,method=x,reference=y,interval=interval,metric=metric,
                                    favorable='positive',wins=sum(d>1e-12 for d in v),losses=sum(d< -1e-12 for d in v),
                                    ties=sum(abs(d)<=1e-12 for d in v),seeds=';'.join(map(str,ok)),**stats(v,len(seeds))))
                raw.extend(dict(contrast=tag,seed=s,interval=interval,metric=metric,favorable_difference=d) for s,d in zip(ok,v))
            for tag,x,y,z,w in FACTORS:
                ok=[s for s in seeds if all((s,m,interval) in ix for m in (x,y,z,w))]
                if not ok:continue
                v=[direction*(float(ix[s,x,interval][metric])-float(ix[s,y,interval][metric])-float(ix[s,z,interval][metric])+float(ix[s,w,interval][metric])) for s in ok]
                interactions.append(dict(interaction=tag,interval=interval,metric=metric,contrast=f'({x}-{y})-({z}-{w})',
                                         seeds=';'.join(map(str,ok)),**stats(v,len(seeds))))
                raw.extend(dict(contrast=tag,seed=s,interval=interval,metric=metric,favorable_difference=d) for s,d in zip(ok,v))
    for n,r in [('method_summary',by),('paired_effects',effects),('factorial_interactions',interactions),('paired_seed_effects',raw)]:
        csv_out(root/(n+'.csv'),r)
    for r in effects:
        if r['metric'] in METRICS[:2]:print(r['interval'],r['contrast'],r['metric'],r['mean'],r['status'])
    print('[REPORT]',root,'positive paired differences favor method; development results descriptive only.')
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=ROOT/'runs/pal51_dev');ap.add_argument('--seeds',nargs='+',type=int,default=[51,52,53]);args=ap.parse_args()
    if len(set(args.seeds))!=len(args.seeds):raise ValueError('duplicate seeds')
    report(args.root,args.seeds)
if __name__=='__main__':main()
