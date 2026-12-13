#!/usr/bin/env python3
"""Frozen PAL50 reports. Paired seed effects, no imputation or cherry-picked seeds."""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
from scipy.stats import t, binomtest
import run_pal50_final as p

ROOT=p.ROOT; OUT=ROOT/'runs/pal50_final'
MODERN=('UHerding','TypiClust','TAILOR','RMS')


def summarize(rows,split):
    index={(int(r['seed']),r['method'],r['interval']):r for r in rows}
    assert len(index)==len(rows),'Duplicate integrated records'
    summary=[]; contrasts=[]
    for interval in ('5-10','5-40'):
        for metric in ('macro_f1','impurity_mae_pp_soft'):
            key=f'nAULC_{split}_{metric}'
            for m in p.ALL:
                ids=[s for s in p.SEEDS if (s,m,interval) in index];v=np.array([float(index[s,m,interval][key]) for s in ids]);summary.append(dict(split=split,interval=interval,metric=metric,method=m,n=len(ids),planned_n=len(p.SEEDS),seeds=';'.join(map(str,ids)),mean=float(v.mean()) if len(v) else '',sd=float(v.std(ddof=1)) if len(v)>1 else '',status='complete' if len(ids)==len(p.SEEDS) else 'incomplete_not_ranked'))
            pairs=[('MQAL-Full',m,'primary_modern' if split=='test' and interval=='5-10' and metric=='macro_f1' else 'secondary_modern') for m in MODERN]+[('MQAL-Lite',m,'lite_comparison') for m in MODERN]+[('MQAL-Full',m,'ablation') for m in (*p.ABLATION,'MQAL-Lite')]
            for x,y,family in pairs:
                ids=[s for s in p.SEEDS if (s,x,interval) in index and (s,y,interval) in index]; ds=np.asarray([float(index[s,x,interval][key])-float(index[s,y,interval][key]) for s in ids]); good=ds if metric=='macro_f1' else -ds
                n=len(ids); mean=float(good.mean()) if n else None;sd=float(good.std(ddof=1)) if n>1 else None;ci=(mean-t.ppf(.975,n-1)*sd/np.sqrt(n),mean+t.ppf(.975,n-1)*sd/np.sqrt(n)) if n>1 else ('',''); wins=int((good>1e-12).sum());loss=int((good< -1e-12).sum());ties=n-wins-loss
                # Exact two-sided sign test, only on all planned paired seeds; all ties p=1.
                pv=binomtest(wins,wins+loss,.5).pvalue if n==len(p.SEEDS) and wins+loss else (1. if n==len(p.SEEDS) else '')
                contrasts.append(dict(split=split,interval=interval,metric=metric,proposed=x,reference=y,family=family,n=n,seeds=';'.join(map(str,ids)),mean_favorable_difference=mean if n else '',sd=sd if n>1 else '',pointwise_t_ci_low=ci[0],pointwise_t_ci_high=ci[1],wins=wins,ties=ties,losses=loss,sign_p=pv,holm_primary_p='',status='complete' if n==len(p.SEEDS) else 'incomplete_descriptive_only'))
    # One predeclared primary family: MQAL-Full vs all four author selectors, independent test 5-10 F1.
    primary=[r for r in contrasts if r['family']=='primary_modern']
    if len(primary)==4 and all(r['sign_p']!='' for r in primary):
        mx=0.
        for i,r in enumerate(sorted(primary,key=lambda z:z['sign_p'])):
            mx=max(mx,min(1.,(4-i)*r['sign_p']));r['holm_primary_p']=mx
    return summary,contrasts


def main():
    all_summary=[]; all_contrasts=[]
    for split,name in [('val','integrated.csv'),('test','test_integrated.csv')]:
        file=OUT/name
        if not file.exists():continue
        with file.open(newline='') as f:rows=list(csv.DictReader(f))
        s,c=summarize(rows,split);all_summary.extend(s);all_contrasts.extend(c)
    if not all_summary:raise RuntimeError('No integrated results')
    p.a.cr.csv_atomic(OUT/'paired_summary.csv',all_summary);p.a.cr.csv_atomic(OUT/'paired_contrasts.csv',all_contrasts)
    for r in all_summary:
        if r['split']=='test' and r['metric']=='macro_f1':print(r['interval'],r['method'],r['n'],r['mean'],r['sd'],r['status'])
    print('[REPORT] favorable difference: +F1 or -MAE; confidence intervals pointwise; sign/Holm primary test only. Five seeds may be underpowered. Incomplete methods not ranked.')
if __name__=='__main__':main()
