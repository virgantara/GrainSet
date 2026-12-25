#!/usr/bin/env python3
"""Collect development and locked-test curves separately; no test tuning."""
from pathlib import Path
import csv,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]/'runs/pal57_meta_mqal'
def write(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
for kind in ('development','test'):
    rows=[]
    if kind=='development':
        for f in sorted(ROOT.glob('seed_*/PAL57-*/curve.csv')):
            with f.open() as h:rows.extend(csv.DictReader(h))
    else:
        for f in sorted(ROOT.glob('test/seed_*/PAL57-*/single_*pct/test_metrics.json')):
            rows.append(dict(seed=int(f.parents[2].name.split('_')[1]),method=f.parents[1].name,label_pct=int(f.parent.name.split('_')[1][:-3]),**json.loads(f.read_text())))
    write(ROOT/f'{kind}_combined.csv',rows)
    summary=[]; prefix='val_' if kind=='development' else ''
    for method in sorted({r['method'] for r in rows}):
        for seed in sorted({int(r['seed']) for r in rows if r['method']==method}):
            rr=sorted([r for r in rows if r['method']==method and int(r['seed'])==seed],key=lambda r:int(r['label_pct'])); x=np.array([int(r['label_pct']) for r in rr]);
            if list(x)!=[5,10,15,20,25,30,40]:continue
            summary.append(dict(method=method,seed=seed,**{k+'_nAULC':float(np.trapz([float(r[prefix+k]) for r in rr],x)/(x[-1]-x[0])) for k in ('macro_f1','impurity_mae_pp_soft')}))
    write(ROOT/f'{kind}_seed_nAULC.csv',summary)
