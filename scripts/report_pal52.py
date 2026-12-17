#!/usr/bin/env python3
"""PAL52 paired summary; optional test file is never used for policy selection."""
import argparse,csv,statistics,json
from pathlib import Path
from report_pal51 import csv_out,stats
ROOT=Path(__file__).resolve().parents[1]
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--split',choices=('val','test'),default='val');args=ap.parse_args()
    out=ROOT/'runs/pal52_frozen';lock=json.loads((out/'provenance.json').read_text())
    seeds=lock['planned_seeds'];methods=lock['planned_methods'];candidate=lock['candidate']
    with (out/('test_integrated.csv' if args.split=='test' else 'integrated.csv')).open(newline='') as f:rows=list(csv.DictReader(f))
    index={(int(x['seed']),x['method'],x['interval']):x for x in rows}
    if len(index)!=len(rows):raise ValueError('duplicate records')
    summary=[];pairs=[]
    for interval in ('5-10','5-40'):
        for metric in ('macro_f1','impurity_mae_pp_soft'):
            key='nAULC_'+args.split+'_'+metric;direction=1 if metric=='macro_f1' else -1
            for method in methods:
                ok=[s for s in seeds if (s,method,interval) in index]
                values=[float(index[s,method,interval][key]) for s in ok]
                summary.append(dict(split=args.split,interval=interval,metric=metric,method=method,seeds=';'.join(map(str,ok)),**stats(values,len(seeds))))
                if method==candidate:continue
                ok=[s for s in ok if (s,candidate,interval) in index]
                vals=[direction*(float(index[s,candidate,interval][key])-float(index[s,method,interval][key])) for s in ok]
                pairs.append(dict(split=args.split,interval=interval,metric=metric,candidate=candidate,reference=method,seeds=';'.join(map(str,ok)),
                  wins=sum(x>1e-12 for x in vals),losses=sum(x< -1e-12 for x in vals),ties=sum(abs(x)<=1e-12 for x in vals),**stats(vals,len(seeds))))
    csv_out(out/(args.split+'_method_summary.csv'),summary);csv_out(out/(args.split+'_paired_effects.csv'),pairs)
    print('[REPORT] Positive differences favorable, seed-SD and incomplete status; no significance claim.')
if __name__=='__main__':main()
