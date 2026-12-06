#!/usr/bin/env python3
"""Analyze available morphology PAL runs and optionally compare matching RGB runs."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import pandas as pd
from analyze_progressive_al import load, METHODS

HERE = Path(__file__).resolve().parent

def run(script, *args):
    subprocess.run([sys.executable, str(HERE / script), *map(str, args)], check=True)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path, help='Morphology runs ZIP or directory')
    p.add_argument('--baseline', type=Path, help='Optional RGB runs ZIP or directory')
    p.add_argument('--out', type=Path, default=Path('morfo_al_analysis'))
    p.add_argument('--budgets', nargs='+', type=int, default=[5,10,20,30,40,50], help='Ordered progressive schedule, excluding warm-up')
    p.add_argument('--no-plots', action='store_true')
    a=p.parse_args()
    budgets=sorted(set(a.budgets))
    if not budgets or budgets[0]<=2: p.error('Use acquisition budgets above 2%')
    df, records, _, _=load(a.input)
    for key, rec in records.items():
        if not rec['config'].get('morphology'): p.error(f'Not a morphology run: {key}')
    a.out.mkdir(parents=True,exist_ok=True)
    df[df.label_pct==2].to_csv(a.out/'warmup.csv',index=False)
    active=df[df.label_pct.isin(budgets)]
    if active.empty: p.error('No acquisition runs for requested budgets')
    methods=[m for m in METHODS if m in set(active.method)]
    seeds=sorted(active.seed.unique())
    flags=['--no-plots'] if a.no_plots else []
    run('analyze_progressive_al.py', a.input,'--out',a.out/'standalone','--methods',*methods,'--budgets',*budgets,*flags)
    notes=[]; coverage=[]; combined={}
    if a.baseline:
        _, base, _, _=load(a.baseline)
        for method in methods:
            for seed in seeds:
                prefix=[]; previous=2; blocked=False
                for pct in budgets:
                    key=(method,int(seed),pct)
                    status='matched'
                    if key not in base or key not in records: status='missing'
                    else:
                        parents=[r['selection'].get('continued_from_pct') or r['config'].get('continue_from_pct') or r['config']['single_initial_pct'] for r in (base[key],records[key])]
                        if parents != [previous,previous]: status='lineage_mismatch'
                    if blocked and status=='matched': status='after_gap'
                    if status!='matched': blocked=True
                    else: prefix.append(pct)
                    coverage.append(dict(method=method,seed=seed,budget=pct,status=status,baseline=key in base,proposed=key in records))
                    previous=pct
                if not prefix: continue
                dest=a.out/'comparison'/method/f'seed_{seed}'
                run('compare_morphology_al.py','--baseline',a.baseline,'--proposed',a.input,'--out',dest,'--methods',method,'--seeds',seed,'--budgets',*prefix,*flags)
                notes.append(f'{method} seed {seed}: compared {prefix}; nAULC only comparable on identical intervals.')
                for name in ['paired_metrics','paired_aulc','label_efficiency','per_class_recall','selection_overlap','training_cost','calibration']:
                    try: table=pd.read_csv(dest/(name+'.csv'))
                    except pd.errors.EmptyDataError: continue
                    table['range_start']=prefix[0]; table['range_end']=prefix[-1]
                    combined.setdefault(name,[]).append(table)
        pd.DataFrame(coverage).to_csv(a.out/'comparison_coverage.csv',index=False)
        for name, tables in combined.items(): pd.concat(tables,ignore_index=True).to_csv(a.out/(name+'.csv'),index=False)
    (a.out/'morfo_analysis_notes.txt').write_text('\n'.join(['Warm-up excluded from primary AULC; saved separately.','Missing runs are not imputed. Comparison stops at first missing or mismatched lineage stage.','Single-seed results are descriptive; validation is not independent testing.',*notes])+'\n')
    print('Outputs:',a.out.resolve())

if __name__=='__main__': main()
