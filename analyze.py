#!/usr/bin/env python3
"""Analyze GrainSet progressive AL runs from a ZIP or directory (no GPU needed).
Dependencies: numpy pandas matplotlib. See --help. All metrics retain source units.
"""
import argparse
import io
import json
import re
import zipfile
from pathlib import Path, PurePosixPath
from itertools import combinations
from contextlib import contextmanager

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METHODS = ['random', 'entropy', 'least_confidence', 'margin', 'hybrid']
METRICS = {
    'val_top1': ('Top-1 accuracy (%)', True),
    'val_top2': ('Top-2 accuracy (%)', True),
    'val_macro_f1': ('Macro F1 (%)', True),
    'val_balanced_accuracy': ('Balanced accuracy (%)', True),
    'val_recall_im': ('Impurity recall (%)', True),
    'val_impurity_mae_pp_soft': ('Impurity MAE, soft (pp)', False),
    'val_impurity_mae_pp_hard': ('Impurity MAE, hard (pp)', False),
    'val_clean_mape_soft': ('Clean seed MAPE, soft (%)', False),
    'val_clean_mape_hard': ('Clean seed MAPE, hard (%)', False),
    'val_normal_mae_pp_soft': ('Normal seed MAE, soft (pp)', False),
    'val_normal_mae_pp_hard': ('Normal seed MAE, hard (pp)', False),
}
CORE = ['val_top1', 'val_macro_f1', 'val_balanced_accuracy', 'val_recall_im',
        'val_impurity_mae_pp_soft', 'val_clean_mape_soft']
PATTERN = re.compile(r'(?:^|/)single_(\d+)pct/([^/]+)/seed_(\d+)/result\.json$')

@contextmanager
def source(path):
    if path.is_dir():
        yield [p.relative_to(path).as_posix() for p in path.rglob('result.json')], lambda name: (path / name).read_bytes()
    else:
        with zipfile.ZipFile(path) as z:
            yield z.namelist(), z.read


def load(path):
    runs, records, warnings = [], {}, []
    class_names = {}
    with source(path) as (names, read):
        def optional(name, reader):
            try:
                return reader(read(name))
            except (KeyError, FileNotFoundError) as e:
                warnings.append(f'Missing optional file: {name}')
                return None
        for name in sorted(names):
            match = PATTERN.search(name)
            if not match or match[2].startswith('_'):
                continue
            pct, method, seed = int(match[1]), match[2], int(match[3])
            key = method, seed, pct
            if key in records:
                raise ValueError(f'Duplicate run: {key}')
            data = json.loads(read(name))
            m = data['metrics'].copy()
            if (m['method'], int(m['seed']), int(m['label_pct'])) != key:
                raise ValueError(f'Path/metadata mismatch: {name}')
            base = name.rsplit('/', 1)[0]
            sel = optional(base + '/selection.json', json.loads) or {}
            samples = optional(base + '/labeled_samples.csv', lambda b: pd.read_csv(io.BytesIO(b)))
            cm = optional(base + '/val_confusion.csv', lambda b: pd.read_csv(io.BytesIO(b), header=None).to_numpy())
            def predictions(b):
                with np.load(io.BytesIO(b), allow_pickle=False) as f:
                    return {k: f[k] for k in ('paths', 'y_true', 'y_pred')}
            pred = optional(base + '/val_predictions.npz', predictions)
            config = data.get('config', {})
            root = base.rsplit('/', 2)[0]
            exp = optional(root + '/experiment.json', json.loads) or {}
            m['train_size'] = exp.get('split_sizes', {}).get('train', np.nan)
            m['actual_label_pct'] = 100*m['labeled_count']/m['train_size'] if m['train_size'] else np.nan
            m['continued_from_pct'] = sel.get('continued_from_pct', config.get('continue_from_pct'))
            m['previous_labeled_count'] = sel.get('previous_labeled_count')
            m['source'] = name
            runs.append(m)
            rec = dict(selection=sel, samples=samples, cm=cm, pred=pred, config=config)
            if samples is not None:
                for label, p in samples.groupby('revealed_label')['path'].first().items():
                    class_name = PurePosixPath(p).parent.name
                    if label in class_names and class_names[label] != class_name:
                        raise ValueError(f'Inconsistent class mapping for {label}')
                    class_names[label] = class_name
                rec['ids'] = set(samples['index'])
            elif 'labeled_indices' in sel:
                rec['ids'] = set(sel['labeled_indices'])
            else:
                rec['ids'] = None
            records[key] = rec
    if not runs:
        raise SystemExit('No single_<pct>pct/<method>/seed_<seed>/result.json found.')
    df = pd.DataFrame(runs).sort_values(['method', 'seed', 'label_pct']).reset_index(drop=True)
    return df, records, class_names, warnings


def audit(df, records, expected_budgets, expected_methods):
    rows, coverage = [], []
    for seed in sorted(df.seed.unique()):
        for method in expected_methods:
            for pct in expected_budgets:
                coverage.append(dict(method=method, seed=seed, label_pct=pct, present=(method, seed, pct) in records))
    ref_initial, ref_val = {}, {}
    for (method, seed), g in df.groupby(['method', 'seed']):
        last_pct, last_ids = None, None
        for r in g.itertuples(index=False):
            pct = r.label_pct
            rec = records[method, seed, pct]
            ids, s, p = rec['ids'], rec['selection'], rec['pred']
            initial = set(s['initial_indices']) if 'initial_indices' in s else None
            queried = set(s['queried_indices']) if 'queried_indices' in s else None
            flags = []
            def check(ok, message):
                if not ok:
                    flags.append(message)
            if ids is not None:
                check(len(ids) == r.labeled_count, 'labeled_count_mismatch')
                if rec['samples'] is not None:
                    check(len(rec['samples']) == len(ids), 'duplicate_sample_index')
                if 'labeled_indices' in s:
                    check(ids == set(s['labeled_indices']), 'selection_csv_mismatch')
                if initial is not None:
                    check(initial <= ids, 'initial_samples_missing')
                if queried is not None:
                    check(queried <= ids, 'queried_samples_missing')
            else:
                flags.append('missing_sample_ids')
            if initial is not None:
                check(len(initial) == r.initial_count, 'initial_count_mismatch')
                ref_initial.setdefault(seed, initial)
                check(initial == ref_initial[seed], 'different_initial_samples')
            else:
                flags.append('initial_indices_missing')
            prev = None if pd.isna(r.continued_from_pct) else int(r.continued_from_pct)
            expected_previous = expected_budgets[expected_budgets.index(pct)-1] if pct in expected_budgets and expected_budgets.index(pct)>0 else None
            if expected_previous is not None:
                check(prev == expected_previous, 'nonstandard_continuation')
            if last_pct is None and prev is None and pct == expected_budgets[0]:
                base_ids = initial
            else:
                parent = records.get((method, seed, prev)) if prev is not None else None
                base_ids = parent['ids'] if parent is not None else (initial if last_pct is None else None)
            if base_ids is not None and ids is not None:
                check(base_ids <= ids, 'parent_samples_removed')
                check(len(ids-base_ids) == r.acquired, 'acquired_count_mismatch')
                if queried is not None:
                    check(queried == ids-base_ids, 'queried_indices_mismatch')
            elif prev is not None or last_pct is not None:
                flags.append('parent_unavailable')
            lost = len(last_ids-ids) if last_ids is not None and ids is not None else np.nan
            if pd.notna(lost):
                check(lost == 0, 'previous_observed_samples_removed')
            if p is not None:
                truth = dict(zip(p['paths'].tolist(), p['y_true'].tolist()))
                check(len(truth)==len(p['paths']), 'duplicate_validation_path')
                ref_val.setdefault('all', truth)
                check(truth == ref_val['all'], 'different_validation_set')
                check(np.isclose(100*np.mean(p['y_true']==p['y_pred']), r.val_top1), 'prediction_accuracy_mismatch')
                if rec['cm'] is not None:
                    check(rec['cm'].sum()==len(p['y_true']), 'confusion_total_mismatch')
                    expected_cm = np.zeros_like(rec['cm'])
                    np.add.at(expected_cm, (p['y_true'], p['y_pred']), 1)
                    check(np.array_equal(rec['cm'], expected_cm), 'confusion_prediction_mismatch')
            else:
                flags.append('validation_predictions_missing')
            rows.append(dict(method=method, seed=seed, label_pct=pct, expected_previous_pct=expected_previous,
                             continued_from_pct=prev, previous_observed_pct=last_pct, lost_previous_samples=lost,
                             new_since_previous_observed=len(ids-last_ids) if ids is not None and last_ids is not None else np.nan,
                             acquired=r.acquired, status='FLAG' if flags else 'PASS', flags=';'.join(flags)))
            last_pct, last_ids = pct, ids
    return pd.DataFrame(rows), pd.DataFrame(coverage)


def tables(df, records, class_names, budgets, methods, baseline, thresholds):
    metrics = [m for m in METRICS if m in df]
    summary = df.groupby(['method','label_pct'])[metrics+['training_seconds']].agg(['mean','std','count'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    summary = summary.reset_index()
    # Matched seed/budget gains: positive always means better than baseline.
    keys = ['seed','label_pct']
    base = df[df.method==baseline][keys+metrics]
    gains = df.merge(base, on=keys, suffixes=('', '_baseline'), validate='many_to_one')
    gains = gains[['method']+keys].assign(**{m+'_gain': (gains[m]-gains[m+'_baseline'])*(1 if METRICS[m][1] else -1) for m in metrics})
    rankings = summary[['method','label_pct']].copy()
    for m in metrics:
        rankings[m+'_rank'] = summary.groupby('label_pct')[m+'_mean'].rank(method='min', ascending=not METRICS[m][1])
    aulc, efficiency, transitions, costs = [], [], [], []
    trap = getattr(np, 'trapezoid', None) or np.trapz
    for (method,seed), g in df.groupby(['method','seed']):
        g = g.sort_values('label_pct').set_index('label_pct', drop=False)
        for m in metrics:
            # No interpolation of missing observations; fixed common budget interval.
            if set(budgets)<=set(g.index) and g.loc[budgets,m].notna().all() and len(budgets)>1:
                y = g.loc[budgets,m].to_numpy(float)
                area = float(trap(y, np.asarray(budgets)))
                aulc.append(dict(method=method,seed=seed,metric=m,min_pct=budgets[0],max_pct=budgets[-1],aulc=area,normalized_aulc=area/(budgets[-1]-budgets[0]),higher_is_better=METRICS[m][1]))
        for metric, threshold in thresholds:
            if metric not in g:
                continue
            mask = g[metric]>=threshold if METRICS[metric][1] else g[metric]<=threshold
            hit = g[mask]
            first = hit.iloc[0] if len(hit) else None
            efficiency.append(dict(method=method,seed=seed,metric=metric,target=threshold,reached=bool(len(hit)),first_observed_pct=first.label_pct if first is not None else np.nan,labeled_count=first.labeled_count if first is not None else np.nan))
        spent, lineage = 0., {}
        last = None
        for pct,r in g.iterrows():
            spent += r.training_seconds
            parent = r.continued_from_pct
            if pd.isna(parent) and pct==budgets[0] or pd.notna(parent) and parent<pct and parent not in g.index and pct==budgets[0]:
                lineage[pct] = r.training_seconds
            elif pd.notna(parent) and parent in lineage:
                lineage[pct] = lineage[parent]+r.training_seconds
            else:
                lineage[pct] = np.nan
            costs.append(dict(method=method,seed=seed,label_pct=pct,round_training_seconds=r.training_seconds,cumulative_observed_training_seconds=spent,lineage_training_seconds=lineage[pct]))
            if last is not None:
                delta_labels = r.labeled_count-last.labeled_count
                row = dict(method=method,seed=seed,from_pct=last.label_pct,to_pct=pct,new_labels_observed=delta_labels,continued_from_pct=parent)
                for m in metrics:
                    gain = (r[m]-last[m])*(1 if METRICS[m][1] else -1)
                    row[m+'_gain'] = gain
                    row[m+'_gain_per_1000_labels'] = gain*1000/delta_labels if delta_labels>0 else np.nan
                transitions.append(row)
            last=r
    # Compare the first observed target attainment against matched random seed.
    eff=pd.DataFrame(efficiency)
    if not eff.empty:
        ek=['seed','metric','target']
        ref=eff[eff.method==baseline][ek+['labeled_count']].rename(columns={'labeled_count':'baseline_labeled_count'})
        eff=eff.merge(ref,on=ek,how='left')
        eff['labels_saved_vs_baseline']=eff.baseline_labeled_count-eff.labeled_count
        eff['label_saving_pct_vs_baseline']=100*eff.labels_saved_vs_baseline/eff.baseline_labeled_count
    distributions, class_perf, overlaps=[],[],[]
    for (method,seed,pct),rec in records.items():
        s=rec['selection']; samples=rec['samples']; cm=rec['cm']
        if samples is not None:
            subsets={'cumulative':samples}
            if 'queried_indices' in s:
                subsets['queried']=samples[samples['index'].isin(s['queried_indices'])]
            for kind,sub in subsets.items():
                for label in sorted(class_names):
                    count=int((sub.revealed_label==label).sum())
                    distributions.append(dict(method=method,seed=seed,label_pct=pct,subset=kind,class_id=label,class_name=class_names[label],count=count,share_pct=100*count/len(sub) if len(sub) else np.nan))
        if cm is not None:
            for i in range(len(cm)):
                tp=cm[i,i]; support=cm[i,:].sum(); predicted=cm[:,i].sum()
                class_perf.append(dict(method=method,seed=seed,label_pct=pct,class_id=i,class_name=class_names.get(i,str(i)),support=support,precision_pct=100*tp/predicted if predicted else np.nan,recall_pct=100*tp/support if support else np.nan,f1_pct=200*tp/(support+predicted) if support+predicted else np.nan))
    for (seed,pct),g in df.groupby(['seed','label_pct']):
        for a,b in combinations(sorted(g.method),2):
            ra,rb=records[a,seed,pct],records[b,seed,pct]
            for kind in ['cumulative','excluding_initial']:
                sa,sb=ra['ids'],rb['ids']
                if sa is None or sb is None: continue
                if kind=='excluding_initial':
                    if 'initial_indices' not in ra['selection'] or 'initial_indices' not in rb['selection']: continue
                    sa=sa-set(ra['selection']['initial_indices']); sb=sb-set(rb['selection']['initial_indices'])
                overlaps.append(dict(seed=seed,label_pct=pct,method_a=a,method_b=b,subset=kind,intersection=len(sa&sb),union=len(sa|sb),jaccard=len(sa&sb)/len(sa|sb) if sa|sb else np.nan))
    a=pd.DataFrame(aulc)
    ag=pd.DataFrame()
    if not a.empty:
        ag=a.groupby(['method','metric','min_pct','max_pct','higher_is_better']).normalized_aulc.agg(['mean','std','count']).reset_index()
        ag['rank']=ag.groupby('metric')['mean'].transform(lambda x: x.rank(ascending=not METRICS[ag.loc[x.index[0],'metric']][1],method='min'))
    return {'summary_mean_std':summary,'gain_vs_baseline':gains,'rank_by_budget':rankings,'aulc_by_seed':a,'aulc_summary':ag,'label_efficiency':eff,'stage_gains':pd.DataFrame(transitions),'training_cost':pd.DataFrame(costs),'class_distribution':pd.DataFrame(distributions),'per_class_metrics':pd.DataFrame(class_perf),'selection_overlap':pd.DataFrame(overlaps)}


def figures(df, tables, records, class_names, out, budgets, methods, baseline, dpi):
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    markers=['o','s','^','D','P','v','X','*']; styles=['--','-','-.',':','-']
    def save(fig,name):
        fig.tight_layout()
        fig.savefig(out/(name+'.png'),dpi=dpi,bbox_inches='tight')
        fig.savefig(out/(name+'.svg'),bbox_inches='tight')
        plt.close(fig)
    def curves(data,y,ylabel,name,zero=False):
        if data.empty or y not in data: return
        fig,ax=plt.subplots(figsize=(7,4.6))
        for i,method in enumerate(methods):
            d=data[data.method==method].groupby('label_pct')[y].agg(['mean','std','count']).reindex(budgets)
            if not d['mean'].notna().any(): continue
            ax.plot(d.index,d['mean'],marker=markers[i%len(markers)],linestyle=styles[i%len(styles)],label=method.replace('_',' ').title())
            mask=(d['count']>1)&d['std'].notna()
            if mask.any():
                ax.errorbar(d.index[mask],d.loc[mask,'mean'],yerr=d.loc[mask,'std'],fmt='none',capsize=3,color=ax.lines[-1].get_color())
        if zero: ax.axhline(0,color='gray',linewidth=.8)
        ax.set(xlabel='Labeled training data (%)',ylabel=ylabel,xticks=budgets)
        ax.grid(alpha=.25); ax.legend(fontsize=9); save(fig,name)
    for m,(label,_) in METRICS.items():
        curves(df,m,label,m)
    for m in CORE:
        curves(tables['gain_vs_baseline'],m+'_gain',f'Gain vs {baseline} (source metric units)',m+'_gain_vs_baseline',True)
    for m in ['round_training_seconds','cumulative_observed_training_seconds','lineage_training_seconds']:
        curves(tables['training_cost'],m,m.replace('_',' ').capitalize()+' (s)',m)
    dist=tables['class_distribution']
    if not dist.empty:
        for method in methods:
            for kind in ['cumulative','queried']:
                d=dist[(dist.method==method)&(dist.subset==kind)]
                if d.empty: continue
                p=d.pivot_table(index='label_pct',columns='class_name',values='share_pct',aggfunc='mean').reindex(budgets)
                fig,ax=plt.subplots(figsize=(7.5,4.5)); p.plot.bar(stacked=True,ax=ax,width=.75)
                ax.set(xlabel='Labeled training data (%)',ylabel='Class share (%)',title=f'{method}: {kind} samples'); ax.legend(ncol=2,fontsize=8); save(fig,f'class_{kind}_{method}')
    # AULC and final-budget Jaccard visualizations.
    a=tables['aulc_summary']
    if not a.empty:
        for m in CORE:
            d=a[a.metric==m].sort_values('rank')
            if d.empty: continue
            fig,ax=plt.subplots(figsize=(7,4.4))
            bars=ax.barh(d.method.str.replace('_',' '),d['mean'])
            ax.invert_yaxis(); ax.set(xlabel=METRICS[m][0],title=f'Normalized AULC ({budgets[0]}–{budgets[-1]}%)')
            ax.bar_label(bars,fmt='%.4f',padding=3,fontsize=9); ax.margins(x=.18); save(fig,m+'_aulc')
    overlap=tables['selection_overlap']
    if not overlap.empty:
        pct=int(df.label_pct.max())
        d=overlap[(overlap.label_pct==pct)&(overlap.subset=='excluding_initial')]
        if not d.empty:
            present=[m for m in methods if m in set(d.method_a)|set(d.method_b)]
            matrix=pd.DataFrame(np.eye(len(present)),index=present,columns=present)
            matrix=matrix.where(np.eye(len(present),dtype=bool))
            for (a,b),g in d.groupby(['method_a','method_b']): matrix.loc[a,b]=matrix.loc[b,a]=g.jaccard.mean()
            fig,ax=plt.subplots(figsize=(6.2,5.5)); im=ax.imshow(matrix,vmin=0,vmax=1,cmap='Blues')
            ax.set(xticks=range(len(present)),yticks=range(len(present)),xticklabels=present,yticklabels=present,title=f'Selection Jaccard at {pct}% (excluding initial)')
            plt.setp(ax.get_xticklabels(),rotation=45,ha='right')
            for i,j in np.ndindex(matrix.shape):
                val=matrix.iloc[i,j]
                if pd.notna(val): ax.text(j,i,f'{val:.2f}',ha='center',va='center',color='white' if val>.5 else 'black')
            fig.colorbar(im,ax=ax); save(fig,'selection_jaccard_final')
    # One heatmap per method and seed at the last observed budget.
    for (method,seed),g in df.groupby(['method','seed']):
        pct=int(g.label_pct.max()); cm=records[method,seed,pct]['cm']
        if cm is None: continue
        denom=cm.sum(axis=1,keepdims=True); norm=np.divide(cm,denom,out=np.zeros_like(cm,dtype=float),where=denom!=0)*100
        fig,ax=plt.subplots(figsize=(6.3,5.5)); im=ax.imshow(norm,vmin=0,vmax=100,cmap='Blues')
        labels=[class_names.get(i,str(i)) for i in range(len(cm))]
        ax.set(xticks=range(len(cm)),yticks=range(len(cm)),xticklabels=labels,yticklabels=labels,xlabel='Predicted class',ylabel='True class',title=f'{method} | {pct}% | seed {seed}')
        plt.setp(ax.get_xticklabels(),rotation=45,ha='right')
        for i,j in np.ndindex(norm.shape): ax.text(j,i,f'{norm[i,j]:.1f}',ha='center',va='center',fontsize=8,color='white' if norm[i,j]>50 else 'black')
        fig.colorbar(im,ax=ax,label='Row-normalized (%)'); save(fig,f'confusion_{method}_{pct}pct_seed{seed}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path,help='ZIP archive or directory containing single_*pct folders')
    p.add_argument('--out',type=Path,default=Path('progressive_al_analysis'))
    p.add_argument('--budgets',nargs='+',type=int,default=None,help='Fixed expected budgets (default: all discovered)')
    p.add_argument('--methods',nargs='+',default=None,help='Expected methods (default: known five plus any discovered)')
    p.add_argument('--baseline',default='random')
    p.add_argument('--target',action='append',default=None,help='Repeatable metric=value; direction inferred from metric')
    p.add_argument('--dpi',type=int,default=300)
    p.add_argument('--no-plots',action='store_true')
    args=p.parse_args()
    df,records,class_names,warnings=load(args.input)
    budgets=sorted(set(args.budgets or df.label_pct.unique().tolist()))
    methods=args.methods or list(dict.fromkeys(METHODS+sorted(df.method.unique())))
    # Explicit method/budget selection affects all analysis consistently.
    df=df[df.method.isin(methods)&df.label_pct.isin(budgets)].copy()
    records={k:v for k,v in records.items() if k[0] in methods and k[2] in budgets}
    if df.empty: p.error('No runs match the requested methods/budgets')
    if args.baseline not in df.method.unique(): warnings.append('Baseline unavailable; matched gains will be empty.')
    thresholds=[]
    for s in args.target or ['val_top1=99','val_macro_f1=98','val_recall_im=99','val_impurity_mae_pp_soft=0.05','val_impurity_mae_pp_soft=0.01']:
        try:
            metric,value=s.split('=',1); value=float(value)
            if metric not in METRICS: raise ValueError()
        except ValueError: p.error(f'Invalid target: {s}')
        thresholds.append((metric,value))
    audits,coverage=audit(df,records,budgets,methods)
    result=tables(df,records,class_names,budgets,methods,args.baseline,thresholds)
    result.update(all_runs=df,progressive_integrity=audits,coverage=coverage)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,table in result.items(): table.to_csv(args.out/(name+'.csv'),index=False,float_format='%.8f')
    if not args.no_plots: figures(df,result,records,class_names,args.out/'figures',budgets,methods,args.baseline,args.dpi)
    report=[f'Runs: {len(df)} | Methods: {df.method.nunique()} | Seeds: {sorted(df.seed.unique().tolist())} | Budgets: {budgets}',
            'Validation metrics only; _warmup folders are excluded (not method-level evaluations).',
            'AULC: trapezoidal integral over requested budgets; normalized by budget span, not by 100. No missing-point interpolation.',
            'AULC uses complete curves only; compare identical seed sets for formal multi-seed comparisons.',
            'Gain: method minus baseline for scores; baseline minus method for errors. Positive is better.',
            'Label efficiency: first observed target hit, not interpolated or necessarily sustained.',
            'Cost: reported training_seconds only; warm-up/acquisition/inference costs unavailable. Observed cost includes every saved stage; lineage cost follows declared parent.',
            'Standard deviations are sample SD (ddof=1); undefined at n=1. No statistical significance testing.',
            'Protocol flags remain visible; all recorded points are included in descriptive AULC.',
            f'Missing method/seed/budget combinations: {int((~coverage.present).sum())}',
            f'Flagged runs: {int((audits.status=="FLAG").sum())}',
            audits[audits.status=='FLAG'].to_string(index=False),
            *sorted(set(warnings))]
    (args.out/'analysis_notes.txt').write_text('\n'.join(report)+'\n',encoding='utf-8')
    print('\n'.join(report))
    print('\nNormalized AULC (larger scores / smaller errors are better):')
    a=result['aulc_summary'];
    if not a.empty: print(a[a.metric.isin(CORE)].pivot(index='method',columns='metric',values='mean').round(4).to_string())
    print('\nOutput:',args.out.resolve())

if __name__=='__main__': 
    main()


