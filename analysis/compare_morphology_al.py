#!/usr/bin/env python3
"""Paired comparison of completed RGB vs RGB+morphology single-budget PAL runs."""
import argparse, io, json
from pathlib import Path, PurePosixPath
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze_progressive_al import source, PATTERN, METRICS, METHODS


def load(path):
    runs={}
    with source(Path(path)) as (names,read):
        for n in names:
            m=PATTERN.search(n)
            if not m or m[2].startswith('_'): continue
            key=(m[2],int(m[3]),int(m[1]))
            if key in runs: raise ValueError(f'duplicate {key}')
            base=n.rsplit('/',1)[0]+'/'
            r=json.loads(read(n)); sel=json.loads(read(base+'selection.json'))
            pred={}
            for split in ('val','test'):
                try:
                    with np.load(io.BytesIO(read(base+split+'_predictions.npz')),allow_pickle=False) as p:
                        paths=[str(PurePosixPath(x).relative_to(PurePosixPath(r['config']['data_root']))) for x in p['paths']]
                        pred[split]=(paths,p['y_true'],p['probabilities'])
                except (FileNotFoundError,KeyError):
                    if split=='val': raise
            runs[key]=(r,sel,pred)
    return runs


def check_pair(a,b,key,previous):
    ar,as_,ap=a; br,bs,bp=b
    ac,bc=ar['config'],br['config']
    ignored={'data_root','morphology','continue_from_pct','single_eval_test'}
    diff={k:(ac.get(k),bc.get(k)) for k in set(ac)|set(bc) if k not in ignored and ac.get(k)!=bc.get(k)}
    if diff: raise ValueError(f'{key}: hyperparameters differ {diff}')
    if ac.get('morphology') or not bc.get('morphology'): raise ValueError(f'{key}: expected RGB baseline and morphology proposed')
    if as_['initial_indices']!=bs['initial_indices']: raise ValueError(f'{key}: initial IDs differ')
    if (as_.get('continued_from_pct') or ac['single_initial_pct'])!=previous or (bs.get('continued_from_pct') or bc['single_initial_pct'])!=previous:
        raise ValueError(f'{key}: not on matched progressive lineage (expected {previous}%)')
    ai=set(as_['labeled_indices']); bi=set(bs['labeled_indices']); initial=set(as_['initial_indices'])
    if len(ai)!=len(bi) or len(ai)!=ar['metrics']['labeled_count'] or len(bi)!=br['metrics']['labeled_count'] or not initial<=ai or not initial<=bi:
        raise ValueError(f'{key}: invalid counts')
    if (key[0]=='random' or bc['morphology']['selection_protocol']=='replay') and as_['labeled_indices']!=bs['labeled_indices']:
        raise ValueError(f'{key}: expected identical ordered sample IDs')
    for split in ap.keys() & bp.keys():
        if ap[split][0]!=bp[split][0] or not np.array_equal(ap[split][1],bp[split][1]):
            raise ValueError(f'{key}: {split} split differs')
    return ai,bi,initial


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--baseline',required=True); p.add_argument('--proposed',required=True)
    p.add_argument('--out',type=Path,default=Path('comparison_results')); p.add_argument('--budgets',type=int,nargs='+',default=[5,10,20,30,40]); p.add_argument('--seeds',type=int,nargs='+',default=[42]); p.add_argument('--methods',nargs='+',choices=METHODS,default=METHODS); p.add_argument('--no-plots',action='store_true'); args=p.parse_args()
    budgets=sorted(set(args.budgets)); a=load(args.baseline); b=load(args.proposed); out=args.out; out.mkdir(parents=True,exist_ok=True)
    rows=[]; overlap=[]; coverage=[]; perclass=[]; costs=[]; calibration=[]; modes=set()
    metrics=dict(METRICS); metrics.update({'test_'+k[4:]:(v[0]+' (test)',v[1]) for k,v in METRICS.items()})
    for method in args.methods:
        for seed in args.seeds:
            prev_a=prev_b=None; previous=2
            for pct in budgets:
                key=(method,seed,pct)
                coverage.append({'method':method,'seed':seed,'budget':pct,'baseline':key in a,'proposed':key in b})
                if key not in a or key not in b:
                    previous=pct; prev_a=prev_b=None; continue
                ar,as_,ap=a[key]; br,bs,bp=b[key]; ai,bi,initial=check_pair(a[key],b[key],key,previous)
                modes.add(br['config']['morphology']['selection_protocol'])
                if prev_a is not None and (not prev_a<=ai or not prev_b<=bi): raise ValueError(f'{key}: non-nested acquisition')
                aa=ai-initial; bb=bi-initial
                aq=ai-(prev_a if prev_a is not None else initial); bq=bi-(prev_b if prev_b is not None else initial)
                overlap.append(dict(method=method,seed=seed,budget=pct,cumulative_jaccard=len(aa&bb)/max(1,len(aa|bb)),
                                    new_jaccard=len(aq&bq)/max(1,len(aq|bq)) if prev_a is not None or previous==2 else np.nan,
                                    baseline_labels=len(ai),proposed_labels=len(bi)))
                prev_a,prev_b=ai,bi; previous=pct
                for metric,(_,higher) in metrics.items():
                    if metric not in ar['metrics'] or metric not in br['metrics']: continue
                    if metric.startswith('test_') and ('test' not in ap or 'test' not in bp): continue
                    x=ar['metrics'][metric]; y=br['metrics'][metric]
                    rows.append(dict(method=method,seed=seed,budget=pct,metric=metric,baseline=x,proposed=y,delta=y-x,gain=(y-x) if higher else (x-y)))
                costs.append(dict(method=method,seed=seed,budget=pct,baseline_training_seconds=ar['metrics'].get('training_seconds'),proposed_training_seconds=br['metrics'].get('training_seconds'),baseline_best_epoch=ar['metrics'].get('best_epoch'),proposed_best_epoch=br['metrics'].get('best_epoch')))
                for split in ap.keys()&bp.keys():
                    y=ap[split][1]; pa=ap[split][2].argmax(1); pb=bp[split][2].argmax(1)
                    for architecture,probs in [('baseline',ap[split][2]),('proposed',bp[split][2])]:
                        q=probs[:,7].astype(float); truth=(y==7).astype(float)
                        ece=0.
                        for lo,hi in zip(np.linspace(0,1,16)[:-1],np.linspace(0,1,16)[1:]):
                            mask=(q>=lo)&((q<hi) if hi<1 else (q<=hi))
                            if mask.any(): ece+=mask.mean()*abs(q[mask].mean()-truth[mask].mean())
                        calibration.append(dict(method=method,seed=seed,budget=pct,split=split,architecture=architecture,impurity_brier=np.mean((q-truth)**2),impurity_ece=ece,impurity_signed_bias_pp=100*np.mean(q-truth),multiclass_nll=-np.log(np.clip(probs[np.arange(len(y)),y],1e-12,1)).mean()))
                    for c,name in enumerate(['NOR','F&S','SD','MY','AP','BN','UN','IM']):
                        mask=y==c
                        if mask.any(): perclass.append(dict(method=method,seed=seed,budget=pct,split=split,class_name=name,baseline_recall=100*(pa[mask]==c).mean(),proposed_recall=100*(pb[mask]==c).mean()))
    pd.DataFrame(costs).to_csv(out/'training_cost.csv',index=False)
    pd.DataFrame(calibration).to_csv(out/'calibration.csv',index=False)
    if len(modes)>1: raise ValueError('Do not mix independent and replay experiments')
    pd.DataFrame(coverage).to_csv(out/'coverage.csv',index=False)
    if not rows: raise ValueError('No matched runs')
    df=pd.DataFrame(rows); df.to_csv(out/'paired_metrics.csv',index=False); pd.DataFrame(overlap).to_csv(out/'selection_overlap.csv',index=False); pd.DataFrame(perclass).to_csv(out/'per_class_recall.csv',index=False)
    trap=getattr(np,'trapezoid',None) or np.trapz
    aulc=[]
    for (method,seed,metric),g in df.groupby(['method','seed','metric']):
        g=g.sort_values('budget')
        if len(budgets)<2 or g.budget.tolist()!=budgets: continue
        span=budgets[-1]-budgets[0]; x=trap(g.baseline,g.budget)/span; y=trap(g.proposed,g.budget)/span
        aulc.append(dict(method=method,seed=seed,metric=metric,baseline_nAULC=x,proposed_nAULC=y,delta=y-x,gain=(y-x) if metrics[metric][1] else (x-y)))
    pd.DataFrame(aulc).to_csv(out/'paired_aulc.csv',index=False)
    targets={'val_top1':99.,'val_macro_f1':98.,'val_recall_im':99.,'val_impurity_mae_pp_soft':.05}
    efficiencies=[]
    for (method,seed,metric),g in df.groupby(['method','seed','metric']):
        if metric not in targets or sorted(g.budget.tolist())!=budgets: continue
        target=targets[metric]; higher=metrics[metric][1]; entry=dict(method=method,seed=seed,metric=metric,target=target)
        for col in ('baseline','proposed'):
            ok=g[col]>=target if higher else g[col]<=target
            entry[col+'_first_budget']=g.loc[ok,'budget'].min() if ok.any() else np.nan
        efficiencies.append(entry)
    pd.DataFrame(efficiencies).to_csv(out/'label_efficiency.csv',index=False)
    if not args.no_plots:
        figdir=out/'figures'; figdir.mkdir(exist_ok=True)
        for metric in ['val_top1','val_macro_f1','val_balanced_accuracy','val_recall_im','val_impurity_mae_pp_soft','val_clean_mape_soft']:
            for method in args.methods:
                g=df[(df.metric==metric)&(df.method==method)].groupby('budget')[['baseline','proposed']].mean()
                if g.empty: continue
                fig,ax=plt.subplots(figsize=(6,4)); ax.plot(g.index,g.baseline,'o--',label='ResNet50'); ax.plot(g.index,g.proposed,'s-',label='ResNet50 + morphology'); ax.set(xlabel='Labeled data (%)',ylabel=metrics[metric][0],title=method.replace('_',' ').title()); ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
                for ext in ('png','svg'): fig.savefig(figdir/f'{method}_{metric}.{ext}',dpi=300)
                plt.close(fig)
    print(f'Matched {len(overlap)}/{len(coverage)} runs; protocol={modes}; outputs: {out}. Positive gain means improvement. Single-seed results are descriptive only.')

if __name__=='__main__': main()
