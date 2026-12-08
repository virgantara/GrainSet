#!/usr/bin/env python3
"""Analyze CSV-only PAL archives/directories, optionally compare a baseline.
Python >=3.9; pip install numpy pandas matplotlib.
History is a round summary, not epoch-by-epoch training history.
"""
import argparse, json, re, zipfile
from pathlib import Path
from contextlib import contextmanager
from itertools import combinations
import numpy as np
import pandas as pd

METHODS=['random','entropy','least_confidence','margin','hybrid','uherding_margin','typiclust_classifier','typiclust_morphology','tailor_div','tailor_random_meta','tailor_upstream_div','uherding_upstream_margin','typiclust_upstream_classifier','typiclust_upstream_morphology']
CLASSES=['NOR','F&S','SD','MY','AP','BN','UN','IM']
METRICS=['val_top1','val_top2','val_macro_f1','val_balanced_accuracy','val_recall_im','val_impurity_mae_pp_soft','val_impurity_mae_pp_hard','val_normal_mae_pp_soft','val_normal_mae_pp_hard','val_clean_mape_soft','val_clean_mape_hard']
PRIMARY=['val_top1','val_macro_f1','val_balanced_accuracy','val_recall_im','val_impurity_mae_pp_soft','val_impurity_mae_pp_hard']
TARGETS=[('val_top1',99),('val_macro_f1',98),('val_balanced_accuracy',98),('val_recall_im',99),('val_impurity_mae_pp_soft',.15),('val_impurity_mae_pp_soft',.1),('val_impurity_mae_pp_soft',.05),('val_impurity_mae_pp_soft',.01),('val_impurity_mae_pp_hard',0)]
KEY=['architecture','method','seed','label_pct']

def direction(metric): return -1 if 'mae' in metric or 'mape' in metric else 1

def divide(a,b): return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b!=0)

@contextmanager
def source(path):
    p=Path(path)
    if p.is_dir():
        yield sorted(x.relative_to(p).as_posix() for x in p.rglob('*') if x.is_file()), lambda n: (p/n).open('rb')
    else:
        with zipfile.ZipFile(p) as z: yield z.namelist(), z.open

def canonical(p):
    p=str(p).replace('\\','/'); return 'train/'+p.rsplit('/train/',1)[1] if '/train/' in p else p

def load(path,arch):
    rows=[]; samples={}; cms={}; meta={}; checks=[]; initials={}
    with source(path) as (names,op):
        names=set(names)
        def read(n,**kwargs):
            with op(n) as f: return pd.read_csv(f,**kwargs)
        for n in sorted(names):
            if n.endswith('/initial_samples.csv'):
                m=re.search(r'/seed_(\d+)/initial_samples.csv$',n)
                if m:
                    d=read(n); s=set(d.path.map(canonical)); seed=int(m[1]); assert seed not in initials or initials[seed]==s,'Conflicting initial samples'; initials[seed]=s
            m=re.search(r'(?:^|/)single_(\d+(?:\.\d+)?)pct/([^/]+)/seed_(\d+)/history\.csv$',n)
            if not m: continue
            b,method,seed=float(m[1]),m[2],int(m[3]); k=(arch,method,seed,b); root=n.rsplit('/',1)[0]
            d=read(n); d=d[(d.label_pct==b)&(d.method==method)&(d.seed==seed)]
            if len(d)!=1 or k in samples: raise ValueError(f'Ambiguous history: {n}')
            r=d.iloc[0].to_dict(); r['architecture']=arch; rows.append(r)
            s=read(root+'/labeled_samples.csv'); s['sample_id']=s.path.map(canonical); samples[k]=s
            c=read(root+'/val_confusion.csv',header=None).to_numpy(dtype=int)
            if c.shape!=(8,8) or (c<0).any(): raise ValueError(f'Invalid confusion matrix: {root}')
            cms[k]=c
            recall=divide(c.diagonal(),c.sum(1)); prec=divide(c.diagonal(),c.sum(0)); f1=divide(2*recall*prec,recall+prec)
            ok=all(abs(a-v)<1e-4 for a,v in [(100*c.trace()/c.sum(),r['val_top1']),(100*f1.mean(),r['val_macro_f1']),(100*recall.mean(),r['val_balanced_accuracy']),(100*recall[-1],r['val_recall_im'])])
            parent=None
            if root+'/selection.json' in names:
                with op(root+'/selection.json') as f: j=json.load(f)
                parent=j.get('continued_from_pct'); meta[k]=j
                if 'initial_indices' in j:
                    ss=set(s.loc[s['index'].isin(j['initial_indices']),'sample_id']); assert len(ss)==len(j['initial_indices']); assert seed not in initials or initials[seed]==ss,'Conflicting initial IDs'; initials[seed]=ss
            if b==2:
                ss=set(s.sample_id); assert seed not in initials or initials[seed]==ss; initials[seed]=ss
            checks.append(dict(zip(KEY,k),count_ok=len(s)==r['labeled_count'],unique_ids=s.sample_id.is_unique and s['index'].is_unique,confusion_metrics_ok=ok,validation_n=int(c.sum()),metadata_parent=parent))
    if not rows: raise ValueError(f'No run histories in {path}')
    return pd.DataFrame(rows),samples,cms,meta,checks,initials

def auc(g,metric):
    g=g.sort_values('label_pct'); x=g.label_pct.to_numpy(float); y=g[metric].to_numpy(float)
    return float(np.sum(np.diff(x)*(y[1:]+y[:-1])/2)/(x[-1]-x[0])) if len(x)>1 else np.nan

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('morphology'); p.add_argument('--baseline'); p.add_argument('--out',default='pal_csv_analysis'); p.add_argument('--budgets',nargs='+',type=float,default=[5,10,20,30,40]); p.add_argument('--no-plots',action='store_true'); p.add_argument('--dpi',type=int,default=300); a=p.parse_args()
    budgets=sorted(set(a.budgets)); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    data=[]; samples={}; cms={}; meta={}; checks=[]; initial={}
    for path,arch in [(a.morphology,'morphology'),(a.baseline,'resnet50')]:
        if not path: continue
        d,s,c,m,ch,i=load(path,arch); data.append(d); samples.update(s); cms.update(c); meta.update(m); checks+=ch; initial.update({(arch,seed):v for seed,v in i.items()})
    df=pd.concat(data,ignore_index=True).sort_values(KEY); df.to_csv(out/'all_runs.csv',index=False)
    audit=pd.DataFrame(checks); lineage=[]; classrows=[]; perclass=[]; conferrors=[]; acquired={}
    for (arch,method,seed),g in df.groupby(KEY[:3]):
        prev=initial.get((arch,seed)); prevb=2 if prev is not None else None
        for r in g.sort_values('label_pct').itertuples():
            b=r.label_pct; k=(arch,method,seed,b); s=samples[k]; cur=set(s.sample_id); prior=prev if prev is not None else set(); new=cur-prior if b!=2 else cur; acquired[k]=new
            parent=meta.get(k,{}).get('continued_from_pct'); expected=prevb if b!=2 else None
            nested=prior<=cur if prev is not None else None; countmatch=len(new)==r.acquired if b!=2 and prev is not None else None
            ok=(nested is not False and countmatch is not False and (parent is None or expected is None or float(parent)==expected))
            lineage.append(dict(zip(KEY,k),previous_observed_budget=expected,recorded_parent=parent,nested=nested,new_count=len(new),reported_acquired=r.acquired,acquired_count_match=countmatch,initial_known=(arch,seed) in initial,valid_observed=ok))
            for label in sorted(s.revealed_label.unique()):
                ss=s[s.revealed_label==label]; classrows.append(dict(zip(KEY,k),class_id=label,class_name=CLASSES[int(label)],cumulative_count=len(ss),new_count=int(ss.sample_id.isin(new).sum()),cumulative_fraction=len(ss)/len(s)))
            c=cms[k]; pr=divide(c.diagonal(),c.sum(0)); rc=divide(c.diagonal(),c.sum(1)); f1=divide(2*pr*rc,pr+rc)
            for j,cl in enumerate(CLASSES):
                perclass.append(dict(zip(KEY,k),class_name=cl,support=int(c[j].sum()),tp=int(c[j,j]),fp=int(c[:,j].sum()-c[j,j]),fn=int(c[j].sum()-c[j,j]),precision=100*pr[j],recall=100*rc[j],f1=100*f1[j]))
                for l in range(8):
                    if j!=l and c[j,l]: conferrors.append(dict(zip(KEY,k),true_class=cl,predicted_class=CLASSES[l],count=int(c[j,l])))
            prev=cur; prevb=b
    lin=pd.DataFrame(lineage); pc=pd.DataFrame(perclass); cd=pd.DataFrame(classrows); audit=audit.merge(lin,on=KEY); audit['audit_ok']=audit[['count_ok','unique_ids','confusion_metrics_ok','valid_observed']].all(axis=1)
    for name,d in [('audit',audit),('class_distribution',cd),('per_class_metrics',pc),('confusion_errors',pd.DataFrame(conferrors))]: d.to_csv(out/f'{name}.csv',index=False)
    valid=df.merge(audit[KEY+['audit_ok']],on=KEY); valid=valid[valid.audit_ok & valid.label_pct.isin(budgets)]
    # AUC only on complete requested grid, never interpolate missing observations.
    phases={'full':budgets,'early_5_10':[5,10],'low_5_20':[5,10,20],'late_20_40':[20,30,40]}; aucrows=[]; thresholds=[]; stage=[]
    for k,g in valid.groupby(KEY[:3]):
        g=g.sort_values('label_pct'); contiguous=g.label_pct.tolist()==budgets
        for phase,grid in phases.items():
            if not set(grid)<=set(budgets): continue
            q=g[g.label_pct.isin(grid)]
            if len(grid)<2 or q.label_pct.tolist()!=grid: continue
            for metric in METRICS: aucrows.append(dict(zip(KEY[:3],k),phase=phase,metric=metric,nAULC=auc(q,metric),start=grid[0],end=grid[-1]))
        for metric,target in TARGETS:
            hit=(g[metric]*direction(metric)>=target*direction(metric)-1e-12).to_numpy(); ii=np.flatnonzero(hit); sustained=[i for i in ii if hit[i:].all()] if contiguous else []
            thresholds.append(dict(zip(KEY[:3],k),metric=metric,target=target,first_budget=g.iloc[ii[0]].label_pct if len(ii) else np.nan,first_labels=g.iloc[ii[0]].labeled_count if len(ii) else np.nan,sustained_budget=g.iloc[sustained[0]].label_pct if sustained else np.nan,complete_grid=contiguous))
        for i in range(1,len(g)):
            x,y=g.iloc[i-1],g.iloc[i]; n=y.labeled_count-x.labeled_count
            for metric in PRIMARY: stage.append(dict(zip(KEY[:3],k),from_budget=x.label_pct,to_budget=y.label_pct,metric=metric,gain_per_1000=direction(metric)*(y[metric]-x[metric])*1000/n))
    au=pd.DataFrame(aucrows); au.to_csv(out/'aulc.csv',index=False); pd.DataFrame(thresholds).to_csv(out/'label_efficiency.csv',index=False); pd.DataFrame(stage).to_csv(out/'stage_gains.csv',index=False)
    overlap=[]
    for (seed,b),g in df.groupby(['seed','label_pct']):
        keys=[(r.architecture,r.method,seed,b) for r in g.itertuples()]
        for k,l in combinations(keys,2):
            if k[0]!=l[0] and k[1]!=l[1]: continue
            x=set(samples[k].sample_id); y=set(samples[l].sample_id); ini=initial.get((k[0],seed),set())|initial.get((l[0],seed),set()); x-=ini; y-=ini; u=acquired[k]; v=acquired[l]
            overlap.append(dict(seed=seed,label_pct=b,architecture_a=k[0],method_a=k[1],architecture_b=l[0],method_b=l[1],jaccard=len(x&y)/len(x|y) if x|y else np.nan,round_jaccard=len(u&v)/len(u|v) if u|v else np.nan,initial_same=initial.get((k[0],seed))==initial.get((l[0],seed))))
    pd.DataFrame(overlap).to_csv(out/'selection_overlap.csv',index=False)
    valid.groupby(KEY[:3],as_index=False).agg(training_seconds=('training_seconds','sum'),stages=('label_pct','size'),mean_best_epoch=('best_epoch','mean')).to_csv(out/'training_cost.csv',index=False)
    # Check paired validation supports and initial ID sets; these do not prove evaluation image identity.
    b=valid[valid.architecture=='resnet50']; m=valid[valid.architecture=='morphology']; pairs=m.merge(b,on=KEY[1:],suffixes=('_morphology','_resnet50')); gains=[]; pair_audit=[]
    for r in pairs.to_dict('records'):
        k=('morphology',r['method'],r['seed'],r['label_pct']); l=('resnet50',*k[1:]); ids=initial.get((k[0],k[2])); ids2=initial.get((l[0],l[2])); init_ok=ids is not None and ids==ids2; supp=np.array_equal(cms[k].sum(1),cms[l].sum(1)); count=r['labeled_count_morphology']==r['labeled_count_resnet50']; same=set(samples[k].sample_id)==set(samples[l].sample_id); ok=init_ok and supp and count and (r['method']!='random' or same)
        pair_audit.append(dict(method=k[1],seed=k[2],label_pct=k[3],initial_same=init_ok,support_same=supp,count_same=count,labeled_set_same=same,comparable_observed=ok))
        if not ok: continue
        for metric in METRICS:
            x=r[metric+'_resnet50']; y=r[metric+'_morphology']; gains.append(dict(method=k[1],seed=k[2],label_pct=k[3],metric=metric,resnet50=x,morphology=y,gain=direction(metric)*(y-x)))
    ga=pd.DataFrame(gains); ga.to_csv(out/'paired_metrics.csv',index=False); pd.DataFrame(pair_audit).to_csv(out/'pair_audit.csv',index=False)
    if not au.empty:
        ag=au[au.architecture=='morphology'].merge(au[au.architecture=='resnet50'],on=['method','seed','phase','metric','start','end'],suffixes=('_morphology','_resnet50')); ag['gain']=(ag.nAULC_morphology-ag.nAULC_resnet50)*ag.metric.map(direction); ag.to_csv(out/'paired_aulc.csv',index=False)
    ranks=valid.copy()
    for metric in PRIMARY: ranks[metric+'_rank']=ranks.groupby(['architecture','seed','label_pct'])[metric].rank(ascending=direction(metric)<0,method='min')
    ranks.to_csv(out/'rank_by_budget.csv',index=False)
    # Within-architecture AL gains relative to random, and interaction contrast.
    rv=valid[valid.method=='random']; others=valid.merge(rv,on=['architecture','seed','label_pct'],suffixes=('','_random')); rr=[]
    for r in others.to_dict('records'):
        for metric in PRIMARY: rr.append(dict(architecture=r['architecture'],method=r['method'],seed=r['seed'],label_pct=r['label_pct'],metric=metric,gain_vs_random=direction(metric)*(r[metric]-r[metric+'_random'])))
    rg=pd.DataFrame(rr); rg.to_csv(out/'gain_vs_random.csv',index=False)
    if not rg.empty:
        inter=rg[rg.architecture=='morphology'].merge(rg[rg.architecture=='resnet50'],on=['method','seed','label_pct','metric'],suffixes=('_morphology','_resnet50')); inter['interaction']=inter.gain_vs_random_morphology-inter.gain_vs_random_resnet50; inter.to_csv(out/'architecture_method_interaction.csv',index=False)
    # Direct comparisons with the strongest prior same-architecture method.
    margin=valid[valid.method=='margin']
    mm=valid[valid.method=='uherding_margin'].merge(margin,on=['architecture','seed','label_pct'],suffixes=('','_margin'))
    direct=[]
    for r in mm.to_dict('records'):
        for metric in METRICS:
            direct.append(dict(architecture=r['architecture'],seed=r['seed'],label_pct=r['label_pct'],metric=metric,uherding=r[metric],margin=r[metric+'_margin'],gain=direction(metric)*(r[metric]-r[metric+'_margin'])))
    pd.DataFrame(direct,columns=['architecture','seed','label_pct','metric','uherding','margin','gain']).to_csv(out/'uherding_vs_margin.csv',index=False)
    costs=[]
    for path,arch in [(a.morphology,'morphology'),(a.baseline,'resnet50')]:
        if not path: continue
        with source(path) as (names,op):
            for n in names:
                match=re.search(r'(?:^|/)single_(\d+)pct/uherding_margin/seed_(\d+)/acquisition_diagnostics\.json$',n)
                if match:
                    with op(n) as f: d=json.load(f)
                    costs.append(dict(architecture=arch,label_pct=int(match[1]),seed=int(match[2]),**d))
    pd.DataFrame(costs).to_csv(out/'uherding_acquisition_cost.csv',index=False)
    typi=valid[valid.method.isin(['typiclust_classifier','typiclust_morphology'])]
    comparisons=[]
    for other in ['margin','entropy','uherding_margin','typiclust_classifier']:
        mm=typi.merge(valid[valid.method==other],on=['architecture','seed','label_pct'],suffixes=('','_ref'))
        for r in mm.to_dict('records'):
            if r['method']==other: continue
            for metric in METRICS:
                comparisons.append(dict(architecture=r['architecture'],method=r['method'],reference=other,seed=r['seed'],label_pct=r['label_pct'],metric=metric,value=r[metric],reference_value=r[metric+'_ref'],gain=direction(metric)*(r[metric]-r[metric+'_ref'])))
    pd.DataFrame(comparisons,columns=['architecture','method','reference','seed','label_pct','metric','value','reference_value','gain']).to_csv(out/'typiclust_comparison.csv',index=False)
    costs=[]
    for path,arch in [(a.morphology,'morphology'),(a.baseline,'resnet50')]:
        if not path: continue
        with source(path) as (names,op):
            for n in names:
                match=re.search(r'(?:^|/)single_(\d+)pct/(typiclust_classifier|typiclust_morphology)/seed_(\d+)/acquisition_diagnostics\.json$',n)
                if match:
                    with op(n) as f: d=json.load(f)
                    costs.append(dict(architecture=arch,method=match[2],label_pct=int(match[1]),seed=int(match[3]),**d))
    pd.DataFrame(costs).to_csv(out/'typiclust_acquisition_cost.csv',index=False)
    upstream_rows=[]
    for path,arch in [(a.baseline,'resnet50'),(a.morphology,'morphology')]:
        if not path: continue
        with source(path) as (names,op):
            for n in names:
                match=re.search(r'(?:^|/)single_(\d+)pct/(uherding_upstream_margin|typiclust_upstream_classifier|typiclust_upstream_morphology)/seed_(\d+)/acquisition_diagnostics\.json$',n)
                if match:
                    with op(n) as f: d=json.load(f)
                    prov=d.pop('provenance',{})
                    d.pop('algorithm',None)
                    upstream_rows.append(dict(architecture=arch,label_pct=int(match[1]),method=match[2],seed=int(match[3]),**d,recorded_commit=prov.get('recorded_commit'),source_lock_sha256=prov.get('source_lock_sha256')))
    pd.DataFrame(upstream_rows).to_csv(out/'upstream_geometry_cost.csv',index=False)
    tailor_rows=[]; tailor_cost=[]; tailor_compare=[]
    for k, selection in meta.items():
        if k[1] not in {'tailor_div','tailor_random_meta','tailor_upstream_div'} or 'tailor_state' not in selection: continue
        state=selection['tailor_state']; weights=state['class_weights']; counts=np.asarray(state['arm_class_counts'])
        # Effective Dirichlet alpha in original code = positive statistics + 1.
        before=np.asarray(state['stats_before'])[0]+1 if 'stats_before' in state else np.asarray(state['alpha_before'])
        after=np.asarray(state['stats_after'])[0]+1 if 'stats_after' in state else np.asarray(state['alpha_after'])
        for i,arm in enumerate(state['arms']):
            for c,cl in enumerate(CLASSES):
                tailor_rows.append(dict(zip(KEY,k),arm=arm,class_name=cl,count=int(counts[i,c]),weight=weights[c],reward=counts[i,c]*weights[c],alpha_before=before[i,c],alpha_after=after[i,c]))
        tailor_cost.append(dict(zip(KEY,k),reward_sum=state['reward_sum'],inference_seconds=state['inference_seconds'],total_acquisition_seconds=state['total_acquisition_seconds']))
    for r in valid[valid.method.isin(['tailor_div','tailor_random_meta','tailor_upstream_div'])].to_dict('records'):
        refs=valid[(valid.architecture==r['architecture'])&(valid.seed==r['seed'])&(valid.label_pct==r['label_pct'])&(~valid.method.eq(r['method']))]
        for ref in refs.to_dict('records'):
            for metric in PRIMARY:
                tailor_compare.append(dict(architecture=r['architecture'],method=r['method'],seed=r['seed'],label_pct=r['label_pct'],reference=ref['method'],metric=metric,value=r[metric],reference_value=ref[metric],gain=direction(metric)*(r[metric]-ref[metric])))
    pd.DataFrame(tailor_rows,columns=KEY+['arm','class_name','count','weight','reward','alpha_before','alpha_after']).to_csv(out/'tailor_arm_distribution.csv',index=False)
    pd.DataFrame(tailor_cost,columns=KEY+['reward_sum','inference_seconds','total_acquisition_seconds']).to_csv(out/'tailor_acquisition_cost.csv',index=False)
    pd.DataFrame(tailor_compare,columns=KEY+['reference','metric','value','reference_value','gain']).to_csv(out/'tailor_comparison.csv',index=False)
    (out/'notes.txt').write_text('CSV-only analysis. Positive gains always favor morphology or non-random acquisition. No individual probabilities, calibration, epoch-level curves or statistical significance inferred. Observed sample nesting is not checkpoint lineage verification. Class names follow GrainSet label order. AULC uses trapezoids on complete requested grids only; warm-up excluded by default. Thresholds are first observed or sustained through requested grid, not guaranteed out-of-sample. Training time excludes acquisition and feature extraction unless logged in source.\n')
    if not a.no_plots: plot(valid,ga,au,out,a.dpi)
    print(f'Loaded {len(df)} runs; {len(valid)} valid runs on requested budgets; {len(pairs)} candidate pairs; {len(ga)//len(METRICS)} accepted pairs. Output: {out}')

def plot(df,ga,au,out,dpi):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=out/'figures'; folder.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout(); fig.savefig(folder/(name+'.png'),dpi=dpi); fig.savefig(folder/(name+'.svg')); plt.close(fig)
    colors={m:c for m,c in zip(METHODS,['#555555','#0072B2','#009E73','#D55E00','#CC79A7','#56B4E9','#882255','#999933','#007F73','#A35C00','#005A8C','#B22222','#6A3D9A','#507D2A'])}
    for metric in PRIMARY:
        fig,ax=plt.subplots(figsize=(8,5))
        for (arch,method),g in df.groupby(['architecture','method']):
            q=g.groupby('label_pct')[metric].mean(); ax.plot(q.index,q.values,marker='o',linestyle='-' if arch=='morphology' else '--',color=colors.get(method),label=f'{method} / {arch}')
        ax.set(xlabel='Labeled budget (%)',ylabel=metric.replace('val_','').replace('_',' ')); ax.grid(alpha=.2); ax.legend(fontsize=7,ncol=2); save(fig,metric)
        if not ga.empty:
            q=ga[ga.metric==metric].pivot_table(index='method',columns='label_pct',values='gain').reindex(METHODS).dropna(how='all'); fig,ax=plt.subplots(figsize=(7,3.6)); v=max(abs(q.to_numpy()[np.isfinite(q.to_numpy())]).max(),1e-9); im=ax.imshow(q,cmap='RdBu',vmin=-v,vmax=v,aspect='auto'); ax.set_xticks(range(len(q.columns)),[f'{x:g}%' for x in q.columns]); ax.set_yticks(range(len(q)),q.index)
            for i in range(len(q)):
                for j in range(len(q.columns)):
                    x=q.iloc[i,j]; ax.text(j,i,f'{x:+.3f}' if np.isfinite(x) else '—',ha='center',va='center',fontsize=8)
            fig.colorbar(im,ax=ax,label='Gain (positive favors morphology)'); ax.set_title(metric.replace('val_','')); save(fig,'gain_'+metric)
if __name__=='__main__': main()
