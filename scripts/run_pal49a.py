#!/usr/bin/env python3
"""PAL49-A: fixed Fisher quota ablation, reusing PAL48-B protocol and shared 5% parent."""
from __future__ import annotations
import argparse, csv, fcntl, hashlib, platform, time
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
import sklearn
import run_pal48s_extension as sx
s=sx.s; a=s.a; ROOT=a.ROOT
require, read, sha=s.require,s.read,s.sha
CASES={'Lite-Fisher':('rgb','fisher'), 'Full-Fisher':('true_morph','fisher')}
SOURCE_PAL48B_SHA256='87cd48e22e8e5973e4af4cca97344744ffefdda1f9b5f555ce624350d7919c3b'
BUDGETS=(10,20,30,40)
PARAMS=dict(rho=.25, dimension=32, ridge=1., block=64, rates=[.01,.02,.05,.10], sizes=[100,200,500], repetitions=4, feature_clip=10., projection_seed=48032)


def head_fit(zl, zu, y, params):
    """Fit the same binary impurity surrogate in both experimental arms; no pool labels."""
    zl=np.asarray(zl,dtype=np.float64); zu=np.asarray(zu,dtype=np.float64)
    require(zl.ndim==zu.ndim==2 and zl.shape[1]==zu.shape[1] and len(zl)==len(y),'Invalid feature shapes')
    require(np.isfinite(zl).all() and np.isfinite(zu).all(),'Nonfinite embeddings')
    mean=zl.mean(0); scale=np.maximum(zl.std(0),1e-6)
    def transform(z):
        z=np.clip((z-mean)/scale,-params['feature_clip'],params['feature_clip'])
        return np.column_stack((z,np.ones(len(z))))
    zl,zu=transform(zl),transform(zu); y=np.asarray(y)==7
    require(len(np.unique(y))==2,'Binary head requires labeled IM and non-IM; no hidden-label fallback')
    model=LogisticRegression(C=1./params['ridge'],fit_intercept=False,solver='lbfgs',max_iter=1000,tol=1e-8)
    model.fit(zl,y.astype(int)); require(int(model.n_iter_[0])<1000,'Binary surrogate did not converge')
    ql=model.predict_proba(zl)[:,1]; qu=model.predict_proba(zu)[:,1]
    require(np.isfinite(qu).all(),'Invalid surrogate probabilities')
    return zl,zu,ql,qu,model.coef_.ravel(),mean,scale


def precision(z,q,ridge):
    return ridge*np.eye(z.shape[1])+(z.T*(q*(1-q)))@z


def proxy_bags(z,q,params,seed):
    """Label-free pseudo-bags; nominal mixture is NOT measured true impurity prevalence."""
    rng=np.random.default_rng(seed); w=np.clip(q,1e-9,1-1e-9)
    pos=w/w.sum(); neg=(1-w)/(1-w).sum(); grad=z*(q*(1-q))[:,None]
    gs=[]; indices=[]; offsets=[0]
    for size in params['sizes']:
        for rate in params['rates']:
            n=int(round(size*rate))
            for _ in range(params['repetitions']):
                ix=np.concatenate((rng.choice(len(q),n,replace=True,p=pos),rng.choice(len(q),size-n,replace=True,p=neg)))
                gs.append(grad[ix].mean(0)); indices.extend(ix.tolist()); offsets.append(len(indices))
    return np.asarray(gs),np.asarray(indices,dtype=np.int64),np.asarray(offsets,dtype=np.int64)


def fisher_scores(z,q,prec,g):
    # solve rather than form an explicit inverse; all operations in float64.
    v=np.linalg.solve(prec,z.T).T
    w=q*(1-q); denom=1+w*np.einsum('ij,ij->i',z,v)
    out=w*np.mean((v@g.T)**2,axis=1)/denom
    require(np.isfinite(out).all() and np.all(out>=-1e-14),'Invalid Fisher score')
    return out


def rank_select(pool,scores,k):
    return np.lexsort((pool,-scores))[:k]


def quant_select(pool,z,q,zl,ql,g,classification_ids,k,kind,params):
    mask=~np.isin(pool,classification_ids); require(mask.sum()>=k,'Insufficient remaining pool')
    initial=precision(zl,ql,params['ridge']); chosen=~mask
    # Condition on the expected information from classification queries, before observing labels.
    p=initial+(z[chosen].T*(q[chosen]*(1-q[chosen])))@z[chosen]
    first=fisher_scores(z,q,p,g) if kind=='fisher' else 4*q*(1-q)
    scores=first.copy(); ids=[]; picked_scores=[]
    if kind=='binary':
        ix=np.flatnonzero(mask); ix=ix[rank_select(pool[ix],scores[ix],k)]
        return pool[ix],scores[ix],first
    # Block greedy approximation; expected covariance is updated between blocks, not each item.
    while len(ids)<k:
        avail=np.flatnonzero(mask); n=min(params['block'],k-len(ids))
        ix=avail[rank_select(pool[avail],scores[avail],n)]
        ids.extend(pool[ix].tolist()); picked_scores.extend(scores[ix].tolist()); mask[ix]=False
        p+=(z[ix].T*(q[ix]*(1-q[ix])))@z[ix]
        if len(ids)<k:
            scores[mask]=fisher_scores(z[mask],q[mask],p,g)
    return np.asarray(ids,dtype=np.int64),np.asarray(picked_scores),first


@torch.no_grad()
def infer_projected(model,manifest,ids,variant,tf,proto,device,params):
    # The dataset receives only paths, optional cached morphology and IDs; no labels.
    ds=a.al.UnlabeledDataset(manifest.paths,ids,tf,manifest.morphology if variant=='true_morph' else None)
    loader=a.al.make_loader(ds,proto['pool_batch_size'],0,device=device); model.eval()
    seen=[]; logits=[]; features=[]; projection=None
    for x,i in loader:
        with torch.autocast(device_type='cuda',enabled=str(device).startswith('cuda')):
            zz,ff=a.forward_model(model,a.move_inputs(x,device),True)
        f=ff.float().cpu().numpy()
        if projection is None:
            projection=np.random.default_rng(params['projection_seed']).normal(0,1/np.sqrt(params['dimension']),(f.shape[1],params['dimension'])).astype(np.float32)
        features.append(f@projection); logits.append(zz.float().cpu().numpy()); seen.extend(i.tolist())
    z=np.concatenate(logits); f=np.concatenate(features)
    require(np.array_equal(seen,ids) and z.shape==(len(ids),8) and np.isfinite(z).all() and np.isfinite(f).all(),'Invalid projected inference')
    return z,f,projection


def validate(path,previous,initial,n,budget,meta):
    r=read(path/'acquisition.json'); q=r['queried_indices']; pool=a.al.complement(n,previous)
    require(r['metadata']==meta and r['initial_indices']==initial and r['previous_labeled_count']==len(previous),'Acquisition metadata changed')
    require(r['acquisition_executed'] is True and r['labeled_indices']==previous+q and len(previous)+len(q)==round(n*budget/100) and len(set(previous+q))==len(previous)+len(q) and set(q)<=set(pool.tolist()),'Invalid online selection')
    a.cr.verify_hash(path/'pool_predictions.npz',r['pool_predictions_sha256'])
    a.cr.verify_hash(path/'quantification_state.npz',r['quantification_state_sha256'])
    c=r['classification_indices']; qi=r['quantification_indices']; kq=len(q)-int(np.floor((1-meta['params']['rho'])*len(q)))
    require(q==c+qi and len(qi)==kq and r['diagnostics']['rms']['selected_indices']==c and r['diagnostics']['rms']['provenance']==meta['rms_provenance'],'Quota/RMS mismatch')
    with np.load(path/'pool_predictions.npz',allow_pickle=False) as pp,np.load(path/'quantification_state.npz',allow_pickle=False) as st:
        require(np.array_equal(pp['pool_indices'],pool) and pp['logits'].shape==pp['probabilities'].shape==(len(pool),8) and np.isfinite(pp['logits']).all() and np.allclose(pp['probabilities'].sum(1),1,atol=1e-6),'Bad pool prediction artifact')
        require(r['diagnostics']['rms']['logits_sha256']==a.array_sha(pp['logits']) and r['diagnostics']['rms']['pool_sha256']==a.array_sha(pool),'RMS digest mismatch')
        require(np.array_equal(st['labeled_indices'],previous) and st['z_pool'].shape[0]==len(pool) and np.array_equal(pp['im_surrogate_probability'],st['q_pool']),'Quantification state mismatch')
        require(not any('label' in key for key in pp.files),'Unexpected pool label field')
        require(np.isfinite(st['z_pool']).all() and np.isfinite(st['z_labeled']).all() and np.all((st['q_pool']>=0)&(st['q_pool']<=1)) and np.all((st['q_labeled']>=0)&(st['q_labeled']<=1)),'Invalid saved surrogate')
        require(r['diagnostics']['rms']['selected_count']==len(c) and r['diagnostics']['rms']['pool_size']==len(pool),'RMS counts mismatch')
        got,_,_=quant_select(pool,st['z_pool'],st['q_pool'],st['z_labeled'],st['q_labeled'],st['bag_gradients'],c,kq,meta['objective'],meta['params'])
        require(got.tolist()==qi,'Quantification rank mismatch')
    return r


def acquire(path,parent,previous,initial,budget,variant,kind,proto,context,data,device,params,seed=42):
    path.mkdir(parents=True,exist_ok=True); manifest=data['rgb' if variant=='rgb' else 'morph'][0]
    n=len(manifest); pool=a.al.complement(n,previous); k=round(n*budget/100)-len(previous)
    kc=int(np.floor((1-params['rho'])*k)); kq=k-kc; require(0<kc<k and k<=len(pool),'Invalid query quotas')
    require(read(parent/'selection.json')['labeled_indices']==previous,'Parent selection mismatch')
    meta=dict(seed=seed,budget=budget,acquisition_model=variant,objective=kind,protocol=proto,context=context,params=params,parent=a.parent_binding(parent),rms_provenance=context['rms_provenance'])
    if (path/'acquisition.json').exists():
        print('[SKIP QUERY]',path,flush=True); return validate(path,previous,initial,n,budget,meta)
    require(not (path/'target_rgb').exists(),'Orphan target training')
    a.reset_peak(device); t=time.perf_counter(); model=a.p47.make_model(a.al,variant,proto['backend'],False).to(device); a.al.load_weights(model,parent/'best.pt',device); a.sync(device); load=time.perf_counter()-t
    _,tf=a.al.make_transforms(proto['image_size']); t=time.perf_counter()
    logits,zu,pr=infer_projected(model,manifest,pool,variant,tf,proto,device,params); a.sync(device); pool_s=time.perf_counter()-t
    t=time.perf_counter(); _,zl,pl=infer_projected(model,manifest,np.asarray(previous,dtype=np.int64),variant,tf,proto,device,params); a.sync(device); labeled_s=time.perf_counter()-t
    require(np.array_equal(pr,pl),'Projection mismatch'); alloc,reserved=a.peak(device); del model
    if str(device).startswith('cuda'):torch.cuda.empty_cache()
    t=time.perf_counter(); zl,zu,ql,qu,w,mean,scale=head_fit(zl,zu,np.asarray(manifest.labels)[previous],params); head_s=time.perf_counter()-t
    t=time.perf_counter(); c,rd=a.rms.query(logits,pool,kc,seed+10007*budget,proto['pool_batch_size']); rms_s=time.perf_counter()-t
    t=time.perf_counter(); g,bagids,offsets=proxy_bags(zu,qu,params,seed+48000+budget)
    qi,qs,first=quant_select(pool,zu,qu,zl,ql,g,c,kq,kind,params)
    p0=precision(zl,ql,params['ridge'])
    def add(p,ids):
        mask=np.isin(pool,ids); return p+(zu[mask].T*(qu[mask]*(1-qu[mask])))@zu[mask]
    def variance(p):return float(np.mean(np.einsum('ij,ij->i',g,np.linalg.solve(p,g.T).T)))
    pc=add(p0,c); pq=add(pc,qi)
    variance_before=variance(p0); variance_after_classification=variance(pc); variance_after_all=variance(pq)
    quant_s=time.perf_counter()-t
    prob=torch.from_numpy(logits).softmax(1).numpy()
    a.save_npz(path/'pool_predictions.npz',pool_indices=pool,logits=logits,probabilities=prob,im_surrogate_probability=qu,initial_quantification_score=first)
    a.save_npz(path/'quantification_state.npz',labeled_indices=np.asarray(previous),z_pool=zu,z_labeled=zl,q_pool=qu,q_labeled=ql,head_weights=w,feature_mean=mean,feature_scale=scale,projection=pr,bag_gradients=g,bag_pool_positions=bagids,bag_offsets=offsets,selected_quantification_scores=qs)
    q=c.tolist()+qi.tolist(); d=dict(rms=rd,model_load_seconds=load,inference_seconds=pool_s,labeled_inference_seconds=labeled_s,head_fit_seconds=head_s,rms_seconds=rms_s,quantification_seconds=quant_s,selector_wall_seconds=head_s+rms_s+quant_s,total_acquisition_seconds=load+pool_s+labeled_s+head_s+rms_s+quant_s,pool_model_peak_allocated_bytes=alloc,pool_model_peak_reserved_bytes=reserved,classification_count=kc,quantification_count=kq,proxy_variance_before=variance_before,proxy_variance_after_classification=variance_after_classification,proxy_variance_after_all=variance_after_all)
    r=dict(metadata=meta,initial_indices=initial,previous_labeled_count=len(previous),acquisition_executed=True,queried_indices=q,classification_indices=c.tolist(),quantification_indices=qi.tolist(),labeled_indices=previous+q,diagnostics=d,pool_predictions_sha256=sha(path/'pool_predictions.npz'),quantification_state_sha256=sha(path/'quantification_state.npz'))
    a.al.atomic_json(r,path/'acquisition.json'); print(f'[QUERY] {kind} {variant} {budget}% RMS={kc} quant={kq} time={d["total_acquisition_seconds"]:.3f}s',flush=True)
    return validate(path,previous,initial,n,budget,meta)


def case_context(ctx,case,source,params):
    return dict(ctx,version='pal49a_fixed_quota_v1',case=case,first_stage=source['binding'],params=params,code_sha256_pal49a=sha(Path(__file__)),source_pal48b_sha256=SOURCE_PAL48B_SHA256,extension_setup_sha256=sha(Path(sx.__file__)),sklearn_version=sklearn.__version__,schedule='shared_morphology_margin_to_5_then_rms_quantification',test_evaluation=False)


def execute(out,case,source,shared,proto,ctx,data,device,budgets,params):
    variant,kind=CASES[case]; cc=case_context(ctx,case,source,params); previous=source['ids']; old=source['path']; oldbudget=5
    for b in budgets:
        if variant=='true_morph':
            if oldbudget==5:parent=shared
            else:
                parent=out/case/f'selector_{oldbudget}pct'; bind=dict(parent_acquisition_sha256=sha(old/'acquisition.json'),target=a.parent_binding(old/'target_rgb'))
                a.train_model(parent,variant,previous,42,oldbudget,proto,dict(cc,role='quantification_selector'),bind,data,device)
        else:parent=old/'target_rgb'
        path=out/case/f'single_{b}pct'
        q=acquire(path,parent,previous,source['initial'],b,variant,kind,proto,cc,data,device,params)
        a.train_model(path/'target_rgb','rgb',q['labeled_indices'],42,b,proto,cc,{'acquisition_sha256':sha(path/'acquisition.json')},data,device)
        previous=q['labeled_indices']; old=path; oldbudget=b


def summarize(out,source,shared,proto,ctx,n,params):
    rows=[]; integrated=[]; classes=[]
    for case,(variant,kind) in CASES.items():
        cc=case_context(ctx,case,source,params); previous=source['ids']; old=source['path']; oldbudget=5
        records=[(5,old,source['query'],source['target'],None,True)]
        for b in BUDGETS:
            path=out/case/f'single_{b}pct'
            if not (path/'target_rgb/result.json').exists():break
            aux=None
            if variant=='true_morph':
                parent=shared if oldbudget==5 else out/case/f'selector_{oldbudget}pct'
                aux=read(parent/'result.json')
            else:parent=old/'target_rgb'
            meta=dict(seed=42,budget=b,acquisition_model=variant,objective=kind,protocol=proto,context=cc,params=params,parent=a.parent_binding(parent),rms_provenance=ctx['rms_provenance'])
            q=validate(path,previous,source['initial'],n,b,meta)
            r=s.verify_model(path/'target_rgb','rgb',q['labeled_indices'],42,b,proto,cc,{'acquisition_sha256':sha(path/'acquisition.json')})
            records.append((b,path,q,r,aux,False)); previous=q['labeled_indices'];old=path;oldbudget=b
        if len(records)==1:continue
        rr=[];tag=dict(case=case,seed=42,rho=params['rho'],acquisition_model=variant,objective=kind,target_classifier='rgb')
        for b,path,q,r,aux,reused in records:
            d=q['diagnostics']; m=r['metrics']; row=dict(tag,**{k:v for k,v in m.items() if k!='seed'},reused_parent=reused,query_count=len(q['queried_indices']),classification_count=d.get('classification_count',len(q['queried_indices'])),quantification_count=d.get('quantification_count',0),total_acquisition_seconds=d['total_acquisition_seconds'],pool_inference_seconds=d['inference_seconds'],labeled_inference_seconds=d.get('labeled_inference_seconds',0),head_fit_seconds=d.get('head_fit_seconds',0),quantification_seconds=d.get('quantification_seconds',0),proxy_variance_before=d.get('proxy_variance_before',''),proxy_variance_after_classification=d.get('proxy_variance_after_classification',''),proxy_variance_after_all=d.get('proxy_variance_after_all',''),aux_training_seconds=aux['metrics']['training_seconds'] if aux else 0.,aux_timing_partial=aux['metrics']['timing_partial'] if aux else False,result_path=str(path/'target_rgb'))
            rows.append(row);rr.append(row)
            with (path/'target_rgb/labeled_samples.csv').open(newline='') as f: ls=list(csv.DictReader(f))
            require([int(x['index']) for x in ls]==q['labeled_indices'],'CSV mismatch'); y=np.array([int(x['revealed_label']) for x in ls]); start=q['previous_labeled_count']; cut=start+row['classification_count']
            for k,name in enumerate(('NOR','F&S','SD','MY','AP','BN','UN','IM')):classes.append(dict(tag,budget=b,class_name=name,class_id=k,classification_query_count=int((y[start:cut]==k).sum()),quantification_query_count=int((y[cut:]==k).sum()),cumulative_count=int((y==k).sum())))
        for end in BUDGETS:
            rs=[r for r in rr if r['label_pct']<=end];bs=[r['label_pct'] for r in rs]
            if bs[-1]!=end:continue
            weights=np.diff(bs)/(bs[-1]-bs[0]);row=dict(tag,interval=f'5-{end}',f1_5=rs[0]['val_macro_f1'],f1_end=rs[-1]['val_macro_f1'])
            for k in a.cr.METRICS:
                x=np.array([r[k] for r in rs]);row['nAULC_'+k]=float(np.sum(weights*(x[:-1]+x[1:])/2))
            row.update(shared_warmup_seconds=source['warm']['metrics']['training_seconds'],target_training_seconds=sum(r['training_seconds'] for r in rs),aux_training_seconds=sum(r['aux_training_seconds'] for r in rs),total_acquisition_seconds=sum(r['total_acquisition_seconds'] for r in rs),timing_partial=bool(source['warm']['metrics']['timing_partial'] or any(r['timing_partial'] or r['aux_timing_partial'] for r in rs)))
            row['trajectory_seconds_excluding_cache_and_audit']=sum(row[k] for k in ('shared_warmup_seconds','target_training_seconds','aux_training_seconds','total_acquisition_seconds'));integrated.append(row)
    for name,rs in [('summary',rows),('integrated',integrated),('acquisition_classes',classes)]:a.cr.csv_atomic(out/(name+'.csv'),rs)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--max-budget',type=int,choices=BUDGETS,default=10);p.add_argument('--cases',nargs='+',choices=CASES,default=list(CASES));p.add_argument('--rho',type=int,choices=(10,50),required=True,help='Quantification quota percent (10 or 50)');p.add_argument('--dry-run',action='store_true');args=p.parse_args()
    require(sha(Path(__file__).with_name('run_pal48b.py'))==SOURCE_PAL48B_SHA256,'PAL48-B source differs from the archived experimental runner')
    params=dict(PARAMS,rho=args.rho/100.)
    require(len(set(args.cases))==len(args.cases),'Duplicate cases')
    source,switched,src,proto,ctx,data,device=sx.setup(args.dry_run); v=src['margin']; shared=s.shared(switched,42,'margin'); n=len(data['rgb'][0]); budgets=[b for b in BUDGETS if b<=args.max_budget]
    common=dict(ctx,first_method='margin',first_stage=v['binding']); s.verify_model(shared,'true_morph',v['ids'],42,5,proto,dict(common,role='shared_fusion_selector'),v['binding'])
    total=len(budgets)*len(args.cases)+(len(budgets)-1)*sum(CASES[c][0]=='true_morph' for c in args.cases)
    print(f'[PLAN] {args.cases}, budgets={budgets}; up to {total} new model trainings; reused 5% RGB and fusion; rho={params["rho"]}',flush=True)
    if args.dry_run:return
    out=ROOT/'runs/pal49a'/f'rho_{args.rho:02d}'/'seed_42';out.mkdir(parents=True,exist_ok=True)
    with (source/'.run.lock').open('a') as sl,(switched/'.run.lock').open('a') as wl,(out/'.run.lock').open('a') as lock:
        fcntl.flock(sl,fcntl.LOCK_SH|fcntl.LOCK_NB);fcntl.flock(wl,fcntl.LOCK_SH|fcntl.LOCK_NB);fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        v=s.sources(source,42,n,proto,read(a.warm_path(source,42,'morph_only')/'result.json')['config']['context'],('margin',))['margin']
        s.verify_model(shared,'true_morph',v['ids'],42,5,proto,dict(common,role='shared_fusion_selector'),v['binding'])
        for case in args.cases:
            execute(out,case,v,shared,proto,ctx,data,device,budgets,params);summarize(out,v,shared,proto,ctx,n,params)
    print('[COMPLETED]',out,flush=True)

if __name__=='__main__':main()
