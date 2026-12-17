#!/usr/bin/env python3
"""PAL51 development ONLY: factorial A, adaptive quota B, adaptive representation C."""
from __future__ import annotations
import argparse, csv, fcntl, json, time
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
import run_pal50_final as p
from pal51_policy import (QUOTAS, MIN_GAIN, RETAIN, GATE_THRESHOLD_PP, DECAY,
                          candidate_plan, choose_quota, quota_count, variance,
                          information_update, labeled_split)

a,b=p.a,p.b
ROOT=p.ROOT; require,read,sha=p.require,p.read,p.sha
BUDGETS=p.BUDGETS; SEEDS=(51,52,53)
# first: morph/fusion or readiness; policy after 5%: constant fraction, decay, or adaptive.
CASES={
    'Full-FusionFirst-RMS':('fusion',0.),
    'Full-FusionFirst-Fisher':('fusion',.25),
    'Full-RMS':('morph',0.),
    'MQAL-Full':('morph',.25),
    'MQAL-Decay':('morph','decay'),
    'MQAL-AdaptiveQ':('morph','adaptive'),
    'MQAL-AdaptiveSwitch':('gate',.25),
    'AMQAL':('gate','adaptive'),
    'Morph-Always-RMS':('always_morph',0.),
}
GROUPS={
    'A':('Full-FusionFirst-RMS','Full-FusionFirst-Fisher','Full-RMS','MQAL-Full'),
    'B':('Full-RMS','MQAL-Full','MQAL-Decay','MQAL-AdaptiveQ'),
    'C':('MQAL-Full','MQAL-AdaptiveQ','MQAL-AdaptiveSwitch','AMQAL'),
    'M':('Full-RMS','Full-FusionFirst-RMS','Morph-Always-RMS'),
}
def methods_for(groups):
    return list(dict.fromkeys(c for group in groups for c in GROUPS[group]))

def setup(dry):
    proto,old,data,test,device=p.setup(dry)
    # p.setup verifies the locked manifests/cache/runtime. Test manifest is read only for
    # integrity; neither training nor readiness/quota decisions receive it.
    code={str(f.relative_to(ROOT)):sha(f) for f in
          (Path(__file__),Path(__file__).with_name('pal51_policy.py'),Path(p.__file__))}
    ctx=dict(old,version='pal51_adaptive_v1',pal51_code=code,policy=dict(
        quotas=list(QUOTAS),min_gain=MIN_GAIN,retain=RETAIN,gate_threshold_pp=GATE_THRESHOLD_PP,
        decay={str(k):v for k,v in DECAY.items()},inner_holdout=.20,
        gate='one_way_current_labeled_stratified_holdout',initial_query='margin_any_rep',
        later_query='RMS_and_optional_Fisher_any_rep'))
    p.preflight(['RMS'])
    return proto,ctx,data,test,device

def prepare_output(out,ctx):
    out.mkdir(parents=True,exist_ok=True)
    f=out/'provenance.json'
    if f.exists():require(read(f)==ctx,'Changed PAL51 configuration/source; use a new output directory')
    else:a.al.atomic_json(ctx,f)

def subset(manifest,ids):
    ids=np.asarray(ids,dtype=np.int64)
    return replace(manifest,paths=tuple(manifest.paths[i] for i in ids),
                   labels=np.asarray(manifest.labels)[ids].copy(),
                   morphology=None if manifest.morphology is None else manifest.morphology[ids].copy())

def gate(path,ids,seed,budget,proto,ctx,data,device):
    """Use only current labels; inner holdout serves as readiness/early stopping, not test."""
    path.mkdir(parents=True,exist_ok=True)
    tr=data['rgb'][0]; ids=list(ids)
    chosen=labeled_split(ids,np.asarray(tr.labels)[ids],seed+51000+budget)
    meta=dict(ids=ids,seed=seed,budget=budget,threshold_pp=GATE_THRESHOLD_PP,context=ctx)
    f=path/'gate.json'
    if chosen is None:
        rec=dict(metadata=meta,representation='morph_only',reason='defer_missing_class_support',
                 morph_f1=None,fusion_f1=None,gate_seconds=0.,timing_partial=False)
    else:
        train_ids,hold=chosen
        inner={k:(trm,subset(trm,hold)) for k,(trm,_) in data.items()}
        # Original bag metric needs enough distinct held-out IM/non-IM. Gate uses tiny
        # feasible bags for its irrelevant auxiliary logging only; decision uses Macro-F1.
        iy=np.asarray(tr.labels)[hold]
        size=min(8,2*int(np.count_nonzero(iy==7)),2*int(np.count_nonzero(iy!=7)))
        require(size>=2,'gate inner bag not feasible')
        gp=dict(proto,bag_sizes=[size],bag_rates=[.5],bag_repetitions=1)
        rr={}
        for rep in ('morph_only','true_morph'):
            rr[rep]=a.train_model(path/rep,rep,train_ids,seed,budget,gp,
                dict(ctx,role='readiness_inner_holdout'),dict(holdout_ids=hold),inner,device)
        mf=float(rr['morph_only']['metrics']['val_macro_f1'])
        ff=float(rr['true_morph']['metrics']['val_macro_f1'])
        rep='true_morph' if ff-mf>GATE_THRESHOLD_PP else 'morph_only'
        rec=dict(metadata=meta,representation=rep,reason='fusion_ready' if rep=='true_morph' else 'retain_morph',
                 inner_train_ids=train_ids,holdout_ids=hold,morph_f1=mf,fusion_f1=ff,
                 gate_seconds=sum(r['metrics']['training_seconds'] for r in rr.values()),
                 timing_partial=any(r['metrics']['timing_partial'] for r in rr.values()))
    if f.exists():require(read(f)==rec,'Changed readiness decision or lineage')
    else:a.al.atomic_json(rec,f)
    return rec

@torch.no_grad()
def infer_projected(model,manifest,ids,rep,tf,proto,device,params):
    if rep!='morph_only':
        return b.infer_projected(model,manifest,ids,rep,tf,proto,device,params)
    # PAL47 MorphOnly has a morphology MLP returning a 64-D representation.
    ds=a.DescriptorPool(manifest.morphology,ids)
    loader=a.al.make_loader(ds,proto['pool_batch_size'],0,device=device)
    model.eval(); seen=[]; logits=[]; em=[];pr=None
    for inputs,ii in loader:
        x=a.move_inputs(inputs,device)
        with torch.autocast(device_type='cuda',enabled=str(device).startswith('cuda')):
            f=model.morphology(x[1]);zz=model.classifier(f)
        f=f.float().cpu().numpy()
        if pr is None:pr=np.random.default_rng(params['projection_seed']).normal(0,1/np.sqrt(params['dimension']),(f.shape[1],params['dimension'])).astype(np.float32)
        em.append(f@pr);logits.append(zz.float().cpu().numpy());seen.extend(ii.tolist())
    z=np.concatenate(logits);f=np.concatenate(em)
    require(np.array_equal(seen,ids) and z.shape==(len(ids),8) and np.isfinite(z).all() and np.isfinite(f).all(),'bad morphology inference')
    return z,f,pr

def validate_adaptive(path,meta,previous,initial,pool,k):
    r=read(path/'acquisition.json')
    require(r['metadata']==meta and r['initial_indices']==initial and r['previous_labeled_count']==len(previous),'changed adaptive lineage')
    require(r['acquisition_executed'] is True,'not online acquisition')
    for name,h in r['artifact_sha256'].items():a.cr.verify_hash(path/name,h)
    with np.load(path/'adaptive_state.npz',allow_pickle=False) as st,np.load(path/'pool_predictions.npz',allow_pickle=False) as pp:
        require(np.array_equal(pp['pool_indices'],pool) and np.array_equal(st['labeled_indices'],previous),'changed pool IDs')
        require(not any('label' in name for name in pp.files),'pool label field')
        require(pp['logits'].shape==(len(pool),8) and np.isfinite(pp['logits']).all() and np.allclose(pp['probabilities'].sum(1),1,atol=1e-6),'bad pool probabilities')
        require(np.array_equal(pp['im_surrogate_probability'],st['q_pool']),'surrogate mismatch')
        rank=st['rms_order'];d=r['diagnostics'];p0=b.precision(st['z_labeled'],st['q_labeled'],meta['params']['ridge'])
        require(d['rms']['selected_indices']==rank.tolist() and d['rms']['provenance']==meta['context']['rms_provenance'] and d['rms']['pool_sha256']==a.array_sha(pool) and d['rms']['logits_sha256']==a.array_sha(pp['logits']),'RMS mismatch')
        vs={}
        for h,cand in enumerate(d['candidates']):
            rho=cand['rho'];c=st[f'c_{h}'];qi=st[f'q_{h}'];ids=np.concatenate((c,qi))
            require(len(ids)==len(np.unique(ids))==k and np.isin(ids,pool).all() and len(qi)==quota_count(k,rho) and np.array_equal(c,rank[:len(c)]),'candidate quota/IDs mismatch')
            pv=variance(information_update(p0,st['z_pool'],st['q_pool'],np.isin(pool,ids)),st['bag_gradients'])
            require(np.isclose(pv,cand['variance'],rtol=1e-9,atol=1e-14),'candidate variance mismatch')
            vs[rho]=pv
        require(list(vs)==meta['quotas'],'changed quota candidates')
        if meta['policy']=='adaptive':
            selected,gains,reason=choose_quota(vs)
            require(selected==d['rho_selected'] and reason==d['quota_reason'],'quota rule mismatch')
            for c in d['candidates']:require(np.isclose(gains[c['rho']],c['gain_vs_rms']),'gain mismatch')
        else:selected=meta['quotas'][0];require(selected==d['rho_selected'],'fixed quota mismatch')
        j=list(vs).index(selected);c=st[f'c_{j}'].tolist();qi=st[f'q_{j}'].tolist()
        require(r['classification_indices']==c and r['quantification_indices']==qi and r['queried_indices']==c+qi and r['labeled_indices']==previous+c+qi,'invalid saved final allocation')
    return r

def acquire_policy(path,parent,previous,initial,budget,seed,rep,policy,proto,ctx,data,device):
    # Preserve PAL50's exact paths for static fixed Fisher, RMS, and the scheduled decay.
    rho=DECAY[budget] if policy=='decay' else policy
    if rho==0.:
        return a.acquire_online(path,parent,previous,initial,budget,seed,rep,a.rms.METHOD,proto,ctx,data,device)
    if rho!='adaptive' and rep!='morph_only':
        return b.acquire(path,parent,previous,initial,budget,rep,'fisher',proto,ctx,data,device,dict(b.PARAMS,rho=rho),seed=seed)
    path.mkdir(parents=True,exist_ok=True);params=dict(b.PARAMS)
    manifest=data['morph'][0] if rep!='rgb' else data['rgb'][0]
    pool=a.al.complement(len(manifest),previous);k=round(len(manifest)*budget/100)-len(previous)
    require(0<k<=len(pool),'invalid batch size')
    require(read(parent/'selection.json')['labeled_indices']==previous,'parent IDs mismatch')
    qs=list(QUOTAS if rho=='adaptive' else [rho])
    meta=dict(seed=seed,budget=budget,representation=rep,policy='adaptive' if rho=='adaptive' else 'fixed',quotas=qs,
              params=params,protocol=proto,context=ctx,parent=a.parent_binding(parent))
    f=path/'acquisition.json'
    if f.exists():return validate_adaptive(path,meta,previous,initial,pool,k)
    require(not (path/'target_rgb').exists(),'orphan target')
    a.reset_peak(device);start=time.perf_counter()
    model=a.p47.make_model(a.al,rep,proto['backend'],False).to(device);a.al.load_weights(model,parent/'best.pt',device);a.sync(device)
    load_s=time.perf_counter()-start
    _,tf=a.al.make_transforms(proto['image_size']);t=time.perf_counter()
    logits,zu,pr=infer_projected(model,manifest,pool,rep,tf,proto,device,params);a.sync(device);pool_s=time.perf_counter()-t
    t=time.perf_counter()
    _,zl,pl=infer_projected(model,manifest,np.asarray(previous,dtype=np.int64),rep,tf,proto,device,params);a.sync(device)
    lab_s=time.perf_counter()-t
    require(np.array_equal(pr,pl),'projection mismatch')
    alloc,reserved=a.peak(device);del model
    if str(device).startswith('cuda'):torch.cuda.empty_cache()
    t=time.perf_counter()
    zl,zu,ql,qu,w,mean,scale=b.head_fit(zl,zu,np.asarray(manifest.labels)[previous],params);head_s=time.perf_counter()-t
    t=time.perf_counter()
    # Pinned OO4AL author code computes ranking independently of selected count.
    # Therefore a single full k ranking supplies each candidate prefix.
    order,rd=a.rms.query(logits,pool,k,seed+10007*budget,proto['pool_batch_size']);rms_s=time.perf_counter()-t
    t=time.perf_counter()
    g,bags,offsets=b.proxy_bags(zu,qu,params,seed+48000+budget)
    plans,vbefore=candidate_plan(pool,order,zu,qu,zl,ql,g,k,params,b.quant_select,b.precision,qs)
    vs={r:x['variance'] for r,x in plans.items()}
    if rho=='adaptive':choose,gains,reason=choose_quota(vs)
    else:choose=rho;gains={rho:None};reason='fixed_quota'
    selected=plans[choose];c=selected['classification'].tolist();qi=selected['quantification'].tolist()
    quant_s=time.perf_counter()-t
    arrays=dict(labeled_indices=np.asarray(previous),z_pool=zu,z_labeled=zl,q_pool=qu,q_labeled=ql,head_weights=w,
                feature_mean=mean,feature_scale=scale,projection=pr,bag_gradients=g,bag_pool_positions=bags,
                bag_offsets=offsets,rms_order=order)
    candidates=[]
    for j,(qr,x) in enumerate(plans.items()):
        arrays[f'c_{j}']=x['classification'];arrays[f'q_{j}']=x['quantification'];arrays[f'score_{j}']=x['scores']
        candidates.append(dict(rho=qr,variance=x['variance'],gain_vs_rms=gains[qr],classification_count=len(x['classification']),quantification_count=len(x['quantification'])))
    a.save_npz(path/'adaptive_state.npz',**arrays)
    a.save_npz(path/'pool_predictions.npz',pool_indices=pool,logits=logits,probabilities=torch.from_numpy(logits).softmax(1).numpy(),im_surrogate_probability=qu)
    d=dict(rms=rd,model_load_seconds=load_s,inference_seconds=pool_s,labeled_inference_seconds=lab_s,
           head_fit_seconds=head_s,rms_seconds=rms_s,quantification_seconds=quant_s,total_acquisition_seconds=load_s+pool_s+lab_s+head_s+rms_s+quant_s,
           pool_model_peak_allocated_bytes=alloc,pool_model_peak_reserved_bytes=reserved,classification_count=len(c),quantification_count=len(qi),
           rho_selected=choose,quota_reason=reason,candidates=candidates,proxy_variance_before=vbefore,
           proxy_variance_after_classification=selected['variance_after_classification'],proxy_variance_after_all=selected['variance'])
    r=dict(metadata=meta,initial_indices=initial,previous_labeled_count=len(previous),acquisition_executed=True,
           classification_indices=c,quantification_indices=qi,queried_indices=c+qi,labeled_indices=previous+c+qi,diagnostics=d,
           artifact_sha256={name:sha(path/name) for name in ('adaptive_state.npz','pool_predictions.npz')})
    a.al.atomic_json(r,f);print(f'[QUERY] {rep} {budget}% rho={choose} RMS={len(c)} Fisher={len(qi)} {reason}',flush=True)
    return validate_adaptive(path,meta,previous,initial,pool,k)

def make_row(seed,case,budget,target,r,q,warm,aux,partial,rep,gate_rec=None):
    gs=gate_rec['gate_seconds'] if gate_rec else 0.
    row=p.row(seed,case,budget,target,r,q,warm,aux+gs,partial or (gate_rec and gate_rec['timing_partial']))
    # gate training is included exactly once in aux_training_seconds for original integrated reporting.
    d=q['diagnostics'];row.update(representation=rep,gate_seconds=gs,gate_reason=gate_rec['reason'] if gate_rec else '',
        gate_morph_f1=gate_rec['morph_f1'] if gate_rec else '',gate_fusion_f1=gate_rec['fusion_f1'] if gate_rec else '',
        rho_selected=d.get('rho_selected',q['metadata'].get('params',{}).get('rho',0.) if budget>5 else 0.),
        actual_quantification_fraction=len(q.get('quantification_indices',[]))/len(q['queried_indices']),
        quota_reason=d.get('quota_reason','initial_margin' if budget==5 else 'fixed_or_decay'),
        proxy_variance_before=d.get('proxy_variance_before',''),proxy_variance_after_all=d.get('proxy_variance_after_all',''),
        acquire_path=str(target.parent))
    for cand in d.get('candidates',[]):row[f'gain_q{round(100*cand["rho"])}']=cand['gain_vs_rms']
    return row

def trajectory(root,case,seed,initial,budgets,proto,ctx,data,device):
    style,policy=CASES[case];path=root/case;cc=dict(ctx,case=case);initial=list(initial)
    # Keep a longer finished run if the user later accidentally requests a shorter pilot.
    completion=path/'completion.json'
    if completion.exists():
        prior=read(completion)['completed_budgets'];require(prior==list(BUDGETS[:len(prior)]),'invalid prior completion')
        if len(prior)>len(budgets):budgets=prior
    gate_rec=gate(root/'shared'/'initial_gate',initial,seed,2,proto,ctx,data,device) if style=='gate' else None
    firstrep=gate_rec['representation'] if gate_rec else ('true_morph' if style=='fusion' else 'morph_only')
    old,q,r,w=p.first(root,firstrep,initial,seed,proto,ctx,data,device)
    prev=q['labeled_indices'];oldbudget=5;switched=firstrep=='true_morph'
    rr=[make_row(seed,case,5,old/'target_rgb',r,q,w['metrics']['training_seconds'],0.,w['metrics']['timing_partial'],firstrep,gate_rec)]
    for budget in budgets[1:]:
        gate_rec=None
        if style=='gate' and not switched:
            gate_rec=gate(path/f'gate_{oldbudget}pct',prev,seed,oldbudget,proto,cc,data,device)
            switched=gate_rec['representation']=='true_morph'
        rep=('true_morph' if (style=='gate' and switched) or style in ('morph','fusion') else 'morph_only')
        if oldbudget==5 and rep=='true_morph':
            parent=root/'shared'/f'{firstrep}_fusion_selector_5pct';role=dict(ctx,role='shared_fusion_selector',first=firstrep)
        elif oldbudget==5 and rep=='morph_only':
            parent=root/'shared'/f'{firstrep}_morph_selector_5pct';role=dict(ctx,role='shared_morph_selector',first=firstrep)
        else:
            parent=path/f'selector_{oldbudget}pct';role=dict(cc,role='quantification_selector')
        binding=dict(parent_acquisition_sha256=sha(old/'acquisition.json'),target=a.parent_binding(old/'target_rgb'))
        ar=a.train_model(parent,rep,prev,seed,oldbudget,proto,role,binding,data,device)
        current=path/f'single_{budget}pct';q=acquire_policy(current,parent,prev,initial,budget,seed,rep,policy,proto,cc,data,device)
        r=a.train_model(current/'target_rgb','rgb',q['labeled_indices'],seed,budget,proto,cc,{'acquisition_sha256':sha(current/'acquisition.json')},data,device)
        rr.append(make_row(seed,case,budget,current/'target_rgb',r,q,0.,ar['metrics']['training_seconds'],ar['metrics']['timing_partial'],rep,gate_rec))
        old=current;prev=q['labeled_indices'];oldbudget=budget
    a.cr.csv_atomic(path/'curve.csv',rr)
    a.al.atomic_json(dict(case=case,seed=seed,completed_budgets=[r['label_pct'] for r in rr],requested_budgets=list(budgets)),completion)
    return rr

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--groups',nargs='+',choices=GROUPS,default=['A','B'])
    ap.add_argument('--cases',nargs='+',choices=CASES)
    ap.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=list(SEEDS))
    ap.add_argument('--max-budget',choices=BUDGETS,type=int,default=40)
    ap.add_argument('--dry-run',action='store_true')
    args=ap.parse_args();methods=args.cases or methods_for(args.groups);bs=[x for x in BUDGETS if x<=args.max_budget]
    require(len(set(methods))==len(methods) and len(set(args.seeds))==len(args.seeds),'duplicate case/seed')
    proto,ctx,data,_,device=setup(args.dry_run)
    print('[PLAN] PAL51 VALIDATION ONLY:',methods,'seeds',args.seeds,'budgets',bs,flush=True)
    if args.dry_run:return
    out=ROOT/'runs/pal51_dev';out.mkdir(parents=True,exist_ok=True)
    with (out/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);prepare_output(out,ctx)
        for seed in args.seeds:
            root=out/f'seed_{seed}';initial=a.base.initial_ids(len(data['rgb'][0]),seed)
            for case in methods:
                print('[PAL51]',seed,case,flush=True)
                trajectory(root,case,seed,initial,bs,proto,ctx,data,device);p.summarize(out)
    print('[DONE] PAL51 validation, inspect completion.json, summary.csv and integrated.csv',flush=True)

if __name__=='__main__':main()
