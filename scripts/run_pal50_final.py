#!/usr/bin/env python3
"""Locked PAL50: one RGB trainer, paired seeds, original selectors, MQAL fixed 25%."""
from __future__ import annotations
import argparse, csv, fcntl, hashlib, importlib.util, json, platform, subprocess, time, traceback
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import sklearn
import run_pal48b as b
from al import upstream_geometry as g, tailor_upstream as t

a=b.a; ROOT=a.ROOT; require,read,sha=b.require,b.read,b.sha
LOCK=Path(__file__).with_name('pal50_final_lock.json')
SEEDS=(45,46,47,48,49); BUDGETS=(5,10,20,30,40)
BASE={'Random':'random','Margin':'margin','UHerding':g.UH,'TypiClust':g.TC,'TAILOR':t.METHOD,'RMS':a.rms.METHOD}
# (first representation, later representation, later objective)
PROPOSED={'MQAL-Lite':('morph_only','rgb','fisher'),'MQAL-Full':('morph_only','true_morph','fisher'),
          'Full-RMS':('morph_only','true_morph','rms'),'Full-Binary':('morph_only','true_morph','binary'),
          'Full-FusionFirst':('true_morph','true_morph','fisher')}
COMPARISON=tuple(BASE)+('MQAL-Lite','MQAL-Full'); ABLATION=('Full-RMS','Full-Binary','Full-FusionFirst')
ALL=COMPARISON+ABLATION


def setup(dry):
    lock=read(LOCK); require(tuple(lock['seeds'])==SEEDS and tuple(lock['budgets'])==BUDGETS and lock['params']==b.PARAMS,'Locked protocol changed')
    for f,h in lock['files'].items(): a.cr.verify_hash(ROOT/f,h)
    proto=lock['protocol']; reference,cfg=a.get_protocol(ROOT/'runs/pal47/rgb_margin'); require(proto==reference,'PAL47 protocol differs from lock')
    root=Path(cfg['data_root']); cache=ROOT/'feature_cache/rice/morphology_v1.npz'
    require(a.digest(cache)==lock['cache_sha256']==cfg['morphology_cache_sha256'],'Morphology cache changed')
    manifests={s:a.al.read_manifest(str(root),s) for s in ('train','val','test')}
    require([len(manifests[s]) for s in ('train','val','test')]==[24767,3095,3100],'Unexpected dataset sizes')
    a.al.verify_manifests(*manifests.values(),check_files=not dry)
    for s,m in manifests.items():
        # Absolute paths are part of the development lock; fail closed if moved.
        require(hashlib.sha256(json.dumps([list(m.paths),m.labels.tolist()],separators=(',',':')).encode()).hexdigest()==lock['manifests_sha256'][s],f'Manifest changed: {s}')
    morph=a.attach(root,manifests,cache); data=dict(rgb=(manifests['train'],manifests['val']),morph=(morph['train'],morph['val']))
    require(torch.cuda.is_available(),'CUDA required'); device=torch.device('cuda:0')
    runtime=dict(python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(device),numpy=np.__version__)
    require(runtime==lock['reference_runtime'] and sklearn.__version__==lock['sklearn_version'],'Use same environment as PAL48-B')
    provenance={g.UH:g.provenance(g.UH),g.TC:g.provenance(g.TC),t.METHOD:t.provenance(),a.rms.METHOD:a.rms.provenance()}
    ctx=dict(version='pal50_final_fixed_v1',runner_sha256=sha(Path(__file__)),lock_sha256=sha(LOCK),runtime=runtime,sklearn_version=sklearn.__version__,rms_provenance=provenance[a.rms.METHOD],upstream=provenance,params=lock['params'],test_evaluation=False,manifest_sha256=lock['manifests_sha256'],cache_sha256=lock['cache_sha256'])
    return proto,ctx,data,manifests['test'],device


def preflight(methods):
    if 'TypiClust' in methods:g.check_typiclust_runtime(g.TC)
    if 'TAILOR' in methods:
        for dep in ('wandb','submodlib','scipy','sklearn','tqdm'):
            require(importlib.util.find_spec(dep) is not None,'Missing TAILOR dependency: '+dep)
    if any(x=='RMS' or x in PROPOSED for x in methods):a.rms.preflight()


def train(path,variant,ids,seed,budget,proto,ctx,binding,data,device):
    return a.train_model(path,variant,ids,seed,budget,proto,ctx,binding,data,device)


def warm(root,variant,ids,seed,proto,ctx,data,device):
    path=root/'shared'/'warmup'/variant
    r=train(path,variant,ids,seed,2,proto,dict(ctx,role='warmup'),{'kind':'shared_random_initial'},data,device)
    return path,r


def first(root,variant,initial,seed,proto,ctx,data,device):
    # Exactly PAL48-B's first-round Morphology Margin; fusion-first is ablation.
    parent,wr=warm(root,variant,initial,seed,proto,ctx,data,device)
    path=root/'shared'/f'{variant}_margin_5pct'; cc=dict(ctx,role='shared_first_round',first=variant)
    q=a.acquire_online(path,parent,initial,initial,5,seed,variant,'margin',proto,cc,data,device)
    r=train(path/'target_rgb','rgb',q['labeled_indices'],seed,5,proto,cc,{'acquisition_sha256':sha(path/'acquisition.json')},data,device)
    return path,q,r,wr


def native_query(path,parent,previous,initial,budget,seed,method,proto,ctx,data,device,alpha):
    """Invoke unchanged GrainSet author-code acquisition adapter, using same trainer as MQAL."""
    path.mkdir(parents=True,exist_ok=True); tr=data['rgb'][0]; pool=a.al.complement(len(tr),previous); k=round(len(tr)*budget/100)-len(previous)
    meta=dict(seed=seed,budget=budget,method=method,parent=a.parent_binding(parent) if parent else None,context=ctx,protocol=proto,tailor_alpha=alpha.tolist() if method==t.METHOD else None)
    f=path/'acquisition.json'
    if f.exists():
        q=read(f); require(q['metadata']==meta,'Changed native parent/config'); require(q['initial_indices']==initial and q['previous_labeled_count']==len(previous),'Changed native initial/parent count')
    else:
        require(not (path/'target_rgb').exists(),'Orphan target'); a.reset_peak(device); start=time.perf_counter(); model=None
        if method!='random':
            require(read(parent/'selection.json')['labeled_indices']==previous,'Native parent IDs changed')
            model=a.p47.make_model(a.al,'rgb',proto['backend'],False).to(device); a.al.load_weights(model,parent/'best.pt',device); a.sync(device)
        load=time.perf_counter()-start; _,tf=a.al.make_transforms(proto['image_size'])
        args=SimpleNamespace(**proto,workers=0,single_pct=budget,uherding_radius=0.,uherding_temperature=1.,tailor_alpha=alpha)
        start=time.perf_counter()
        try:
            selected=a.al.acquire(model,tr,previous,k,method,args,tf,device,seed,round_i=budget).tolist(); a.sync(device)
        except subprocess.CalledProcessError as exc:
            if method!=g.TC:raise
            a.al.atomic_json(dict(method=method,seed=seed,budget=budget,returncode=exc.returncode,error=str(exc),traceback=traceback.format_exc(),status='upstream_subprocess_failure_no_fallback'),path/'failure.json')
            raise TypiFailure(str(exc)) from exc
        duration=time.perf_counter()-start; alloc,reserved=a.peak(device); del model
        if str(device).startswith('cuda'):torch.cuda.empty_cache()
        diagnostics=dict(model_load_seconds=load,total_acquisition_seconds=load+duration,selector_including_inference_seconds=duration,pool_model_peak_allocated_bytes=alloc,pool_model_peak_reserved_bytes=reserved)
        if method in (g.UH,g.TC):diagnostics['upstream']=args.upstream_geometry_diagnostics
        if method==t.METHOD:diagnostics['tailor']=args.tailor_record
        q=dict(metadata=meta,initial_indices=initial,previous_labeled_count=len(previous),acquisition_executed=True,queried_indices=selected,labeled_indices=previous+selected,diagnostics=diagnostics)
        validate_native(q,previous,pool,k,method,tr,alpha,ctx);a.al.atomic_json(q,f)
        a.al.atomic_json({'sha256':sha(f)},path/'acquisition_digest.json')
    require(read(path/'acquisition_digest.json')['sha256']==sha(f),'Native acquisition JSON changed')
    validate_native(q,previous,pool,k,method,tr,alpha,ctx)
    if (path/'failure.json').exists():(path/'failure.json').unlink()
    return q


class TypiFailure(RuntimeError):pass


def validate_native(q,previous,pool,k,method,tr,alpha,ctx):
    ids=q['queried_indices']; require(q['acquisition_executed'] is True and q['labeled_indices']==previous+ids and len(ids)==len(set(ids))==k and set(ids)<=set(pool.tolist()),'Invalid native selection')
    if method in (g.UH,g.TC):require(q['diagnostics']['upstream']['provenance']==ctx['upstream'][method],'Changed geometry provenance')
    if method==t.METHOD:
        r=q['diagnostics']['tailor']; t.validate_record(r,ids,alpha,tr.labels[ids],t.class_weights(tr.labels[previous]),t.GAMMA)
    if method=='random':require(ids==a.al.select_indices('random',pool,k,None,None,q['metadata']['seed']+10007*q['metadata']['budget']).tolist(),'Random rank mismatch')


def row(seed,case,budget,path,r,q,warm_cost,aux,partial):
    d=q['diagnostics']; m=r['metrics'];return dict(m,seed=seed,method=case,label_pct=budget,result_path=str(path),query_count=len(q['queried_indices']),quantification_count=len(q.get('quantification_indices',[])),total_acquisition_seconds=d['total_acquisition_seconds'],warmup_seconds=warm_cost,aux_training_seconds=aux,stage_timing_partial=bool(partial or m['timing_partial']))


def trajectory(root,case,seed,initial,budgets,proto,ctx,data,device):
    rr=[]; prev=initial; old=None; cc=dict(ctx,case=case); path=root/case
    if case in BASE:
        method=BASE[case]; alpha=t.initial_state(); oldparent=None; wc=0.; wp=False
        if method!='random':oldparent,w=warm(root,'rgb',initial,seed,proto,ctx,data,device);wc=w['metrics']['training_seconds'];wp=w['metrics']['timing_partial']
        for budget in budgets:
            p=path/f'single_{budget}pct'; parent=oldparent if old is None else old/'target_rgb'
            try:
                if method in ('margin',a.rms.METHOD):q=a.acquire_online(p,parent,prev,initial,budget,seed,'rgb',method,proto,cc,data,device)
                else:q=native_query(p,None if method=='random' else parent,prev,initial,budget,seed,method,proto,cc,data,device,alpha)
            except TypiFailure:
                print('[INCOMPLETE TypiClust]',seed,budget,'Inspect log, no fallback',flush=True);break
            r=train(p/'target_rgb','rgb',q['labeled_indices'],seed,budget,proto,cc,{'acquisition_sha256':sha(p/'acquisition.json')},data,device)
            rr.append(row(seed,case,budget,p/'target_rgb',r,q,wc if budget==5 else 0.,0.,wp if budget==5 else False))
            if method==t.METHOD:alpha=np.asarray(q['diagnostics']['tailor']['stats_after'])
            old=p;prev=q['labeled_indices']
    else:
        firstvariant,variant,kind=PROPOSED[case];old,q,r,w=first(root,firstvariant,initial,seed,proto,ctx,data,device);prev=q['labeled_indices'];oldbudget=5
        rr.append(row(seed,case,5,old/'target_rgb',r,q,w['metrics']['training_seconds'],0.,w['metrics']['timing_partial']))
        for budget in budgets[1:]:
            aux=0.; partial=False
            if variant=='true_morph':
                # All branches from identical first round reuse one 5% selector.
                parent=root/'shared'/f'{firstvariant}_fusion_selector_5pct' if oldbudget==5 else path/f'selector_{oldbudget}pct'
                role=dict(ctx,role='shared_fusion_selector',first=firstvariant) if oldbudget==5 else dict(cc,role='quantification_selector')
                binding=dict(parent_acquisition_sha256=sha(old/'acquisition.json'),target=a.parent_binding(old/'target_rgb'))
                ar=train(parent,variant,prev,seed,oldbudget,proto,role,binding,data,device);aux=ar['metrics']['training_seconds'];partial=ar['metrics']['timing_partial']
            else:parent=old/'target_rgb'
            p=path/f'single_{budget}pct'
            if kind=='rms':q=a.acquire_online(p,parent,prev,initial,budget,seed,variant,a.rms.METHOD,proto,cc,data,device)
            else:q=b.acquire(p,parent,prev,initial,budget,variant,kind,proto,cc,data,device,b.PARAMS,seed=seed)
            r=train(p/'target_rgb','rgb',q['labeled_indices'],seed,budget,proto,cc,{'acquisition_sha256':sha(p/'acquisition.json')},data,device)
            rr.append(row(seed,case,budget,p/'target_rgb',r,q,0.,aux,partial));prev=q['labeled_indices'];old=p;oldbudget=budget
    # Persist each complete or truncated trajectory atomically. All stage files survive interruption.
    a.cr.csv_atomic(path/'curve.csv',rr)
    a.al.atomic_json(dict(case=case,seed=seed,completed_budgets=[r['label_pct'] for r in rr],requested_budgets=list(budgets)),path/'completion.json')
    return rr


def summarize(out):
    rows=[]
    for f in sorted(out.glob('seed_*/*/curve.csv')):
        with f.open(newline='') as stream:rows.extend(csv.DictReader(stream))
    a.cr.csv_atomic(out/'summary.csv',rows); integrated=[]
    for seed,method in sorted({(r['seed'],r['method']) for r in rows}):
        rs={int(r['label_pct']):r for r in rows if r['seed']==seed and r['method']==method}
        for end in (10,40):
            bs=[x for x in BUDGETS if x<=end]
            if not all(x in rs for x in bs):continue
            weights=np.diff(bs)/(end-5); result=dict(seed=seed,method=method,interval=f'5-{end}')
            for key in a.cr.METRICS:
                y=np.asarray([float(rs[x][key]) for x in bs]);result['nAULC_'+key]=float(np.sum(weights*(y[:-1]+y[1:])/2))
            for key in ('training_seconds','warmup_seconds','aux_training_seconds','total_acquisition_seconds'):result[key]=sum(float(rs[x][key]) for x in bs)
            result['trajectory_seconds_excluding_cache_and_audit']=sum(result[k] for k in ('training_seconds','warmup_seconds','aux_training_seconds','total_acquisition_seconds'))
            result['timing_partial']=any(rs[x]['stage_timing_partial'].lower()=='true' for x in bs)
            sustained=next((x for i,x in enumerate(bs) if all(float(rs[y]['val_macro_f1'])>=98 for y in bs[i:])),None)
            result['sustained_f1_98_labels']=round(24767*sustained/100) if sustained is not None else ''
            integrated.append(result)
    a.cr.csv_atomic(out/'integrated.csv',integrated)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--group',choices=['comparison','ablation','all'],default='all');p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=list(SEEDS));p.add_argument('--max-budget',type=int,choices=[10,40],default=40);p.add_argument('--dry-run',action='store_true');args=p.parse_args()
    require(len(set(args.seeds))==len(args.seeds),'Duplicate seeds'); methods=ALL if args.group=='all' else COMPARISON if args.group=='comparison' else ABLATION
    proto,ctx,data,_,device=setup(args.dry_run);preflight(methods);bs=[x for x in BUDGETS if x<=args.max_budget]; print('[PLAN]',methods,args.seeds,bs,flush=True)
    if args.dry_run:return
    out=ROOT/'runs/pal50_final';out.mkdir(parents=True,exist_ok=True)
    with (out/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prov=out/'provenance.json'
        if prov.exists():require(read(prov)==ctx,'Locked configuration changed; do not mix outputs')
        else:a.al.atomic_json(ctx,prov)
        for seed in args.seeds:
            root=out/f'seed_{seed}'; initial=a.base.initial_ids(len(data['rgb'][0]),seed)
            for case in methods:
                print('[PAL50]',seed,case,flush=True);trajectory(root,case,seed,initial,bs,proto,ctx,data,device);summarize(out)
    print('[DONE] inspect completion.json and failures before paired analysis',flush=True)

if __name__=='__main__':main()
