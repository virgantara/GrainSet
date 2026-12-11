#!/usr/bin/env python3
"""Extend the completed PAL48-S seed-42 diagnostic, without changing any parent artifacts."""
from __future__ import annotations
import argparse, csv, fcntl, hashlib, json, platform
from pathlib import Path
import numpy as np
import torch
import run_pal48s as s

a=s.a
ROOT=a.ROOT
CASES=('S01','S05','S06')
BUDGETS=(20,30,40)
require, read, sha=s.require,s.read,s.sha


def setup(dry):
    source=ROOT/'runs/pal48a'; switched=ROOT/'runs/pal48s'; seed=42
    cfg=read(a.warm_path(source,seed,'morph_only')/'result.json')['config']; ctx=cfg['context']
    require(ctx['version']=='pal48a_online_v1' and ctx['target']=='rgb' and not ctx['test_evaluation'],'Wrong source protocol')
    proto,ref=a.get_protocol(ROOT/'runs/pal47/rgb_margin')
    for f,h in ctx['code_sha256'].items(): a.cr.verify_hash(ROOT/f,h)
    root=Path(ctx['data_root']); cache=ROOT/'feature_cache/rice/morphology_v1.npz'
    require(str(root)==ref['data_root'] and a.digest(cache)==ctx['cache_sha256']==ref['morphology_cache_sha256'],'Data/cache mismatch')
    manifests={k:a.al.read_manifest(str(root),k) for k in ('train','val','test')}
    require([len(manifests[k]) for k in ('train','val','test')]==[24767,3095,3100],'Dataset size mismatch')
    a.al.verify_manifests(*manifests.values(),check_files=not dry)
    for k,m in manifests.items():
        require(hashlib.sha256(json.dumps([list(m.paths),m.labels.tolist()],separators=(',',':')).encode()).hexdigest()==ctx['manifests_sha256'][k],f'Manifest mismatch {k}')
    morph=a.attach(root,manifests,cache)
    data=dict(rgb=(manifests['train'],manifests['val']),morph=(morph['train'],morph['val']))
    require(torch.cuda.is_available(),'CUDA unavailable'); device=torch.device('cuda:0')
    runtime=dict(python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(device),numpy=np.__version__)
    require(runtime==ctx['runtime'],'Runtime changed')
    require(a.rms.provenance()==ctx['rms_provenance'],'RMS source changed'); a.rms.preflight()
    src=s.sources(source,seed,len(manifests['train']),proto,ctx,('margin',s.RMS))
    oldctx=dict(ctx,version='pal48s_scheduled_v1',switch_code_sha256=sha(ROOT/'scripts/run_pal48s.py'),source_version=ctx['version'],switch_at_pct=5)
    expected=dict(context=oldctx,sources={m:v['binding'] for m,v in src.items()},cases={k:list(v) for k,v in s.CASES.items()})
    require(read(switched/'provenance.json')==expected,'PAL48-S provenance mismatch')
    return source,switched,src,proto,oldctx,data,device


def parent10(switched,case,src,proto,ctx,n):
    first,variant,method=s.CASES[case]; v=src[first]
    common=dict(ctx,first_method=first,first_stage=v['binding'])
    parent=s.shared(switched,42,first) if variant=='true_morph' else v['path']/'target_rgb'
    aux=None
    if variant=='true_morph':
        aux=s.verify_model(parent,variant,v['ids'],42,5,proto,dict(common,role='shared_fusion_selector'),v['binding'])
    cc=dict(common,case=case,schedule=['morph_only:'+first,variant+':'+method])
    path=s.branch(switched,42,case)
    meta=dict(seed=42,budget=10,method=method,acquisition_model=variant,protocol=proto,context=cc,parent=a.parent_binding(parent),rms_provenance=ctx['rms_provenance'] if method==s.RMS else None)
    q=a.validate_query(read(path/'acquisition.json'),v['ids'],v['initial'],n,10,meta,path)
    r=s.verify_model(path/'target_rgb','rgb',q['labeled_indices'],42,10,proto,cc,{'acquisition_sha256':sha(path/'acquisition.json')})
    return dict(path=path,query=q,target=r,source=v,aux5=aux,context=cc)


def extension_context(info,case):
    p=info['path']; return dict(info['context'],version='pal48s_extension_v1',extension_code_sha256=sha(Path(__file__)),parent10=dict(acquisition_sha256=sha(p/'acquisition.json'),target=a.parent_binding(p/'target_rgb')),continued_policy=list(s.CASES[case][1:]))


def execute(out,case,info,proto,data,device,budgets):
    _,variant,method=s.CASES[case]; ctx=extension_context(info,case)
    previous=info['query']['labeled_indices']; initial=info['source']['initial']; old=info['path']; oldbudget=10
    for b in budgets:
        if variant=='true_morph':
            # All auxiliary models belong to the new output. No files are written to the 10% parent.
            parent=out/case/f'selector_{oldbudget}pct'
            bind=dict(parent_acquisition_sha256=sha(old/'acquisition.json'),target=a.parent_binding(old/'target_rgb'))
            a.train_model(parent,variant,previous,42,oldbudget,proto,dict(ctx,role='extension_selector'),bind,data,device)
        else: parent=old/'target_rgb'
        path=out/case/f'single_{b}pct'
        q=a.acquire_online(path,parent,previous,initial,b,42,variant,method,proto,ctx,data,device)
        a.train_model(path/'target_rgb','rgb',q['labeled_indices'],42,b,proto,ctx,{'acquisition_sha256':sha(path/'acquisition.json')},data,device)
        previous=q['labeled_indices']; old=path; oldbudget=b


def summarize(out,infos,proto,n):
    rows=[]; integrated=[]; classes=[]
    for case,info in infos.items():
        first,variant,method=s.CASES[case]; v=info['source']; ctx=extension_context(info,case)
        tag=dict(case=case,seed=42,first_method=first,second_method=method,second_acquisition_model=variant,target_classifier='rgb')
        records=[(5,v['path'],v['query'],v['target'],None,True),(10,info['path'],info['query'],info['target'],info['aux5'],True)]
        previous=info['query']['labeled_indices']; old=info['path']; oldbudget=10
        for b in BUDGETS:
            p=out/case/f'single_{b}pct'
            if not (p/'target_rgb/result.json').is_file(): break
            aux=None
            if variant=='true_morph':
                parent=out/case/f'selector_{oldbudget}pct'; bind=dict(parent_acquisition_sha256=sha(old/'acquisition.json'),target=a.parent_binding(old/'target_rgb'))
                aux=s.verify_model(parent,variant,previous,42,oldbudget,proto,dict(ctx,role='extension_selector'),bind)
            else: parent=old/'target_rgb'
            meta=dict(seed=42,budget=b,method=method,acquisition_model=variant,protocol=proto,context=ctx,parent=a.parent_binding(parent),rms_provenance=ctx['rms_provenance'] if method==s.RMS else None)
            q=a.validate_query(read(p/'acquisition.json'),previous,v['initial'],n,b,meta,p)
            r=s.verify_model(p/'target_rgb','rgb',q['labeled_indices'],42,b,proto,ctx,{'acquisition_sha256':sha(p/'acquisition.json')})
            records.append((b,p,q,r,aux,False)); previous=q['labeled_indices']; old=p; oldbudget=b
        cr=[]
        for b,p,q,r,aux,reused in records:
            m=r['metrics']; d=q['diagnostics']
            row=dict(tag,**{k:x for k,x in m.items() if k!='seed'},reused_parent=reused,query_count=len(q['queried_indices']),total_acquisition_seconds=d['total_acquisition_seconds'],pool_inference_seconds=d['inference_seconds'],selector_wall_seconds=d['selector_wall_seconds'],aux_training_seconds=aux['metrics']['training_seconds'] if aux else 0.,aux_timing_partial=aux['metrics']['timing_partial'] if aux else False,result_path=str(p/'target_rgb'))
            rows.append(row); cr.append(row)
            with (p/'target_rgb/labeled_samples.csv').open(newline='') as f: rr=list(csv.DictReader(f))
            require([int(x['index']) for x in rr]==q['labeled_indices'],'CSV IDs mismatch')
            ys=np.array([int(x['revealed_label']) for x in rr]); qu=ys[q['previous_labeled_count']:]
            for k,name in enumerate(('NOR','F&S','SD','MY','AP','BN','UN','IM')): classes.append(dict(tag,budget=b,class_id=k,class_name=name,query_count=int((qu==k).sum()),cumulative_count=int((ys==k).sum())))
        for end in (10,20,30,40):
            rs=[r for r in cr if r['label_pct']<=end]
            if rs[-1]['label_pct']!=end: continue
            bs=[r['label_pct'] for r in rs]; weights=np.diff(bs)/(bs[-1]-bs[0]); row=dict(tag,interval=f'5-{end}')
            for k in a.cr.METRICS:
                x=np.array([r[k] for r in rs]); row['nAULC_'+k]=float(np.sum(weights*(x[:-1]+x[1:])/2))
            row.update(shared_warmup_seconds=v['warm']['metrics']['training_seconds'],target_training_seconds=sum(r['training_seconds'] for r in rs),aux_training_seconds=sum(r['aux_training_seconds'] for r in rs),pool_inference_seconds=sum(r['pool_inference_seconds'] for r in rs),total_acquisition_seconds=sum(r['total_acquisition_seconds'] for r in rs),timing_partial=bool(v['warm']['metrics']['timing_partial'] or any(r['timing_partial'] or r['aux_timing_partial'] for r in rs)))
            row['trajectory_seconds_excluding_cache_and_audit']=sum(row[k] for k in ('shared_warmup_seconds','target_training_seconds','aux_training_seconds','total_acquisition_seconds'))
            integrated.append(row)
    a.cr.csv_atomic(out/'summary.csv',rows); a.cr.csv_atomic(out/'integrated.csv',integrated); a.cr.csv_atomic(out/'acquisition_classes.csv',classes)
    print(f'[SUMMARY] {len(rows)} total target stages (includes reused 5/10%)',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--cases',nargs='+',choices=CASES,default=list(CASES)); p.add_argument('--max-budget',type=int,choices=BUDGETS,default=40); p.add_argument('--dry-run',action='store_true'); args=p.parse_args()
    require(len(set(args.cases))==len(args.cases),'Duplicate cases')
    source,switched,src,proto,ctx,data,device=setup(args.dry_run)
    out=ROOT/'runs/pal48s_extension/seed_42'; n=len(data['rgb'][0]); budgets=[b for b in BUDGETS if b<=args.max_budget]
    def parents(): return {c:parent10(switched,c,src,proto,ctx,n) for c in CASES}
    infos=parents(); total=len(budgets)*(len(args.cases)+sum(s.CASES[c][1]=='true_morph' for c in args.cases))
    print('[PASS] PAL48-A/S source provenance and 10% checkpoints',flush=True)
    print(f'[PLAN] {args.cases}, budgets={budgets}; up to {total} additional trainings (existing completed stages are skipped)',flush=True)
    if args.dry_run:return
    out.mkdir(parents=True,exist_ok=True)
    with (source/'.run.lock').open('a') as sl,(switched/'.run.lock').open('a') as wl,(out/'.run.lock').open('a') as lock:
        fcntl.flock(sl,fcntl.LOCK_SH|fcntl.LOCK_NB); fcntl.flock(wl,fcntl.LOCK_SH|fcntl.LOCK_NB); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        src=s.sources(source,42,n,proto,read(a.warm_path(source,42,'morph_only')/'result.json')['config']['context'],('margin',s.RMS)); infos=parents()
        for case in args.cases:
            execute(out,case,infos[case],proto,data,device,budgets); summarize(out,infos,proto,n)
    print('[COMPLETED]',out,flush=True)

if __name__=='__main__':main()
