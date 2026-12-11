#!/usr/bin/env python3
"""PAL48-S: scheduled online acquisition switching at 5%, fixed RGB target."""
from __future__ import annotations
import argparse, csv, fcntl, hashlib, json, platform
from pathlib import Path
import numpy as np
import torch
import run_pal48a as a

ROOT = a.ROOT
RMS = a.rms.METHOD
CASES = {
    'S01': ('margin', 'rgb', 'margin'),
    'S02': ('margin', 'true_morph', 'margin'),
    'S03': (RMS, 'rgb', RMS),
    'S04': (RMS, 'true_morph', RMS),
    'S05': ('margin', 'rgb', RMS),
    'S06': ('margin', 'true_morph', RMS),
}
require, read, sha = a.require, a.read, a.sha


def verify_model(path, variant, ids, seed, budget, proto, context, binding, *, archive=False):
    r = read(path/'result.json'); s = read(path/'selection.json')
    expected = dict(proto, patience=50 if budget==2 else proto['patience'],
                    single_pct=budget, round_seed=seed+300003, training_seed=seed,
                    pal48_variant=variant, data_pipeline='cache_only' if variant=='morph_only' else 'grainset_original',
                    context=context, binding=binding)
    require(r['config']==expected and s==dict(config=expected,labeled_indices=ids,seed=seed),f'{path}: source training mismatch')
    require(r['metrics']['variant']==variant and r['metrics']['labeled_count']==len(ids),f'{path}: source metric mismatch')
    files={'best.pt','selection.json','labeled_samples.csv','history.csv','val_predictions.npz','val_metrics.json','val_confusion.csv'}
    require(set(r['artifact_sha256'])==files,f'{path}: incomplete artifact fingerprints')
    for f,h in r['artifact_sha256'].items():
        if archive and f=='best.pt' and not (path/f).exists(): continue
        a.cr.verify_hash(path/f,h)
    with (path/'labeled_samples.csv').open(newline='') as f:
        require([int(x['index']) for x in csv.DictReader(f)]==ids,f'{path}: labeled CSV mismatch')
    return r


def sources(source, seed, n, proto, context, methods, *, archive=False):
    """Verify complete first-round source lineage. Archive mode is ONLY for offline tests."""
    initial=a.base.initial_ids(n,seed); warm=a.warm_path(source,seed,'morph_only')
    wr=verify_model(warm,'morph_only',initial,seed,2,proto,context,{'kind':'shared_random_initial'},archive=archive)
    out={}
    for method in sorted(set(methods)):
        path=a.stage(source,seed,method,'morph_only',5); s=read(path/'acquisition.json')
        if archive:
            # Absolute original location is preserved in metadata; verify all available bytes.
            pb=dict(path=s['metadata']['parent']['path'],result_sha256=sha(warm/'result.json'),selection_sha256=sha(warm/'selection.json'),checkpoint_sha256=wr['artifact_sha256']['best.pt'])
            require(Path(pb['path']).parts[-4:]==warm.parts[-4:],'Archived warm-up parent path mismatch')
        else: pb=a.parent_binding(warm)
        meta=dict(seed=seed,budget=5,method=method,acquisition_model='morph_only',protocol=proto,context=context,parent=pb,rms_provenance=context['rms_provenance'] if method==RMS else None)
        a.validate_query(s,initial,initial,n,5,meta,path)
        ids=s['labeled_indices']; bind=dict(acquisition_sha256=sha(path/'acquisition.json'))
        tr=verify_model(path/'target_rgb','rgb',ids,seed,5,proto,context,bind,archive=archive)
        out[method]=dict(path=path,initial=initial,ids=ids,query=s,warm=wr,target=tr,
                         binding=dict(first_acquisition_sha256=bind['acquisition_sha256'],first_target_result_sha256=sha(path/'target_rgb/result.json'),first_target_checkpoint_sha256=tr['artifact_sha256']['best.pt'],warm_result_sha256=sha(warm/'result.json')))
    return out


def branch(out,seed,case): return out/f'seed_{seed}'/case/'single_10pct'

def shared(out,seed,first): return out/f'seed_{seed}'/'shared_selectors'/first/'single_5pct'


def execute(out, seed, case, src, proto, context, data, device):
    first, variant, method=CASES[case]; v=src[first]
    common=dict(context,first_method=first,first_stage=v['binding'])
    if variant=='true_morph':
        parent=shared(out,seed,first)
        a.train_model(parent,variant,v['ids'],seed,5,proto,dict(common,role='shared_fusion_selector'),v['binding'],data,device)
    else: parent=v['path']/'target_rgb'
    path=branch(out,seed,case); ctx=dict(common,case=case,schedule=['morph_only:'+first,variant+':'+method])
    s=a.acquire_online(path,parent,v['ids'],v['initial'],10,seed,variant,method,proto,ctx,data,device)
    a.train_model(path/'target_rgb','rgb',s['labeled_indices'],seed,10,proto,ctx,{'acquisition_sha256':sha(path/'acquisition.json')},data,device)


def summarize(out,seed,src):
    rows=[]; curves=[]; classes=[]
    for case,(first,variant,method) in CASES.items():
        path=branch(out,seed,case); target=path/'target_rgb'
        if first not in src or not (target/'result.json').is_file(): continue
        v=src[first]; r=read(target/'result.json'); s=read(path/'acquisition.json')
        # Check all persisted outputs before including them in the summary.
        for f,h in r['artifact_sha256'].items(): a.cr.verify_hash(target/f,h)
        parent=shared(out,seed,first) if variant=='true_morph' else v['path']/'target_rgb'
        pb=a.parent_binding(parent); meta=s['metadata']; require(meta['parent']==pb and meta['context']['first_stage']==v['binding'],'Switch provenance mismatch')
        require(meta['method']==method and meta['acquisition_model']==variant and meta['context']['case']==case,'Switch case mismatch')
        n=s['diagnostics']['pool_size']+len(v['ids'])
        a.validate_query(s,v['ids'],v['initial'],n,10,meta,path)
        require(read(target/'selection.json')['labeled_indices']==s['labeled_indices'] and r['config']['binding']=={'acquisition_sha256':sha(path/'acquisition.json')},'Target binding mismatch')
        aux=read(parent/'result.json')['metrics'] if variant=='true_morph' else None
        tag=dict(seed=seed,case=case,first_method=first,first_acquisition_model='morph_only',second_method=method,second_acquisition_model=variant,target_classifier='rgb')
        for b,model,query,loc,reused in [(5,v['target']['metrics'],v['query'],v['path']/'target_rgb',True),(10,r['metrics'],s,target,False)]:
            d=query['diagnostics']; rows.append(dict(tag,**{k:x for k,x in model.items() if k!='seed'},reused_pal48a=reused,query_count=len(query['queried_indices']),model_load_seconds=d['model_load_seconds'],pool_inference_seconds=d['inference_seconds'],selector_wall_seconds=d['selector_wall_seconds'],total_acquisition_seconds=d['total_acquisition_seconds'],pool_model_peak_allocated_bytes=d['pool_model_peak_allocated_bytes'],pool_model_peak_reserved_bytes=d['pool_model_peak_reserved_bytes'],result_path=str(loc)))
            with (loc/'labeled_samples.csv').open(newline='') as f: revealed=list(csv.DictReader(f))
            require([int(x['index']) for x in revealed]==query['labeled_indices'],'CSV IDs mismatch')
            ys=np.array([int(x['revealed_label']) for x in revealed]); q=ys[query['previous_labeled_count']:]
            for k,name in enumerate(('NOR','F&S','SD','MY','AP','BN','UN','IM')):
                classes.append(dict(tag,budget=b,class_id=k,class_name=name,query_count=int((q==k).sum()),cumulative_count=int((ys==k).sum())))
        m5=v['target']['metrics']; m10=r['metrics']; w=v['warm']['metrics']; d5=v['query']['diagnostics']; d10=s['diagnostics']
        c=dict(tag,interval='5-10',f1_5=m5['val_macro_f1'],f1_10=m10['val_macro_f1'],soft_mae_5=m5['val_impurity_mae_pp_soft'],soft_mae_10=m10['val_impurity_mae_pp_soft'])
        for k in a.cr.METRICS: c['nAULC_'+k]=(m5[k]+m10[k])/2
        c.update(shared_warmup_seconds=w['training_seconds'],target_training_seconds=m5['training_seconds']+m10['training_seconds'],aux_training_seconds=aux['training_seconds'] if aux else 0.,pool_inference_seconds=d5['inference_seconds']+d10['inference_seconds'],total_acquisition_seconds=d5['total_acquisition_seconds']+d10['total_acquisition_seconds'],timing_partial=bool(w['timing_partial'] or m5['timing_partial'] or m10['timing_partial'] or (aux and aux['timing_partial'])))
        c['trajectory_seconds_excluding_cache_and_audit']=sum(c[k] for k in ('shared_warmup_seconds','target_training_seconds','aux_training_seconds','total_acquisition_seconds'))
        curves.append(c)
    a.cr.csv_atomic(out/'summary.csv',rows); a.cr.csv_atomic(out/'integrated.csv',curves); a.cr.csv_atomic(out/'acquisition_classes.csv',classes)
    print(f'[SUMMARY] {len(curves)} complete switched trajectories; {len(rows)} target stages (5% reused)',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',nargs='+',choices=list(CASES),default=list(CASES)); p.add_argument('--dry-run',action='store_true')
    p.add_argument('--seed',type=int,choices=[42],default=42,help='Only the completed PAL48-A seed 42 is supported in this diagnostic.')
    args=p.parse_args(); seed=args.seed; require(len(set(args.cases))==len(args.cases),'Duplicate cases')
    source=ROOT/'runs/pal48a'; out=ROOT/'runs/pal48s'; warm=read(a.warm_path(source,seed,'morph_only')/'result.json'); cfg=warm['config']; context=cfg['context']
    require(context['version']=='pal48a_online_v1' and context['target']=='rgb' and not context['test_evaluation'],'Wrong PAL48-A protocol')
    proto,ref=a.get_protocol(ROOT/'runs/pal47/rgb_margin')
    for f,h in context['code_sha256'].items(): a.cr.verify_hash(ROOT/f,h)
    root=Path(context['data_root']); cache=ROOT/'feature_cache/rice/morphology_v1.npz'
    require(str(root)==ref['data_root'] and a.digest(cache)==context['cache_sha256']==ref['morphology_cache_sha256'],'Dataset/cache mismatch')
    manifests={s:a.al.read_manifest(str(root),s) for s in ('train','val','test')}
    require([len(manifests[s]) for s in ('train','val','test')]==[24767,3095,3100],'Dataset size mismatch')
    a.al.verify_manifests(*manifests.values(),check_files=not args.dry_run)
    for s,m in manifests.items(): require(hashlib.sha256(json.dumps([list(m.paths),m.labels.tolist()],separators=(',',':')).encode()).hexdigest()==context['manifests_sha256'][s],f'Manifest mismatch: {s}')
    morph=a.attach(root,manifests,cache); data=dict(rgb=(manifests['train'],manifests['val']),morph=(morph['train'],morph['val']))
    require(torch.cuda.is_available(),'CUDA unavailable'); device=torch.device('cuda:0')
    runtime=dict(python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(device),numpy=np.__version__)
    require(runtime==context['runtime'],'Runtime changed from PAL48-A; use the same environment')
    require(a.rms.provenance()==context['rms_provenance'],'Original RMS provenance changed')
    if any(CASES[c][2]==RMS for c in args.cases): a.rms.preflight()
    # Validate all first-round sources so summaries remain complete on subset reruns.
    src=sources(source,seed,len(manifests['train']),proto,context,('margin',RMS))
    ctx=dict(context,version='pal48s_scheduled_v1',switch_code_sha256=sha(Path(__file__)),source_version=context['version'],switch_at_pct=5)
    naux=len({CASES[c][0] for c in args.cases if CASES[c][1]=='true_morph'})
    print(f'[PASS] PAL48-A parent checkpoint bytes, source code, cache, manifests, runtime and ordered IDs verified.\n[PLAN] {len(args.cases)} new acquisitions; up to {len(args.cases)+naux} new trainings',flush=True)
    for c in args.cases: print('[PLAN]',c,'morph_only',CASES[c][0],'->',*CASES[c][1:],flush=True)
    if args.dry_run: return
    out.mkdir(parents=True,exist_ok=True)
    with (source/'.run.lock').open('a') as sl, (out/'.run.lock').open('a') as lock:
        fcntl.flock(sl,fcntl.LOCK_SH|fcntl.LOCK_NB); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # Recheck after acquiring locks, before new acquisition.
        src=sources(source,seed,len(manifests['train']),proto,context,('margin',RMS))
        provenance=dict(context=ctx,sources={m:v['binding'] for m,v in src.items()},cases={k:list(v) for k,v in CASES.items()})
        pf=out/'provenance.json'
        if pf.exists(): require(read(pf)==provenance,'Existing PAL48-S provenance differs; use a separate output')
        else: a.al.atomic_json(provenance,pf)
        for case in args.cases:
            execute(out,seed,case,src,proto,ctx,data,device); summarize(out,seed,src)
    print('[COMPLETED] PAL48-S',out,flush=True)

if __name__=='__main__': main()
