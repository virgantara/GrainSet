#!/usr/bin/env python3
"""PAL48-A: native online acquisition with decoupled RGB target classifier."""
from __future__ import annotations
import argparse
import csv
import fcntl
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.utils.data import Dataset
import run_pal47 as p47
import run_pal46 as base
import run_pal46_cr as cr
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import train_al as al
from al.engine import forward_model, move_inputs
from al import oo4al_upstream as rms
from morphology.cache import attach, digest

ARCHS = ('rgb', 'morph_only', 'true_morph')
METHODS = ('margin', rms.METHOD)
BUDGETS = (5, 10, 20, 30, 40)
require = base.require
read = base.read
sha = cr.sha

class DescriptorPool(Dataset):
    """No image access, no hidden labels; use PAL47's identical MLP input interface."""
    def __init__(self, features, ids):
        self.features = features
        self.ids = np.asarray(ids, dtype=np.int64)
    def __len__(self): return len(self.ids)
    def __getitem__(self, i):
        idx = int(self.ids[i])
        return (torch.empty(0, dtype=torch.float32), torch.from_numpy(self.features[idx])), idx

class DescriptorLabeled(DescriptorPool):
    def __init__(self, manifest, ids):
        super().__init__(manifest.morphology, ids)
        # Only revealed labels enter this dataset, in ordered selected IDs.
        self.labels = np.asarray(manifest.labels)[self.ids].copy()
    def __getitem__(self, i):
        x, idx = super().__getitem__(i)
        return x, int(self.labels[i]), idx


def sync(device):
    if str(device).startswith('cuda'): torch.cuda.synchronize(device)


def peak(device):
    if not str(device).startswith('cuda'): return None, None
    return int(torch.cuda.max_memory_allocated(device)), int(torch.cuda.max_memory_reserved(device))


def reset_peak(device):
    if str(device).startswith('cuda'):
        sync(device); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)


def array_sha(x): return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def save_npz(path, **arrays):
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **arrays); tmp.replace(path)


def calibration(y, p):
    def ece(q, t):
        bins = np.minimum((q*15).astype(int), 14)
        return float(100*sum(np.count_nonzero(bins==k)*abs(q[bins==k].mean()-t[bins==k].mean())
                             for k in range(15) if np.any(bins==k))/len(q))
    p = p.astype(np.float64); q = p[:,7]; t = (y==7).astype(float)
    return dict(im_brier=float(np.mean((q-t)**2)), im_ece_pp=ece(q,t),
                multiclass_ece_pp=ece(p.max(1),(p.argmax(1)==y).astype(float)))


def evaluate(model, val, variant, ev_tf, cfg, path, device):
    ids = np.arange(len(val), dtype=np.int64)
    ds = DescriptorLabeled(val, ids) if variant=='morph_only' else al.LabeledDataset(val, ids, ev_tf)
    loader = al.make_loader(ds, cfg.pool_batch_size, cfg.workers, device=device)
    seen,y,p,_ = al.inference(model, loader, device)
    require(np.array_equal(seen,ids) and np.array_equal(y,val.labels), 'Validation order mismatch')
    metrics,cm = al.classify(y,p)
    metrics.update(al.bag_metrics(y,p,bag_sizes=cfg.bag_sizes,rates=cfg.bag_rates,repetitions=cfg.bag_repetitions,seed=2026))
    metrics.update(calibration(y,p))
    save_npz(path/'val_predictions.npz',paths=np.asarray(val.paths),y_true=y,probabilities=p,y_pred=p.argmax(1))
    np.savetxt(path/'val_confusion.csv',cm,fmt='%d',delimiter=','); al.atomic_json(metrics,path/'val_metrics.json')
    return metrics


def train_model(path, variant, ids, seed, budget, protocol, context, binding, data, device):
    """Train on fixed IDs from the CURRENT online stage, never a future trajectory."""
    cfg = dict(protocol, patience=50 if budget==2 else protocol['patience'],
               single_pct=budget, round_seed=seed+300003, training_seed=seed,
               pal48_variant=variant, data_pipeline='cache_only' if variant=='morph_only' else 'grainset_original',
               context=context, binding=binding)
    selection = dict(config=cfg, labeled_indices=list(ids), seed=seed)
    path.mkdir(parents=True,exist_ok=True); sf=path/'selection.json'; rf=path/'result.json'
    if sf.exists(): require(read(sf)==selection,f'{path}: training selection/config changed')
    else:
        require(not any((path/f).exists() for f in ('best.pt','last.pt','result.json')),f'{path}: orphan checkpoint')
        al.atomic_json(selection,sf)
    if rf.exists():
        r=read(rf); require(r['config']==cfg,f'{path}: config changed')
        for f,h in r['artifact_sha256'].items(): cr.verify_hash(path/f,h)
        print('[SKIP TRAIN]',path,flush=True); return r
    tr,va = data['rgb' if variant=='rgb' else 'morph']
    args=SimpleNamespace(**cfg,workers=0); tr_tf,ev_tf=al.make_transforms(args.image_size)
    resumed=(path/'last.pt').exists()
    interrupted=resumed or (path/'best.pt').exists()
    # If training ended but result publication was interrupted, restart from scratch rather than assume its best epoch.
    require(resumed or not (path/'best.pt').exists(),f'{path}: incomplete result with best.pt but no last.pt; move this training directory aside and rerun')
    al.save_single_sample_list(path/'labeled_samples.csv',tr,ids)
    al.seed_everything(args.round_seed,args.deterministic)
    reset_peak(device); t=time.perf_counter()
    model=p47.make_model(al,variant,args.backend,args.pretrained and not resumed).to(device)
    ds=DescriptorLabeled(tr,ids) if variant=='morph_only' else al.LabeledDataset(tr,ids,tr_tf)
    vd=DescriptorLabeled(va,np.arange(len(va))) if variant=='morph_only' else al.LabeledDataset(va,np.arange(len(va)),ev_tf)
    print(f'[TRAIN] {path} {variant} labels={len(ids)} patience={args.patience}',flush=True)
    info=al.train_round(model,ds,vd,args,path,device,args.round_seed)
    metrics=evaluate(model,va,variant,ev_tf,args,path,device); sync(device)
    alloc,reserved=peak(device)
    row=dict(seed=seed,label_pct=budget,labeled_count=len(ids),variant=variant,
             training_seconds=time.perf_counter()-t, timing_partial=bool(interrupted),best_epoch=info['best_epoch'],
             parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
             training_peak_allocated_bytes=alloc,training_peak_reserved_bytes=reserved,**{'val_'+k:v for k,v in metrics.items()})
    al.csv_write(path/'history.csv',[row]); del model,ds,vd
    if str(device).startswith('cuda'): torch.cuda.empty_cache()
    files=('best.pt','selection.json','labeled_samples.csv','history.csv','val_predictions.npz','val_metrics.json','val_confusion.csv')
    result=dict(config=cfg,metrics=row,artifact_sha256={f:sha(path/f) for f in files})
    al.atomic_json(result,rf); return result


def parent_binding(path):
    r=read(path/'result.json')
    for f,h in r['artifact_sha256'].items(): cr.verify_hash(path/f,h)
    return dict(path=str(path),result_sha256=sha(path/'result.json'),selection_sha256=sha(path/'selection.json'),checkpoint_sha256=sha(path/'best.pt'))


@torch.no_grad()
def infer_pool(model, manifest, pool, variant, tf, cfg, device):
    # In particular DescriptorPool never receives a Manifest or labels.
    ds=DescriptorPool(manifest.morphology,pool) if variant=='morph_only' else al.UnlabeledDataset(manifest.paths,pool,tf,manifest.morphology if variant=='true_morph' else None)
    loader=al.make_loader(ds,cfg['pool_batch_size'],0,device=device)
    seen=[]; logits=[]; probs=[]; model.eval()
    for x,i in loader:
        with torch.autocast(device_type='cuda',enabled=str(device).startswith('cuda')):
            z,_=forward_model(model,move_inputs(x,device),False)
        z=z.float(); logits.append(z.cpu().numpy()); probs.append(z.softmax(1).cpu().numpy()); seen.extend(i.tolist())
    z=np.concatenate(logits); p=np.concatenate(probs)
    require(np.array_equal(seen,pool) and z.shape==(len(pool),8) and np.isfinite(z).all() and np.isfinite(p).all(),'Invalid pool inference')
    return z,p


def validate_query(s, previous, initial, n, budget, meta, path):
    require(s['metadata']==meta and s['initial_indices']==initial and s['previous_labeled_count']==len(previous),'Acquisition provenance mismatch')
    ids=s['labeled_indices']; q=s['queried_indices']; pool=al.complement(n,previous)
    require(ids==previous+q and len(ids)==round(n*budget/100) and len(set(ids))==len(ids) and set(q).issubset(set(pool.tolist())), 'Invalid nested online acquisition')
    require(s['acquisition_executed'] is True,'Not online acquisition')
    cr.verify_hash(path/'pool_predictions.npz',s['pool_predictions_sha256'])
    with np.load(path/'pool_predictions.npz',allow_pickle=False) as z:
        require(np.array_equal(z['pool_indices'],pool) and z['logits'].shape==z['probabilities'].shape==(len(pool),8) and np.isfinite(z['logits']).all() and np.isfinite(z['probabilities']).all() and np.allclose(z['probabilities'].sum(1),1,atol=1e-6),'Invalid saved pool predictions')
        require(s['diagnostics']['logits_sha256']==array_sha(z['logits']) and s['diagnostics']['pool_sha256']==array_sha(pool),'Pool digest mismatch')
        if meta['method']=='margin':
            expected=al.select_indices('margin',pool,len(q),z['probabilities'],None,meta['seed']+10007*budget,meta['protocol']['candidate_multiplier'])
            require(np.array_equal(expected,q),'Margin ranking mismatch')
        else:
            require(s['diagnostics']['provenance']==meta['rms_provenance'] and s['diagnostics']['selected_indices']==q,'Original RMS provenance mismatch')
    return s


def acquire_online(path,parent,previous,initial,budget,seed,variant,method,protocol,context,data,device):
    path.mkdir(parents=True,exist_ok=True); sf=path/'acquisition.json'
    manifest=data['rgb' if variant=='rgb' else 'morph'][0]
    pool=al.complement(len(manifest),previous); count=round(len(manifest)*budget/100)-len(previous)
    require(count>0 and count<=len(pool),'Invalid target budget')
    pb=parent_binding(parent)
    require(read(parent/'selection.json')['labeled_indices']==previous,'Parent IDs mismatch')
    meta=dict(seed=seed,budget=budget,method=method,acquisition_model=variant,protocol=protocol,context=context,parent=pb,
              rms_provenance=context['rms_provenance'] if method==rms.METHOD else None)
    if sf.exists():
        print('[SKIP QUERY]',path,flush=True)
        return validate_query(read(sf),previous,initial,len(manifest),budget,meta,path)
    require(not (path/'target_rgb').exists() and not (path/'selector').exists(),f'{path}: orphan training')
    reset_peak(device); t=time.perf_counter()
    model=p47.make_model(al,variant,protocol['backend'],False).to(device)
    al.load_weights(model,parent/'best.pt',device); sync(device); load_s=time.perf_counter()-t
    _,tf=al.make_transforms(protocol['image_size']); t=time.perf_counter()
    logits,prob=infer_pool(model,manifest,pool,variant,tf,protocol,device); sync(device)
    infer_s=time.perf_counter()-t; alloc,reserved=peak(device); del model
    if str(device).startswith('cuda'): torch.cuda.empty_cache()
    t=time.perf_counter(); query_seed=seed+10007*budget
    if method==rms.METHOD:
        selected,d=rms.query(logits,pool,count,query_seed,protocol['pool_batch_size'])
    else:
        selected=al.select_indices('margin',pool,count,prob,None,query_seed,protocol['candidate_multiplier'])
        d=dict(logits_sha256=array_sha(logits),pool_sha256=array_sha(pool))
    selection_s=time.perf_counter()-t
    d.update(model_load_seconds=load_s,inference_seconds=infer_s,selector_wall_seconds=selection_s,
             query_seconds_excluding_load=infer_s+selection_s, total_acquisition_seconds=load_s+infer_s+selection_s, pool_model_peak_allocated_bytes=alloc,pool_model_peak_reserved_bytes=reserved,
             pool_size=len(pool),selected_count=count,seed=query_seed)
    q=selected.tolist(); print(f'[QUERY] {variant} {method} {budget}% +{count}: pool={infer_s:.3f}s selector={selection_s:.3f}s',flush=True)
    save_npz(path/'pool_predictions.npz',pool_indices=pool,logits=logits,probabilities=prob)
    s=dict(metadata=meta,acquisition_executed=True,initial_indices=initial,previous_labeled_count=len(previous),queried_indices=q,labeled_indices=previous+q,
           diagnostics=d,pool_predictions_sha256=sha(path/'pool_predictions.npz'))
    validate_query(s,previous,initial,len(manifest),budget,meta,path); al.atomic_json(s,sf)
    return s


def warm_path(out,seed,variant): return out/'warmup'/f'seed_{seed}'/variant

def stage(out,seed,method,variant,budget): return out/f'seed_{seed}'/method/variant/f'single_{budget}pct'


def run_trajectory(out,seed,variant,method,budgets,initial,protocol,context,data,device):
    parent=warm_path(out,seed,variant); previous=initial
    for i,budget in enumerate(budgets):
        path=stage(out,seed,method,variant,budget)
        s=acquire_online(path,parent,previous,initial,budget,seed,variant,method,protocol,context,data,device)
        binding=dict(acquisition_sha256=sha(path/'acquisition.json'))
        train_model(path/'target_rgb','rgb',s['labeled_indices'],seed,budget,protocol,context,binding,data,device)
        # No need to train the acquisition-only model after the final requested budget.
        if i+1<len(budgets) and variant!='rgb':
            train_model(path/'selector',variant,s['labeled_indices'],seed,budget,protocol,context,binding,data,device)
        parent=path/('target_rgb' if variant=='rgb' else 'selector'); previous=s['labeled_indices']


def summarize(out):
    rows=[]; warm=[]; classes=[]
    for f in sorted(out.glob('warmup/seed_*/*/result.json')):
        r=read(f); warm.append(dict(r['metrics'],result_path=str(f.parent)))
    for f in sorted(out.glob('seed_*/*/*/single_*pct/target_rgb/result.json')):
        r=read(f); p=f.parent.parent; s=read(p/'acquisition.json'); m=s['metadata']; d=s['diagnostics']
        prev=read(Path(m['parent']['path'])/'result.json')['metrics']
        aux=read(p/'selector/result.json')['metrics'] if (p/'selector/result.json').is_file() else None
        rows.append(dict(r['metrics'],method=m['method'],acquisition_model=m['acquisition_model'],target_classifier='rgb',
                         query_count=len(s['queried_indices']),parent_selector_f1=prev['val_macro_f1'],
                         parent_selector_parameters=prev['parameters'],
                         model_load_seconds=d['model_load_seconds'],pool_inference_seconds=d['inference_seconds'],selector_wall_seconds=d['selector_wall_seconds'],
                         query_seconds_excluding_load=d['query_seconds_excluding_load'],total_acquisition_seconds=d['total_acquisition_seconds'],pool_model_peak_allocated_bytes=d['pool_model_peak_allocated_bytes'],pool_model_peak_reserved_bytes=d['pool_model_peak_reserved_bytes'],
                         aux_training_seconds=aux['training_seconds'] if aux else '',aux_timing_partial=aux['timing_partial'] if aux else '',result_path=str(f.parent)))
        with (f.parent/'labeled_samples.csv').open(newline='') as stream:
            label_rows=list(csv.DictReader(stream))
        require([int(x['index']) for x in label_rows]==s['labeled_indices'],'Revealed CSV order mismatch')
        labels=np.asarray([int(x['revealed_label']) for x in label_rows],dtype=np.int64)
        queried=labels[s['previous_labeled_count']:]
        for k,name in enumerate(('NOR','F&S','SD','MY','AP','BN','UN','IM')):
            classes.append(dict(seed=m['seed'],method=m['method'],acquisition_model=m['acquisition_model'],budget=m['budget'],class_id=k,class_name=name,query_count=int(np.sum(queried==k)),cumulative_count=int(np.sum(labels==k))))
    cr.csv_atomic(out/'acquisition_classes.csv',classes)
    cr.csv_atomic(out/'warmup_summary.csv',warm); cr.csv_atomic(out/'summary.csv',rows)
    integrated=[]
    for seed,method,v in sorted({(r['seed'],r['method'],r['acquisition_model']) for r in rows}):
        rs={r['label_pct']:r for r in rows if (r['seed'],r['method'],r['acquisition_model'])==(seed,method,v)}
        for end in (10,40):
            bs=[b for b in BUDGETS if b<=end]
            if not all(b in rs for b in bs): continue
            weights=np.diff(bs)/(bs[-1]-bs[0]); row=dict(seed=seed,method=method,acquisition_model=v,interval=f'5-{end}')
            for k in cr.METRICS:
                a=np.array([rs[b][k] for b in bs]); row['nAULC_'+k]=float(np.sum(weights*(a[:-1]+a[1:])/2))
            row['total_acquisition_seconds']=sum(rs[b]['total_acquisition_seconds'] for b in bs)
            row['query_seconds_excluding_load']=sum(rs[b]['query_seconds_excluding_load'] for b in bs)
            row['pool_inference_seconds']=sum(rs[b]['pool_inference_seconds'] for b in bs)
            row['target_training_seconds']=sum(rs[b]['training_seconds'] for b in bs)
            row['aux_training_seconds_before_final']=sum(float(rs[b]['aux_training_seconds'] or 0) for b in bs[:-1])
            row['shared_warmup_seconds']=next((w['training_seconds'] for w in warm if w['seed']==seed and w['variant']==v),None)
            row['trajectory_seconds_excluding_cache_and_audit']=row['shared_warmup_seconds']+row['target_training_seconds']+row['aux_training_seconds_before_final']+row['total_acquisition_seconds']
            row['timing_partial']=any(rs[b]['timing_partial'] or rs[b]['aux_timing_partial'] is True for b in bs) or any(w['timing_partial'] for w in warm if w['seed']==seed and w['variant']==v)
            integrated.append(row)
    cr.csv_atomic(out/'integrated.csv',integrated)
    stats=[]
    for method,v,b in sorted({(r['method'],r['acquisition_model'],r['label_pct']) for r in rows}):
        group=[r for r in rows if (r['method'],r['acquisition_model'],r['label_pct'])==(method,v,b)]
        for key in cr.METRICS:
            x=np.asarray([r[key] for r in group],dtype=float)
            stats.append(dict(method=method,acquisition_model=v,budget=b,metric=key,n=len(x),seeds=';'.join(str(r['seed']) for r in group),mean=float(x.mean()),sd=float(x.std(ddof=1)) if len(x)>1 else ''))
    cr.csv_atomic(out/'seed_summary.csv',stats)
    print(f'[SUMMARY] {len(rows)} RGB target stages, {len(warm)} shared warmups',flush=True)


def get_protocol(source):
    cfgs=[]
    for v in ARCHS:
        p=source/'single_2pct'/v/'seed_42'; r=read(p/'result.json'); s=read(p/'selection.json'); c=r['config']
        require(s['config']==c and c['pal47_variant']==v and c['single_pct']==2 and c['patience']==50 and c['training_seed']==42 and not s['acquisition_executed'],'Wrong PAL47 reference')
        require(s['labeled_indices']==base.initial_ids(24767,42),'PAL47 initial IDs mismatch')
        for f,h in c['source_code_sha256'].items(): cr.verify_hash(ROOT/f,h)
        cfgs.append(c)
    proto={k:cfgs[0][k] for k in base.KEYS}; proto['patience']=10
    require(proto['epochs']==50 and proto['single_initial_pct']==2 and not proto['single_eval_test'],'Unexpected protocol')
    require(all(all(c[k]==cfgs[0][k] for k in base.KEYS) and c['data_root']==cfgs[0]['data_root'] and c['morphology_cache_sha256']==cfgs[0]['morphology_cache_sha256'] for c in cfgs),'PAL47 reference configs differ')
    return proto, cfgs[0]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--max-budget',type=int,choices=BUDGETS,default=10)
    p.add_argument('--seeds',type=int,nargs='+',default=[42]); p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS))
    p.add_argument('--acquisition-models',nargs='+',choices=ARCHS,default=list(ARCHS)); p.add_argument('--dry-run',action='store_true')
    a=p.parse_args(); require(all(0<=s<2**31-1000000 for s in a.seeds) and len(set(a.seeds))==len(a.seeds),'Invalid seeds')
    require(len(set(a.methods))==len(a.methods) and len(set(a.acquisition_models))==len(a.acquisition_models),'Duplicate method/model')
    source=ROOT/'runs/pal47/rgb_margin'; proto,cfg=get_protocol(source)
    root=Path(cfg['data_root']); manifests={s:al.read_manifest(str(root),s) for s in ('train','val','test')}
    require([len(manifests[s]) for s in ('train','val','test')]==[24767,3095,3100],'Dataset size mismatch')
    al.verify_manifests(*manifests.values(),check_files=not a.dry_run)
    cache=ROOT/'feature_cache/rice/morphology_v1.npz'; require(digest(cache)==cfg['morphology_cache_sha256'],'Cache mismatch')
    morph=attach(root,manifests,cache); data=dict(rgb=(manifests['train'],manifests['val']),morph=(morph['train'],morph['val']))
    # Source reference is configuration only; no PAL47 weights or later selected IDs are consumed.
    code=dict(cfg['source_code_sha256']); code.update({f:sha(ROOT/f) for f in ('scripts/run_pal48a.py','src/al/acquisition.py','src/al/oo4al_upstream.py','scripts/oo4al_upstream_worker.py','src/morphology/cache.py')})
    context=dict(version='pal48a_online_v1',data_root=str(root),cache_sha256=digest(cache),code_sha256=code,
                 manifests_sha256={s:hashlib.sha256(json.dumps([list(m.paths),m.labels.tolist()],separators=(',',':')).encode()).hexdigest() for s,m in manifests.items()},
                 rms_provenance=rms.provenance(),warmup='fresh_seed_specific_2pct_fixed50',target='rgb',test_evaluation=False)
    require(torch.cuda.is_available(),'CUDA unavailable'); device=torch.device('cuda:0')
    context['runtime']=dict(python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(device),numpy=np.__version__)
    if rms.METHOD in a.methods: rms.preflight()
    bs=[b for b in BUDGETS if b<=a.max_budget]; total=len(a.seeds)*(len(a.acquisition_models)+len(a.methods)*(len(a.acquisition_models)*len(bs)+sum(v!='rgb' for v in a.acquisition_models)*(len(bs)-1)))
    print(f'[PLAN] {len(a.seeds)} seeds, {len(a.methods)*len(a.acquisition_models)} trajectories/seed, {bs}, up to {total} model trainings',flush=True)
    print('[PASS] PAL47 configuration, source fingerprints, manifests, cache, CUDA and selected RMS runtime preflight',flush=True)
    if a.dry_run:return
    out=ROOT/'runs/pal48a'; out.mkdir(parents=True,exist_ok=True)
    with (out/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for seed in a.seeds:
            initial=base.initial_ids(len(manifests['train']),seed)
            for v in a.acquisition_models:
                train_model(warm_path(out,seed,v),v,initial,seed,2,proto,context,{'kind':'shared_random_initial'},data,device)
            for method in a.methods:
                for v in a.acquisition_models:
                    run_trajectory(out,seed,v,method,bs,initial,proto,context,data,device); summarize(out)
        print('[COMPLETED] PAL48-A',out,flush=True)

if __name__=='__main__':main()
