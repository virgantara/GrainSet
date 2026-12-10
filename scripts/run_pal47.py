#!/usr/bin/env python3
"""PAL47: fixed-set morphology information and capacity controls; no acquisition."""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import run_pal46 as base
import run_pal46_cr as cr

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / 'runs/pal46/native_fixed50'
BUDGETS = (2, 5, 10)
SEEDS = (42, 43, 44)
VARIANTS = ('rgb', 'morph_only', 'true_morph', 'shuffled_morph', 'rgb_matched')
METRICS = cr.METRICS
require = base.require


def make_sources(warm, sources, arch, method):
    i = cr.ARCHS.index(arch)
    result = {2: warm[i], 5: sources[i, method, 5], 10: sources[i, method, 10]}
    require(result[2]['ids'] == result[5]['ids'][:len(result[2]['ids'])]
            and result[5]['ids'] == result[10]['ids'][:len(result[5]['ids'])], 'Non-nested source')
    return result


def shuffle_donors(ids, seed):
    """A label-free fixed random cycle: no self donor, no samples outside ids."""
    ids = np.asarray(ids, dtype=np.int64)
    require(len(ids) >= 2 and len(np.unique(ids)) == len(ids), 'Invalid shuffle IDs')
    order = np.random.default_rng(seed).permutation(len(ids))
    donors = np.empty_like(ids)
    donors[order] = ids[np.roll(order, 1)]
    require(np.all(donors != ids) and set(donors) == set(ids), 'Invalid donor permutation')
    return donors


def shuffled_data(train, val, ids, budget):
    ids = np.asarray(ids, dtype=np.int64)
    vi = np.arange(len(val), dtype=np.int64)
    td = shuffle_donors(ids, 47000 + 10*budget + 1)
    vd = shuffle_donors(vi, 47000 + 10*budget + 2)
    tx = train.morphology.copy(); vx = val.morphology.copy()
    tx[ids] = train.morphology[td]; vx[vi] = val.morphology[vd]
    mapping = dict(train_indices=ids.tolist(), train_donors=td.tolist(),
                   val_indices=vi.tolist(), val_donors=vd.tolist(),
                   protocol='fixed_label_free_split_local_random_cycle',
                   train_shuffle_seed=47000+10*budget+1, val_shuffle_seed=47000+10*budget+2)
    return replace(train, morphology=tx), replace(val, morphology=vx), mapping


def mapping_sha(mapping):
    return hashlib.sha256(json.dumps(mapping, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def make_model(al, variant, backend, pretrained):
    import torch
    from torch import nn
    from morphology.model import MorphologyFusion
    if variant == 'rgb':
        return al.make_model(backend, pretrained=pretrained, morphology=False)
    if variant in ('true_morph', 'shuffled_morph'):
        return al.make_model(backend, pretrained=pretrained, morphology=True)
    if variant == 'morph_only':
        class MorphOnly(nn.Module):
            def __init__(self):
                super().__init__()
                self.morphology = nn.Sequential(nn.Linear(30,128), nn.LayerNorm(128), nn.GELU(),
                                                nn.Dropout(.1), nn.Linear(128,64), nn.LayerNorm(64))
                self.classifier = nn.Linear(64,8)
            def forward(self, inputs):
                return self.classifier(self.morphology(inputs[1]))
        return MorphOnly()
    if variant == 'rgb_matched':
        class RGBMatched(MorphologyFusion):
            def forward_features(self, images):
                z = self.backbone(images).flatten(1)
                # No added trainable parameters or handcrafted descriptors. Same fusion head.
                aux = torch.nn.functional.layer_norm(z[:, :30], (30,))
                return torch.cat((z, self.morphology(aux)), dim=1)
        return RGBMatched(al.make_model(backend, pretrained=pretrained, morphology=False), 8)
    raise ValueError(variant)


def build_plans(src, protocol, morph_cfg, code, out, arch, method, maps):
    plans = []
    for budget in BUDGETS:
        s = src[budget]
        for seed in SEEDS:
            for variant in VARIANTS:
                cfg = dict(protocol, data_root=s['config']['data_root'], single_pct=budget,
                           continue_from_pct=None, patience=50 if budget==2 else 10,
                           pal47_variant=variant, pal47_protocol='fixed_nested_set_training_seed_only',
                           source_code_sha256=code, training_seed=seed, round_seed=seed+300003,
                           source_selection_seed=42, source_architecture=arch, source_method=method,
                           replay_source={k:s[k] for k in ('source','source_selection_sha256','source_result_sha256')},
                           morphology_cache_sha256=morph_cfg['cache_sha256'])
                if variant in ('morph_only','true_morph','shuffled_morph'):
                    cfg['morphology'] = dict(morph_cfg, selection_protocol='pal47_fixed_set',
                                             architecture='morph30_mlp64' if variant=='morph_only' else 'resnet50_morph30_mlp64',
                                             descriptor_view='split_local_shuffled_original_image' if variant=='shuffled_morph' else 'original_unaugmented_image')
                if variant == 'shuffled_morph':
                    cfg['shuffle_mapping_sha256'] = mapping_sha(maps[budget])
                if variant == 'rgb_matched':
                    cfg['auxiliary_rgb_branch'] = 'first_30_pooled_rgb_features_parameter_free_layer_norm_same_fusion_mlp'
                sel = dict(config=cfg, method='pal47_fixed_set', seed=seed,
                           source_selection_seed=42, labeled_indices=s['ids'],
                           initial_indices=s['initial'], queried_indices=s['query'],
                           previous_labeled_count=len(s['ids'])-len(s['query']),
                           continued_from_pct=None, acquisition_executed=False)
                path = out/f'single_{budget}pct'/variant/f'seed_{seed}'
                plans.append((path,budget,seed,variant,cfg,sel))
    return plans


def train_one(path, cfg, sel, train, val, device, al, mapping=None):
    path.mkdir(parents=True, exist_ok=True)
    sf, rf = path/'selection.json', path/'result.json'
    if sf.exists():
        require(base.read(sf)==sel, f'{path}: changed selection/config')
    else:
        require(not rf.exists() and not (path/'best.pt').exists() and not (path/'last.pt').exists(), f'{path}: orphan files')
        al.atomic_json(sel,sf)
    if mapping is not None:
        require(mapping_sha(mapping)==cfg['shuffle_mapping_sha256'], 'Invalid shuffle fingerprint')
        mf=path/'shuffle_mapping.json'
        if mf.exists(): require(base.read(mf)==mapping, f'{path}: changed shuffle mapping')
        else: al.atomic_json(mapping,mf)
    if rf.exists():
        r=base.read(rf); require(r['config']==cfg, f'{path}: config mismatch')
        for f in cr.FILES+('best.pt',): require((path/f).is_file(),f'{path}: missing {f}')
        print('[SKIP]',path,flush=True); return r['metrics']
    args=SimpleNamespace(**cfg,workers=0)
    ids=sel['labeled_indices']; seed=sel['seed']; rs=cfg['round_seed']
    al.save_single_sample_list(path/'labeled_samples.csv',train,ids)
    tr_tf,ev_tf=al.make_transforms(args.image_size)
    al.seed_everything(rs,args.deterministic)
    model=make_model(al,cfg['pal47_variant'],args.backend,args.pretrained and not (path/'last.pt').exists()).to(device)
    params=sum(p.numel() for p in model.parameters()); trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'[MODEL] {cfg["pal47_variant"]} parameters={params} trainable={trainable}',flush=True)
    t=time.perf_counter()
    info=al.train_round(model,al.LabeledDataset(train,ids,tr_tf),al.LabeledDataset(val,np.arange(len(val)),ev_tf),args,path,device,rs)
    metrics=al.evaluate_and_save(model,val,ev_tf,args,device,path,'val',seed)
    row=dict(method=sel['method'],seed=seed,round=0,label_pct=cfg['single_pct'],labeled_count=len(ids),
             initial_count=len(sel['initial_indices']),acquired=0,source_query_count=len(sel['queried_indices']),
             training_seconds=round(time.perf_counter()-t,2),best_epoch=info['best_epoch'],
             parameters=params,trainable_parameters=trainable,**{'val_'+k:v for k,v in metrics.items()})
    al.csv_write(path/'history.csv',[row]); al.atomic_json({'config':cfg,'metrics':row},rf)
    del model; al.torch.cuda.empty_cache()
    return row


def summarize(plans, out, val):
    rows=[]
    for path,b,seed,v,cfg,sel in plans:
        if not (path/'result.json').is_file(): continue
        r=base.read(path/'result.json'); require(r['config']==cfg and base.read(path/'selection.json')==sel,f'{path}: changed provenance')
        if v=='shuffled_morph': require(mapping_sha(base.read(path/'shuffle_mapping.json'))==cfg['shuffle_mapping_sha256'],f'{path}: shuffle mapping mismatch')
        for f in cr.FILES+('best.pt',): require((path/f).is_file(),f'{path}: missing {f}')
        m=r['metrics']; require(m['seed']==seed and m['labeled_count']==len(sel['labeled_indices']) and m['label_pct']==b,f'{path}: metric metadata mismatch')
        rows.append(dict(m,variant=v,source_architecture=cfg['source_architecture'],source_method=cfg['source_method'],source_selection_seed=42,
                         source_selection_sha256=cfg['replay_source']['source_selection_sha256'],result_path=str(path),
                         **cr.prediction_metrics(path/'val_predictions.npz',val)))
    if not rows: return
    cr.csv_atomic(out/'summary.csv',rows)
    stats=[]; effects=[]
    by={(r['label_pct'],r['seed'],r['variant']):r for r in rows}
    for b in BUDGETS:
        for v in VARIANTS:
            rr=[by[b,s,v] for s in SEEDS if (b,s,v) in by]
            if not rr: continue
            for m in METRICS+('training_seconds','parameters','trainable_parameters'):
                x=[r[m] for r in rr]
                stats.append(dict(budget=b,variant=v,metric=m,n=len(x),seeds=';'.join(str(r['seed']) for r in rr),mean=float(np.mean(x)),sd=float(np.std(x,ddof=1)) if len(x)>1 else ''))
        for a,c in [('true_morph','rgb'),('true_morph','shuffled_morph'),('true_morph','rgb_matched'),('morph_only','rgb'),('rgb_matched','rgb'),('shuffled_morph','rgb')]:
            ss=[s for s in SEEDS if (b,s,a) in by and (b,s,c) in by]
            if not ss: continue
            for m in METRICS:
                x=[by[b,s,a][m]-by[b,s,c][m] for s in ss]
                effects.append(dict(budget=b,comparison=f'{a} - {c}',metric=m,n=len(ss),seeds=';'.join(map(str,ss)),mean_delta=float(np.mean(x)),sd_delta=float(np.std(x,ddof=1)) if len(x)>1 else '',wins=sum(d<0 if 'mae' in m or 'brier' in m or 'ece' in m else d>0 for d in x)))
        for s in SEEDS:
            if (b,s,'true_morph') in by and (b,s,'rgb_matched') in by:
                require(by[b,s,'true_morph']['parameters']==by[b,s,'rgb_matched']['parameters'] and by[b,s,'true_morph']['trainable_parameters']==by[b,s,'rgb_matched']['trainable_parameters'], 'Parameter match failed')
            if (b,s,'true_morph') in by and (b,s,'shuffled_morph') in by:
                require(by[b,s,'true_morph']['parameters']==by[b,s,'shuffled_morph']['parameters'], 'Shuffle capacity mismatch')
    cr.csv_atomic(out/'seed_summary.csv',stats); cr.csv_atomic(out/'paired_effects.csv',effects)
    print(f'[SUMMARY] {len(rows)}/45 completed runs',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--budgets',nargs='+',type=int,choices=BUDGETS,default=list(BUDGETS))
    p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=list(SEEDS))
    p.add_argument('--variants',nargs='+',choices=VARIANTS,default=list(VARIANTS))
    p.add_argument('--source-architecture',choices=cr.ARCHS,default='rgb')
    p.add_argument('--source-method',choices=cr.METHODS,default='margin')
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    sys.path.insert(0,str(ROOT/'src')); import train_al as al
    from morphology.cache import attach,digest
    cfg=base.read(base.stage(NATIVE/'rgb',5,a.source_method,42)/'result.json')['config']
    protocol={k:cfg[k] for k in base.KEYS}
    require(protocol['epochs']==50 and protocol['patience']==10 and protocol['single_initial_pct']==2 and not protocol['single_eval_test'],'Unexpected protocol')
    root=Path(cfg['data_root']).resolve(); manifests={s:al.read_manifest(str(root),s) for s in ('train','val','test')}
    require([len(manifests[s]) for s in ('train','val','test')]==[24767,3095,3100],'Dataset size mismatch')
    al.verify_manifests(*manifests.values(),check_files=not a.dry_run)
    warm, sources, pv=cr.audit_sources(NATIVE,manifests['train'],root,protocol,[a.source_method],[5,10],check_checkpoints=False)
    code=cr.verify_code(warm,pv); code[str(Path(__file__).resolve().relative_to(ROOT))]=cr.sha(Path(__file__).resolve())
    src=make_sources(warm,sources,a.source_architecture,a.source_method)
    for s in src.values(): cr.prediction_metrics(Path(s['source'])/'val_predictions.npz',manifests['val'])
    cache=ROOT/'feature_cache/rice/morphology_v1.npz'; mc=warm[1]['config']['morphology']
    require(digest(cache)==mc['cache_sha256'],'Cache mismatch'); morph=attach(root,manifests,cache)
    sh={b:shuffled_data(morph['train'],morph['val'],src[b]['ids'],b) for b in BUDGETS}
    out=ROOT/'runs/pal47'/f'{a.source_architecture}_{a.source_method}'
    plans=build_plans(src,protocol,mc,code,out,a.source_architecture,a.source_method,{b:sh[b][2] for b in BUDGETS})
    selected=[p for p in plans if p[1] in a.budgets and p[2] in a.seeds and p[3] in a.variants]
    print(f'[PASS] source metadata, cache, manifests, fixed sets: {len(selected)} planned trainings (of 45)',flush=True)
    print('[NOTE] Source checkpoints not required or byte-verified; no source weights used.',flush=True)
    for path,b,s,v,c,sel in selected: print(f'[PLAN] {b}% seed={s} {v} labels={len(sel["labeled_indices"])} patience={c["patience"]}',flush=True)
    if a.dry_run: return
    require(al.torch.cuda.is_available(),'CUDA unavailable'); device=al.torch.device('cuda:0')
    for path,b,s,v,c,sel in selected:
        print('[TRAIN]',path,flush=True)
        if v=='shuffled_morph': tr,va,mapping=sh[b]
        elif v in ('true_morph','morph_only'): tr,va,mapping=morph['train'],morph['val'],None
        else: tr,va,mapping=manifests['train'],manifests['val'],None
        train_one(path,c,sel,tr,va,device,al,mapping)
        summarize(plans,out,manifests['val'])
    print('[COMPLETED] PAL47',out,flush=True)

if __name__=='__main__': main()
