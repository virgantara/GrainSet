#!/usr/bin/env python3
"""Fixed-selection audit and crossed replay using unchanged GrainSet training functions."""
from __future__ import annotations
import argparse, csv, hashlib, json, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = (5, 10, 20, 30, 40)
METHODS = ('margin', 'oo4al_upstream_rankedms')
KEYS = ('backend','pretrained','epochs','patience','batch_size','pool_batch_size','lr','weight_decay','image_size','candidate_multiplier','deterministic','start_pct','max_pct','step_pct','bag_repetitions','bag_sizes','bag_rates','single_initial_pct','single_eval_test')

def require(condition, message):
    if not condition: raise ValueError(message)

def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def stage(root, budget, method, seed): return root/f'single_{budget}pct'/method/f'seed_{seed}'
def initial_ids(n,seed): return np.random.default_rng(seed).permutation(n)[:round(n*.02)].tolist()

def load_source(path, train, root, budget, method, seed, parent, protocol, morph):
    r=read(path/'result.json'); s=read(path/'selection.json'); cfg=r['config']
    require(s['config']==cfg, f'{path}: config mismatch')
    require(all(cfg[k]==protocol[k] for k in KEYS), f'{path}: training protocol mismatch')
    require(bool(cfg.get('morphology'))==morph, f'{path}: architecture mismatch')
    require(cfg['single_pct']==budget and s['seed']==seed and s['method']==method, f'{path}: budget/seed/method mismatch')
    require(not cfg['single_eval_test'], f'{path}: unexpected test evaluation')
    ids=s['labeled_indices']; ini=initial_ids(len(train),seed); q=s['queried_indices']
    require(s['initial_indices']==ini and ids[:len(ini)]==ini, f'{path}: initial IDs mismatch')
    require(len(ids)==round(len(train)*budget/100) and len(set(ids))==len(ids) and all(0<=i<len(train) for i in ids), f'{path}: invalid IDs')
    old=2 if budget==5 else (BUDGETS[BUDGETS.index(budget)-1] if budget>5 else None)
    actual=s.get('continued_from_pct'); require(cfg.get('continue_from_pct')==actual, f'{path}: parent metadata mismatch')
    legacy=budget==5 and method=='margin' and not morph and actual is None
    require(actual==old or legacy, f'{path}: unexpected parent {actual}')
    if budget==2: require(ids==ini and not q, f'{path}: warmup mismatch')
    else:
        require(parent is not None and ids==parent+q and s['previous_labeled_count']==len(parent), f'{path}: non-nested selection')
    with (path/'labeled_samples.csv').open(newline='') as f: rows=list(csv.DictReader(f))
    require([int(x['index']) for x in rows]==ids, f'{path}: CSV order mismatch')
    for row,i in zip(rows,ids):
        old_rel=Path(row['path']).relative_to(Path(cfg['data_root']))
        new_rel=Path(train.paths[i]).relative_to(root)
        require(old_rel==new_rel and int(row['revealed_label'])==int(train.labels[i]), f'{path}: manifest mismatch at {i}')
    return {'ids':ids,'initial':ini,'query':q,'config':cfg,'metrics':r['metrics'],'source':str(path),'source_selection_sha256':sha(path/'selection.json'),'source_result_sha256':sha(path/'result.json'),'legacy_5pct_parent_none':legacy}

def train_fixed(out, config, selection, train, val, device, al):
    out.mkdir(parents=True,exist_ok=True)
    sf=out/'selection.json'; rf=out/'result.json'
    if sf.exists(): require(read(sf)==selection,f'{sf}: changed selection/config; use a new output')
    else:
        require(not rf.exists() and not (out/'last.pt').exists() and not (out/'best.pt').exists(),f'{out}: orphaned files')
        al.atomic_json(selection,sf)
    if rf.exists():
        r=read(rf); require(r['config']==config,f'{rf}: changed settings')
        for name in ('best.pt','val_predictions.npz','val_metrics.json','val_confusion.csv','labeled_samples.csv','history.csv'):
            require((out/name).is_file(),f'{out}: missing {name}')
        print('[SKIP]',out,flush=True); return r['metrics']
    args=SimpleNamespace(**config,workers=0)
    ids=selection['labeled_indices']; seed=selection['seed']; rs=seed+300003
    al.save_single_sample_list(out/'labeled_samples.csv',train,ids)
    train_tf,eval_tf=al.make_transforms(args.image_size)
    al.seed_everything(rs,args.deterministic)
    model=al.make_model(args.backend,morphology=bool(config.get('morphology')),pretrained=args.pretrained and not (out/'last.pt').exists()).to(device)
    t=time.perf_counter()
    info=al.train_round(model,al.LabeledDataset(train,ids,train_tf),al.LabeledDataset(val,np.arange(len(val)),eval_tf),args,out,device,rs)
    m=al.evaluate_and_save(model,val,eval_tf,args,device,out,'val',seed)
    row=dict(method=selection['method'],seed=seed,round=0,label_pct=config['single_pct'],labeled_count=len(ids),initial_count=len(selection['initial_indices']),acquired=len(selection['queried_indices']),training_seconds=round(time.perf_counter()-t,2),best_epoch=info['best_epoch'],**{'val_'+k:v for k,v in m.items()})
    al.csv_write(out/'history.csv',[row]); al.atomic_json({'config':config,'metrics':row},rf)
    del model
    al.torch.cuda.empty_cache()
    return row

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['warmup','replay'])
    p.add_argument('--rgb-source',type=Path,default=ROOT/'runs/active_learning')
    p.add_argument('--morph-source',type=Path,default=ROOT/'runs/morphology_active_learning')
    p.add_argument('--morph-cache',type=Path,default=ROOT/'feature_cache/rice/morphology_v1.npz')
    p.add_argument('--output',type=Path,default=ROOT/'runs/pal46')
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    p.add_argument('--fixed-50',action='store_true',help='Warmup only: disable early stopping without changing cosine schedule')
    p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS))
    p.add_argument('--max-budget',type=int,choices=BUDGETS,default=40)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    if a.mode=='replay' and a.fixed_50: p.error('--fixed-50 is warmup only')
    if a.mode=='replay' and a.seeds!=[42,43,44]: p.error('Replay uses historical seed 42 only; do not pass --seeds')
    roots={0:a.rgb_source.resolve(),1:a.morph_source.resolve()}; out=a.output.resolve()
    require(all(out!=r and r not in out.parents and out not in r.parents for r in roots.values()),'Output must be separate from baseline roots')
    sys.path.insert(0,str(ROOT/'src')); import train_al as al
    from morphology.cache import attach,digest
    cfg=read(stage(roots[0],2,'random',42)/'result.json')['config']; protocol={k:cfg[k] for k in KEYS}
    require(protocol['single_initial_pct']==2 and protocol['epochs']==50 and protocol['patience']==10 and not protocol['single_eval_test'],'Unexpected original warmup settings')
    root=Path(cfg['data_root']).resolve(); manifests={s:al.read_manifest(str(root),s) for s in ('train','val','test')}
    require([len(manifests[s]) for s in ('train','val','test')]==[24767,3095,3100],'Dataset sizes differ from PAL')
    al.verify_manifests(*manifests.values(),check_files=not a.dry_run)
    warm={i:load_source(stage(r,2,'random',42),manifests['train'],root,2,'random',42,None,protocol,bool(i)) for i,r in roots.items()}
    cache_hash=warm[1]['config']['morphology']['cache_sha256']
    require(digest(a.morph_cache)==cache_hash,'Morphology cache hash mismatch')
    morph=attach(root,manifests,a.morph_cache)
    data={0:manifests,1:morph}; plans=[]; historical=[]
    source_code={str(f.relative_to(ROOT)):sha(f) for f in (ROOT/'src/train_al.py',ROOT/'src/al/engine.py',ROOT/'src/al/data.py',ROOT/'src/morphology/model.py',ROOT/'src/al/purity.py',Path(__file__).resolve())}
    if a.mode=='warmup':
        profile='fixed50' if a.fixed_50 else 'original'
        for i in (0,1):
            historical.append(dict(warm[i]['metrics'],architecture=['rgb','morphology'][i],profile='historical_seed42'))
        for seed in a.seeds:
            ids=initial_ids(len(manifests['train']),seed)
            for i in (0,1):
                plans.append((out/'warmup'/profile/['rgb','morphology'][i]/f'seed_{seed}',i,seed,2,'random',None,ids,ids,[],None,profile))
    else:
        for method in a.methods:
            prev={i:warm[i]['ids'] for i in roots}
            for b in BUDGETS:
                if b>a.max_budget: break
                sources={i:load_source(stage(r,b,method,42),manifests['train'],root,b,method,42,prev[i],protocol,bool(i)) for i,r in roots.items()}
                for i,src in sources.items():
                    if i: require(src['config']['morphology']['cache_sha256']==cache_hash,'Source morphology cache mismatch')
                    historical.append(dict(src['metrics'],cell=f'F{i}{i}',source_selection_sha256=src['source_selection_sha256'],acquisition_architecture=['rgb','morphology'][i],training_architecture=['rgb','morphology'][i],result_origin='historical'))
                    j=1-i; cell=f'F{i}{j}'; parent=2 if b==5 else BUDGETS[BUDGETS.index(b)-1]
                    plans.append((out/'replay'/method/cell/f'single_{b}pct'/'seed_42',j,42,b,method,parent,src['ids'],src['initial'],src['query'],src,cell))
                    prev[i]=src['ids']
    print(f'[PASS] source lineage, manifests, protocol, cache: {len(plans)} planned trainings',flush=True)
    for path,i,seed,b,method,parent,ids,ini,q,src,tag in plans: print(f'[PLAN] {path} train={i} labels={len(ids)}',flush=True)
    if a.dry_run: return
    require(al.torch.cuda.is_available(),'CUDA unavailable'); device=al.torch.device('cuda:0')
    rows=list(historical); summary=out/('replay' if a.mode=='replay' else Path('warmup')/profile)
    for path,i,seed,b,method,parent,ids,ini,q,src,tag in plans:
        config={**protocol,'data_root':str(root),'single_pct':b,'continue_from_pct':parent,'pal46_mode':a.mode,'source_code_sha256':source_code}
        if a.fixed_50: config['patience']=50
        if i: config['morphology']={**warm[1]['config']['morphology'],'selection_protocol':'fixed_replay' if src else 'warmup_audit'}
        if src: config['replay_source']={k:src[k] for k in ('source','source_selection_sha256','source_result_sha256','legacy_5pct_parent_none')}
        selection=dict(config=config,method=method,seed=seed,labeled_indices=ids,initial_indices=ini,queried_indices=q,previous_labeled_count=len(ids)-len(q),continued_from_pct=parent,acquisition_executed=False)
        print('[TRAIN]',path,flush=True)
        row=train_fixed(path,config,selection,data[i]['train'],data[i]['val'],device,al)
        if src: rows.append(dict(row,cell=tag,source_selection_sha256=src['source_selection_sha256'],acquisition_architecture=['rgb','morphology'][1-i],training_architecture=['rgb','morphology'][i],result_origin='fixed_replay'))
        else: rows.append(dict(row,architecture=['rgb','morphology'][i],profile=tag))
        summary.mkdir(parents=True,exist_ok=True)
        # csv_write uses first row's keys: normalize union for optional fields.
        keys=list(dict.fromkeys(k for r in rows for k in r)); al.csv_write(summary/'summary.csv',[{k:r.get(k,'') for k in keys} for r in rows])
    if a.mode=='replay':
        contrasts=[]
        for method in a.methods:
            for b in BUDGETS:
                if b>a.max_budget: break
                cells={r['cell']:r for r in rows if r['method']==method and r['label_pct']==b}
                for metric in ('val_macro_f1','val_impurity_mae_pp_soft','val_top1'):
                    f00,f01,f10,f11=(cells[c][metric] for c in ('F00','F01','F10','F11'))
                    contrasts.append(dict(method=method,budget=b,metric=metric,F00=f00,F01=f01,F10=f10,F11=f11,representation_RGB_selection=f01-f00,representation_morph_selection=f11-f10,selection_RGB_classifier=f10-f00,selection_morph_classifier=f11-f01,interaction=f11-f10-f01+f00))
        al.csv_write(summary/'factorial_contrasts.csv',contrasts)
    print('[COMPLETED]',summary,flush=True)

if __name__=='__main__': main()
