#!/usr/bin/env python3
"""Paired-seed native author-selector baselines, with audited Fixed-50 warmup.
This stages baselines only. It is not a final MQAL comparison until the proposed
policy is locked and executed on the same seeds and budget grid.
"""
from __future__ import annotations
import argparse, csv, fcntl, importlib.util, json, shutil, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import run_pal46_wc as wc
import run_pal48a as a
from al import upstream_geometry as g, tailor_upstream as t, oo4al_upstream as o
ROOT=a.ROOT
METHODS=('random','margin',g.UH,g.TC,t.METHOD,o.METHOD)
BUDGETS=(5,10,20,30,40)
require,read,sha=wc.require,wc.read,wc.sha


def stage(root,b,m,seed):return root/f'single_{b}pct'/m/f'seed_{seed}'


def warm_info(source,seed,architecture,proto,ref,cfgref):
    path=source/architecture/f'seed_{seed}'; r=read(path/'result.json'); s=read(path/'selection.json'); c=r['config']
    require(c==s['config'] and c['pal46_mode']=='warmup' and c['epochs']==50 and c['patience']==50 and c['single_pct']==2 and c['continue_from_pct'] is None and not c['single_eval_test'],'Wrong warmup protocol')
    require(all(c[k]==proto[k] for k in wc.KEYS),'Warmup training settings differ from PAL48-A')
    initial=a.base.initial_ids(24767,seed)
    require(s['seed']==seed and s['method']=='random' and s['acquisition_executed'] is False and s['labeled_indices']==s['initial_indices']==initial and not s['queried_indices'],'Wrong warmup initial IDs')
    require(bool(c.get('morphology'))==(architecture=='morphology'),'Wrong warmup architecture')
    for f,h in c['source_code_sha256'].items(): a.cr.verify_hash(ROOT/f,h)
    with (path/'labeled_samples.csv').open(newline='') as f: require([int(x['index']) for x in csv.DictReader(f)]==initial,'Warmup CSV mismatch')
    hashes={f:sha(path/f) for f in wc.FILES}
    new=json.loads(json.dumps(c))
    if architecture=='morphology':
        require(c['morphology']['selection_protocol']=='warmup_audit' and c['morphology']['cache_sha256']==cfgref['morphology_cache_sha256']==sha(ROOT/'feature_cache/rice/morphology_v1.npz'),'Wrong morphology cache or warmup')
        # New paired RGB baseline root; only staged metadata changes, never weights/IDs.
        new['morphology']['reference']=str(ref.resolve())
    manifest=dict(source=str(path),source_sha256=hashes,staged_config=new,metadata_change='reference path only' if architecture=='morphology' else 'none',seed=seed,architecture=architecture)
    return path,new,s,r,manifest


def prepare(root,seed,info,dry):
    src,c,s,r,manifest=info; dest=stage(root,2,'random',seed)
    exp_s=dict(s,config=c); exp_r=dict(r,config=c)
    if dest.exists():
        require(read(dest/'pal50_warmup.json')==manifest and read(dest/'selection.json')==exp_s and read(dest/'result.json')==exp_r,'Staged warmup provenance mismatch')
        for f,h in manifest['source_sha256'].items():
            if f not in ('selection.json','result.json') or manifest['metadata_change']=='none':a.cr.verify_hash(dest/f,h)
    elif not dry:
        dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            p=Path(tmp)/'stage'; p.mkdir()
            for f,h in manifest['source_sha256'].items():shutil.copy2(src/f,p/f);a.cr.verify_hash(p/f,h)
            if manifest['metadata_change']!='none':wc.write(p/'selection.json',exp_s);wc.write(p/'result.json',exp_r)
            wc.write(p/'pal50_warmup.json',manifest);p.rename(dest)
    return dest


def command(arch,root,c,m,b,parent,seed):
    cmd=wc.command(arch,root,c,m,b,parent);cmd[1]=str(ROOT/'src/train_al_pal50.py');cmd[cmd.index('--seed')+1]=str(seed)
    return cmd


def validate_stage(path,parent,b,method,seed,proto):
    r=read(path/'result.json'); s=read(path/'selection.json'); p=read(parent/'selection.json'); c=r['config']; ids=s['labeled_indices']; q=s['queried_indices']
    require(c==s['config'] and all(c[k]==proto[k] for k in wc.KEYS) and c['patience']==10 and c['single_pct']==b and not c['single_eval_test'],'Stage config mismatch')
    require(s['method']==method and s['seed']==seed and s['continued_from_pct']==p['config']['single_pct'] and s['previous_labeled_count']==len(p['labeled_indices']) and ids==p['labeled_indices']+q and len(ids)==len(set(ids))==round(24767*b/100),'Invalid native selection lineage')
    require(s['initial_indices']==a.base.initial_ids(24767,seed),'Initial IDs mismatch')
    require(all((path/f).is_file() for f in wc.FILES),'Incomplete stage')
    with (path/'labeled_samples.csv').open(newline='') as f:require([int(x['index']) for x in csv.DictReader(f)]==ids,'Stage CSV mismatch')
    return r


def preflight(methods):
    provenance={}
    for m in methods:
        if m in g.METHODS:provenance[m]=g.provenance(m)
        elif m==t.METHOD:provenance[m]=t.provenance()
        elif m==o.METHOD:provenance[m]=o.provenance()
    if g.TC in methods:g.check_typiclust_runtime(g.TC)
    if o.METHOD in methods:o.preflight()
    if t.METHOD in methods:
        for dep in ('wandb','submodlib','scipy','sklearn','tqdm'):
            require(importlib.util.find_spec(dep) is not None,f'Missing TAILOR dependency: {dep}')
    return provenance


def summaries(root,proto):
    rows=[]
    for p in sorted(root.glob('single_*pct/*/seed_*/result.json')):
        r=read(p);c=r['config'];m=r['metrics'];b=c['single_pct']; method=read(p.parent/'selection.json')['method'];seed=read(p.parent/'selection.json')['seed']
        if b==2:continue
        parent_b=2 if b==5 else BUDGETS[BUDGETS.index(b)-1]
        parent=stage(root,parent_b,'random' if b==5 else method,seed)
        validate_stage(p.parent,parent,b,method,seed,proto)
        proof=read(p.parent/'pal50_stage.json'); require(all(sha(parent/f)==h for f,h in proof['parent_sha256'].items()),'Parent bytes changed')
        for f,h in read(p.parent/'pal50_artifacts.json').items():a.cr.verify_hash(p.parent/f,h)
        # Calibration metrics use the same PAL48A function on saved probabilities.
        with np.load(p.parent/'val_predictions.npz',allow_pickle=False) as z:cal=a.calibration(z['y_true'],z['probabilities'])
        rows.append(dict(m,**{'val_'+k:v for k,v in cal.items()},architecture=root.name,result_path=str(p.parent)))
    a.cr.csv_atomic(root/'summary.csv',rows)
    curves=[]
    for seed,method in sorted({(r['seed'],r['method']) for r in rows}):
        rs={r['label_pct']:r for r in rows if r['seed']==seed and r['method']==method}
        for end in (10,40):
            bs=[b for b in BUDGETS if b<=end]
            if not all(b in rs for b in bs):continue
            weights=np.diff(bs)/(bs[-1]-bs[0]); row=dict(seed=seed,method=method,architecture=root.name,interval=f'5-{end}')
            for k in a.cr.METRICS:
                x=np.array([rs[b][k] for b in bs]); row['nAULC_'+k]=float(np.sum(weights*(x[:-1]+x[1:])/2))
            curves.append(row)
    a.cr.csv_atomic(root/'integrated.csv',curves)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--architecture',choices=['rgb','morphology'],default='rgb');p.add_argument('--seeds',type=int,nargs='+',default=[43,44,45,46,47]);p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS));p.add_argument('--max-budget',type=int,choices=BUDGETS,default=10);p.add_argument('--warmup-root',type=Path,default=ROOT/'runs/pal50/warmup_audit/warmup/fixed50');p.add_argument('--dry-run',action='store_true');p.add_argument('--allow-typiclust-failure',action='store_true',help='Record subprocess failure and stop that trajectory only; do not impute or use a fallback.')
    args=p.parse_args();require(len(set(args.seeds))==len(args.seeds) and len(set(args.methods))==len(args.methods),'Duplicate seed/method');require(all(0<=s<2**31-1000000 for s in args.seeds),'Invalid seed')
    proto,cfg=a.get_protocol(ROOT/'runs/pal47/rgb_margin'); proto=dict(proto,data_root=cfg['data_root']); base=ROOT/'runs/pal50/baselines'; root=base/args.architecture; ref=base/'rgb'
    # Verify that the isolated entrypoint differs only in the output guard.
    expected=(ROOT/'src/train_al_pal46wc.py').read_text().replace("ROOT/'runs/pal46/native_fixed50'","ROOT/'runs/pal50/baselines'").replace('PAL46-WC isolated output and 50/10 target protocol required','PAL50 isolated output and 50/10 target protocol required')
    require((ROOT/'src/train_al_pal50.py').read_text()==expected,'PAL50 entrypoint changed beyond output guard')
    # Verify the actual historical implementation, not merely algorithm names.
    provenance=preflight(args.methods); require(a.torch.cuda.is_available(),'CUDA unavailable')
    manifests={s:a.al.read_manifest(cfg['data_root'],s) for s in ('train','val','test')};a.al.verify_manifests(*manifests.values(),check_files=not args.dry_run)
    require([len(manifests[s]) for s in ('train','val','test')]==[24767,3095,3100],'Unexpected manifests')
    infos={seed:warm_info(args.warmup_root,seed,args.architecture,proto,ref,cfg) for seed in args.seeds}
    bs=[b for b in BUDGETS if b<=args.max_budget]
    if args.architecture=='morphology':
        # The existing morphology code requires an already completed paired RGB reference stage.
        for seed in args.seeds:
            for b in bs:
                for m in {'margin' if m in (g.UH,g.TC,t.METHOD,o.METHOD) else m for m in args.methods}:
                    require((stage(ref,b,m,seed)/'result.json').is_file(),f'Run RGB reference first: {m}, seed {seed}, {b}%')
    print(f'[PLAN] {args.architecture}: {len(args.seeds)} seeds x {len(args.methods)} methods x {len(bs)} budgets = {len(args.seeds)*len(args.methods)*len(bs)} target stages; valid completed stages reused',flush=True)
    print('[PROVENANCE]',json.dumps(provenance),flush=True)
    if args.dry_run:
        for seed,info in infos.items():prepare(root,seed,info,True)
        for seed in args.seeds:
            for m in args.methods:
                for b,parent in zip(bs,[2]+bs[:-1]):print('[COMMAND]',*command(args.architecture,root,infos[seed][1],m,b,parent,seed),flush=True)
        return
    root.mkdir(parents=True,exist_ok=True)
    with (root/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for seed in args.seeds:
            prepare(root,seed,infos[seed],False)
            for m in args.methods:
                for b,parent_b in zip(bs,[2]+bs[:-1]):
                    parent=stage(root,parent_b,'random' if parent_b==2 else m,seed); path=stage(root,b,m,seed);cmd=command(args.architecture,root,infos[seed][1],m,b,parent_b,seed)
                    binding=dict(parent_sha256={f:sha(parent/f) for f in wc.FILES},command=cmd,runner_sha256=sha(Path(__file__)),entrypoint_sha256=sha(ROOT/'src/train_al_pal50.py'),upstream_provenance=provenance.get(m))
                    bf=path/'pal50_stage.json'
                    if bf.exists():require(read(bf)==binding,'Stage parent/command changed')
                    else:require(not path.exists() or not any(path.iterdir()),'Unbound existing output');wc.write(bf,binding)
                    print('[PAL50]',*cmd,flush=True)
                    try:
                        if not (path/'result.json').exists():subprocess.run(cmd,cwd=ROOT,check=True)
                        r=validate_stage(path,parent,b,m,seed,proto)
                        af=path/'pal50_artifacts.json'; hashes={f:sha(path/f) for f in wc.FILES}
                        if af.exists():require(read(af)==hashes,'Completed artifact changed')
                        else:wc.write(af,hashes)
                        if (path/'pal50_failure.json').exists():(path/'pal50_failure.json').unlink()
                    except subprocess.CalledProcessError as exc:
                        wc.write(path/'pal50_failure.json',dict(method=m,seed=seed,budget=b,returncode=exc.returncode,status='incomplete_subprocess_failure',command=cmd))
                        if m!=g.TC or not args.allow_typiclust_failure:raise
                        print('[INCOMPLETE TypiClust]',seed,b,'No fallback; inspect log before attributing cause',flush=True);break
                    summaries(root,proto)
        summaries(root,proto)
    print('[DONE] Review incomplete stages; only complete curves enter integrated.csv',root,flush=True)
if __name__=='__main__':main()
