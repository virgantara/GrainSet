#!/usr/bin/env python3
"""Regenerate native Margin/RMS trajectories from the audited Fixed-50 warmup."""
import argparse, csv, hashlib, json, os, shlex, shutil, subprocess, sys, tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/pal46/native_fixed50'
BUDGETS=(5,10,20,30,40)
METHODS=('margin','oo4al_upstream_rankedms')
ARCHS=('rgb','morphology')
FILES=('result.json','selection.json','labeled_samples.csv','best.pt','history.csv','val_predictions.npz','val_metrics.json','val_confusion.csv')
KEYS=('data_root','backend','pretrained','epochs','batch_size','pool_batch_size','lr','weight_decay','image_size','candidate_multiplier','deterministic','start_pct','max_pct','step_pct','bag_repetitions','bag_sizes','bag_rates','single_initial_pct','single_eval_test')
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def read(p): return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()
def write(p,d):
    p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(d,indent=2)); tmp.replace(p)
def stage(root,b,m): return root/f'single_{b}pct'/m/'seed_42'
def inspect(arch):
    source=ROOT/'runs/pal46/warmup/fixed50'/arch/'seed_42'
    oldroot=ROOT/'runs'/('active_learning' if arch=='rgb' else 'morphology_active_learning')
    old=stage(oldroot,2,'random'); r=read(source/'result.json'); s=read(source/'selection.json'); c=r['config']; oc=read(old/'result.json')['config']; osel=read(old/'selection.json')
    require(c==s['config'] and c['pal46_mode']=='warmup' and c['patience']==50 and c['epochs']==50 and c['single_pct']==2 and c['continue_from_pct'] is None and c['single_eval_test'] is False,'Invalid Fixed-50 config')
    require(all(c[k]==oc[k] for k in KEYS) and oc['patience']==10,'Historical protocol mismatch')
    ids=s['labeled_indices']; require(s['seed']==42 and s['method']=='random' and s['acquisition_executed'] is False and not s['queried_indices'] and ids==s['initial_indices']==osel['labeled_indices'] and len(ids)==len(set(ids))==495,'Initial IDs mismatch')
    require(bool(c.get('morphology'))==(arch=='morphology'),'Architecture mismatch')
    for f,h in c['source_code_sha256'].items(): require(sha(ROOT/f)==h,f'Changed audited source: {f}')
    if arch=='morphology':
        m=c['morphology']; require(m['selection_protocol']=='warmup_audit' and dict(m,selection_protocol='independent')==oc['morphology'],'Morphology protocol mismatch')
        cache=ROOT/'feature_cache/rice/morphology_v1.npz'; require(sha(cache)==m['cache_sha256'],'Morph cache mismatch'); require(Path(m['reference']).exists(),'Missing baseline reference')
    with (source/'labeled_samples.csv').open() as f: rows=list(csv.DictReader(f))
    with (old/'labeled_samples.csv').open() as f: oldrows=list(csv.DictReader(f))
    require(rows==oldrows and [int(x['index']) for x in rows]==ids,'Warmup CSV mismatch')
    hashes={f:sha(source/f) for f in FILES}
    return source, oldroot, c, ids, hashes

def prepare(arch,info,dry):
    source,oldroot,c,ids,hashes=info; root=OUT/arch; dest=stage(root,2,'random')
    manifest=dict(profile='pal46_wc_fixed50_warmup_only',seed=42,architecture=arch,warmup_source=str(source),warmup_files_sha256=hashes,original_train_sha256=sha(ROOT/'src/train_al.py'),wc_entrypoint_sha256=sha(ROOT/'src/train_al_pal46wc.py'),runner_sha256=sha(Path(__file__).resolve()),target_patience=10,target_epochs=50,dependency_sha256={f:sha(ROOT/f) for f in ('src/al/acquisition.py','src/al/oo4al_upstream.py','scripts/oo4al_upstream_worker.py','scripts/oo4al_upstream_lock.json')})
    mp=root/'wc_provenance.json'
    if root.exists():
        require(mp.is_file() and read(mp)==manifest,'Existing WC output provenance differs; do not mix runs')
        require(all(sha(dest/f)==h for f,h in hashes.items()),'Staged warmup changed')
    elif not dry:
        OUT.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            temp=Path(tmp)/arch; target=stage(temp,2,'random'); target.mkdir(parents=True)
            for f,h in hashes.items():
                shutil.copy2(source/f,target/f); require(sha(target/f)==h,f'Copy failed: {f}')
            write(temp/'wc_provenance.json',manifest); temp.rename(root)
    print('[PASS] Fixed-50 warmup',arch, 'best.pt SHA256',hashes['best.pt'],flush=True)
    return root

def command(arch,root,c,m,b,parent):
    cmd=[sys.executable,str(ROOT/'src/train_al_pal46wc.py'),'--output',str(root),'--method',m,'--seed','42','--device','cuda','--workers','0','--single-pct',str(b),'--continue-from-pct',str(parent),'--patience','10']
    for k in KEYS:
        if k in ('pretrained','deterministic','single_eval_test','bag_sizes','bag_rates'): continue
        cmd+=['--'+k.replace('_','-'),str(c[k])]
    for k in ('bag_sizes','bag_rates'): cmd+=['--'+k.replace('_','-'),*map(str,c[k])]
    cmd+=['--pretrained' if c['pretrained'] else '--no-pretrained']
    if c['deterministic']: cmd+=['--deterministic']
    if arch=='morphology': cmd+=['--morphology-cache',str(ROOT/'feature_cache/rice/morphology_v1.npz'),'--baseline-reference',c['morphology']['reference']]
    return cmd

def validate_stage(path,parent,b,m):
    r=read(path/'result.json'); s=read(path/'selection.json'); ps=read(parent/'selection.json'); cfg=r['config']; ids=s['labeled_indices']; q=s['queried_indices']
    require(cfg==s['config'] and cfg['patience']==10 and cfg['epochs']==50 and cfg['single_pct']==b and not cfg['single_eval_test'] and s['method']==m and s['seed']==42 and s['continued_from_pct']==ps['config']['single_pct'] and s['previous_labeled_count']==len(ps['labeled_indices']) and ids==ps['labeled_indices']+q and len(ids)==len(set(ids))==round(24767*b/100),'Invalid WC lineage/config')
    require(all((path/f).is_file() for f in FILES),'Incomplete WC result')
    return r,s

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--max-budget',type=int,choices=BUDGETS,default=5); p.add_argument('--dry-run',action='store_true'); a=p.parse_args()
    infos={arch:inspect(arch) for arch in ARCHS}; require(infos['rgb'][3]==infos['morphology'][3],'Cross-architecture warmup IDs differ')
    roots={arch:prepare(arch,infos[arch],a.dry_run) for arch in ARCHS}
    if not a.dry_run: subprocess.run([sys.executable,str(ROOT/'scripts/oo4al_upstream_worker.py'),'--preflight'],cwd=ROOT,check=True)
    rows=[]
    for b in BUDGETS:
        if b>a.max_budget: break
        parent_pct=2 if b==5 else BUDGETS[BUDGETS.index(b)-1]
        for m in METHODS:
            for arch in ARCHS:
                root=roots[arch]; _,oldroot,c,_,_=infos[arch]; path=stage(root,b,m); parent=stage(root,parent_pct,'random' if b==5 else m)
                cmd=command(arch,root,c,m,b,parent_pct); print('[WC]',shlex.join(cmd),flush=True)
                if a.dry_run:
                    subprocess.run(cmd+['--dry-run'],cwd=ROOT,check=True)
                    continue
                bind=dict(parent_result_sha256=sha(parent/'result.json'),parent_selection_sha256=sha(parent/'selection.json'),parent_checkpoint_sha256=sha(parent/'best.pt'),command=cmd)
                bp=path/'wc_parent.json'
                if bp.exists(): require(read(bp)==bind,'Parent or command changed; refuse resume')
                else:
                    require(not path.exists() or not any(path.iterdir()),'Unbound target artifacts'); write(bp,bind)
                if not (path/'result.json').exists(): subprocess.run(cmd,cwd=ROOT,check=True)
                else: print('[SKIP] completed',path,flush=True)
                r,s=validate_stage(path,parent,b,m); old=stage(oldroot,b,m); historical=read(old/'result.json'); expected=dict(historical['config'],continue_from_pct=parent_pct); require(r['config']==expected,'WC target training settings differ from historical reference'); hr=historical['metrics']; hs=read(old/'selection.json'); nr=r['metrics']; q=set(s['queried_indices']); hq=set(hs['queried_indices']); ids=set(s['labeled_indices']); hi=set(hs['labeled_indices'])
                row=dict(architecture=arch,method=m,budget=b,query_jaccard=len(q&hq)/len(q|hq),cumulative_jaccard=len(ids&hi)/len(ids|hi),new_query_count=len(q),historical_query_count=len(hq))
                for k in ('val_macro_f1','val_top1','val_impurity_mae_pp_soft'):
                    row.update({f'historical_{k}':hr[k],f'wc_{k}':nr[k],f'delta_{k}':nr[k]-hr[k]})
                rows.append(row)
                with (OUT/'native_comparison.csv').open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('[PLAN ONLY]' if a.dry_run else '[COMPLETED] PAL46-WC',len(rows) if not a.dry_run else 4*sum(b<=a.max_budget for b in BUDGETS),flush=True)
if __name__=='__main__': main()
