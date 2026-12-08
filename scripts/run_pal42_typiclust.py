#!/usr/bin/env python3
"""Run TypiClust PAL from an existing shared 2% Random checkpoint."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',default=os.environ.get('OUTPUT'),required=not bool(os.environ.get('OUTPUT')))
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--max-budget',type=int,choices=[5,10,20,30,40],default=40)
    p.add_argument('--feature-space',choices=['classifier','morphology'],default='classifier')
    p.add_argument('--max-clusters',type=int,default=500)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--device',default='cuda')
    p.add_argument('--morph-cache',default=os.environ.get('MORPH_CACHE'))
    p.add_argument('--workers',type=int,default=0)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    out=Path(a.output).expanduser().resolve()
    warm=out/'single_2pct'/'random'/f'seed_{a.seed}'
    if a.max_clusters < 1 or a.threads < 1: p.error('Invalid clustering options')
    files=['result.json','selection.json','labeled_samples.csv']
    if a.feature_space=='classifier': files.append('best.pt')
    for filename in files:
        if not (warm/filename).is_file():
            p.error(f'Missing {warm/filename}; complete shared Random 2% warmup first')
    cfg=json.loads((warm/'result.json').read_text())['config']
    sel=json.loads((warm/'selection.json').read_text())
    if cfg.get('single_pct')!=2 or cfg.get('single_initial_pct')!=2 or sel.get('method')!='random' or int(sel['seed'])!=a.seed:
        p.error('Warmup configuration mismatch')
    common=[sys.executable,str(ROOT/'src/train_al.py'),'--output',str(out),'--seed',str(a.seed),'--method','typiclust_'+a.feature_space,'--device',a.device,'--workers',str(a.workers),'--typiclust-max-clusters',str(a.max_clusters),'--typiclust-threads',str(a.threads)]
    for k in ['data_root','backend','epochs','patience','batch_size','pool_batch_size','lr','weight_decay','image_size','candidate_multiplier','start_pct','max_pct','step_pct','single_initial_pct','bag_repetitions']:
        common+=['--'+k.replace('_','-'),str(cfg[k])]
    for k in ['bag_sizes','bag_rates']:
        common+=['--'+k.replace('_','-'),*map(str,cfg[k])]
    common+=['--pretrained' if cfg['pretrained'] else '--no-pretrained']
    if cfg['deterministic']: common+=['--deterministic']
    if cfg.get('single_eval_test'): common+=['--single-eval-test']
    if cfg.get('morphology'):
        m=cfg['morphology']
        if m.get('selection_protocol')!='independent': p.error('Requires independent morphology warmup')
        cache=Path(a.morph_cache or ROOT/'feature_cache/rice/morphology_v1.npz').expanduser().resolve()
        if not cache.is_file(): p.error(f'Missing morphology cache: {cache}')
        import hashlib
        h=hashlib.sha256()
        with cache.open('rb') as f:
            for b in iter(lambda:f.read(1<<20),b''): h.update(b)
        if h.hexdigest()!=m['cache_sha256']: p.error('Morphology cache does not match warmup')
        reference=Path(m['reference'])
        if not reference.exists(): p.error(f'Original baseline reference missing: {reference}')
        common+=['--morphology-cache',str(cache),'--baseline-reference',str(reference)]
    if a.feature_space=='morphology' and not cfg.get('morphology'): p.error('Raw morphology acquisition needs the morphology classifier output')
    print('Feature space:',a.feature_space,flush=True)
    print('Architecture:', 'ResNet50 + morphology' if cfg.get('morphology') else 'ResNet50',flush=True)
    print('Warmup:',warm,flush=True)
    parent=2
    import shlex
    for budget in [5,10,20,30,40]:
        if budget>a.max_budget: break
        cmd=common+['--single-pct',str(budget),'--continue-from-pct',str(parent)]
        print('[PAL42]',shlex.join(cmd),flush=True)
        if not a.dry_run: subprocess.run(cmd,cwd=ROOT,check=True)
        parent=budget
    if a.dry_run: print('Plan only; training and manifest validation not executed.')

if __name__=='__main__': main()
