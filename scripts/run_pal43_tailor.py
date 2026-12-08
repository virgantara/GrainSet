#!/usr/bin/env python3
"""Run TAILOR PAL from an existing shared 2% Random checkpoint."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True)
    p.add_argument('--architecture',choices=['rgb','morphology'],required=True,help='Explicit guard against wrong output directory')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--max-budget',type=int,choices=[5,10,20,30,40],default=40)
    p.add_argument('--method',choices=['tailor_upstream_div','tailor_div','tailor_random_meta'],default='tailor_upstream_div')
    p.add_argument('--gamma',type=float,default=0.9)
    p.add_argument('--device',default='cuda')
    p.add_argument('--morph-cache',default=os.environ.get('MORPH_CACHE'))
    p.add_argument('--workers',type=int,default=0)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    out=Path(a.output).expanduser().resolve()
    warm=out/'single_2pct'/'random'/f'seed_{a.seed}'
    if a.method == 'tailor_upstream_div':
        sys.path.insert(0,str(ROOT/'src'))
        from al.tailor_upstream import provenance
        print('Upstream provenance:',json.dumps(provenance()),flush=True)
        if a.gamma != .9: p.error('Original TAILOR discount is fixed to 0.9')
        if not a.dry_run:
            import importlib.util
            for dep in ('wandb','submodlib','scipy','sklearn','tqdm'):
                if importlib.util.find_spec(dep) is None: p.error(f'Missing upstream dependency: {dep}; install original TAILOR requirements')
    if not 0 < a.gamma <= 1: p.error('gamma must be in (0,1]')
    files=['result.json','selection.json','labeled_samples.csv','best.pt']
    for filename in files:
        if not (warm/filename).is_file():
            p.error(f'Missing {warm/filename}; complete shared Random 2% warmup first')
    cfg=json.loads((warm/'result.json').read_text())['config']
    sel=json.loads((warm/'selection.json').read_text())
    if cfg.get('single_pct')!=2 or cfg.get('single_initial_pct')!=2 or sel.get('method')!='random' or int(sel['seed'])!=a.seed:
        p.error('Warmup configuration mismatch')
    if bool(cfg.get('morphology')) != (a.architecture=='morphology'): p.error('Warmup architecture does not match --architecture')
    common=[sys.executable,str(ROOT/'src/train_al.py'),'--output',str(out),'--seed',str(a.seed),'--method',a.method,'--device',a.device,'--workers',str(a.workers),'--tailor-gamma',str(a.gamma)]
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
    if a.method != 'tailor_upstream_div': print('WARNING: legacy GrainSet adaptation; not author-code TAILOR',flush=True)
    print('Method:',a.method,flush=True)
    print('Architecture:', 'ResNet50 + morphology' if cfg.get('morphology') else 'ResNet50',flush=True)
    print('Warmup:',warm,flush=True)
    parent=2
    import shlex
    for budget in [5,10,20,30,40]:
        if budget>a.max_budget: break
        cmd=common+['--single-pct',str(budget),'--continue-from-pct',str(parent)]
        print('[PAL43]',shlex.join(cmd),flush=True)
        if not a.dry_run: subprocess.run(cmd,cwd=ROOT,check=True)
        parent=budget
    if a.dry_run: print('Plan only; training and manifest validation not executed.')

if __name__=='__main__': main()
