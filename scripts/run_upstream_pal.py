#!/usr/bin/env python3
"""Run pinned author selectors with the existing GrainSet PAL protocol."""
import argparse,json,os,sys,subprocess,shlex,hashlib,importlib.util
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from al import tailor_upstream,upstream_geometry,oo4al_upstream

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True)
    p.add_argument('--architecture',choices=['rgb','morphology'],required=True)
    p.add_argument('--method',required=True,choices=sorted(upstream_geometry.METHODS|{tailor_upstream.METHOD,oo4al_upstream.METHOD}))
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--max-budget',type=int,choices=[5,10,20,30,40],default=40)
    p.add_argument('--device',default='cuda')
    p.add_argument('--morph-cache',default=os.environ.get('MORPH_CACHE'))
    p.add_argument('--workers',type=int,default=0)
    p.add_argument('--uherding-radius',type=float,default=0.)
    p.add_argument('--uherding-temperature',type=float,default=1.)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args(); out=Path(a.output).expanduser().resolve()
    warm=out/'single_2pct'/'random'/f'seed_{a.seed}'
    if a.method==oo4al_upstream.METHOD:
        source=oo4al_upstream.provenance()
        if a.device not in ('cuda','cuda:0'): p.error('Original OO4AL RMS requires CUDA:0')
    else:
        source=tailor_upstream.provenance() if a.method==tailor_upstream.METHOD else upstream_geometry.provenance(a.method)
    if a.method==upstream_geometry.TM and a.architecture!='morphology': p.error('Raw morphology requires morphology architecture/cache')
    if a.method==upstream_geometry.UH and a.device not in ('cuda','cuda:0'): p.error('Original UHerding is CUDA:0 only')
    if not a.dry_run:
        if a.method==oo4al_upstream.METHOD:
            try: oo4al_upstream.preflight()
            except (RuntimeError, OSError, subprocess.CalledProcessError) as exc: p.error(f'OO4AL preflight failed: {exc}')
        elif a.method==tailor_upstream.METHOD:
            for dep in ('wandb','submodlib','scipy','sklearn','tqdm'):
                if importlib.util.find_spec(dep) is None: p.error(f'Missing upstream dependency: {dep}')
        else:
            if a.method!=upstream_geometry.UH:
                try:
                    upstream_geometry.check_typiclust_runtime(a.method)
                except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
                    p.error(f'TypiClust GPU preflight failed: {exc}. Check TYPICLUST_PYTHON and its FAISS/NumPy environment.')
            else:
                import torch
                if not torch.cuda.is_available(): p.error('CUDA unavailable')
    for name in ('result.json','selection.json','labeled_samples.csv','best.pt'):
        if not (warm/name).is_file(): p.error(f'Missing shared warmup: {warm/name}')
    cfg=json.loads((warm/'result.json').read_text())['config']; sel=json.loads((warm/'selection.json').read_text())
    if cfg.get('single_pct')!=2 or cfg.get('single_initial_pct')!=2 or sel.get('method')!='random' or int(sel['seed'])!=a.seed: p.error('Warmup configuration mismatch')
    if bool(cfg.get('morphology')) != (a.architecture=='morphology'): p.error('Warmup architecture does not match --architecture')
    common=[sys.executable,str(ROOT/'src/train_al.py'),'--output',str(out),'--seed',str(a.seed),'--method',a.method,'--device',a.device,'--workers',str(a.workers)]
    for k in ('data_root','backend','epochs','patience','batch_size','pool_batch_size','lr','weight_decay','image_size','candidate_multiplier','start_pct','max_pct','step_pct','single_initial_pct','bag_repetitions'):
        common+=['--'+k.replace('_','-'),str(cfg[k])]
    for k in ('bag_sizes','bag_rates'): common+=['--'+k.replace('_','-'),*map(str,cfg[k])]
    common+=['--pretrained' if cfg['pretrained'] else '--no-pretrained']
    if cfg['deterministic']: common+=['--deterministic']
    if cfg.get('single_eval_test'): common+=['--single-eval-test']
    if cfg.get('morphology'):
        m=cfg['morphology']
        if m.get('selection_protocol')!='independent': p.error('Requires independent morphology warmup')
        cache=Path(a.morph_cache or ROOT/'feature_cache/rice/morphology_v1.npz').expanduser().resolve()
        if not cache.is_file(): p.error(f'Missing morphology cache: {cache}')
        h=hashlib.sha256()
        with cache.open('rb') as f:
            for b in iter(lambda:f.read(1<<20),b''): h.update(b)
        if h.hexdigest()!=m['cache_sha256']: p.error('Morphology cache does not match warmup')
        ref=Path(m['reference'])
        if not ref.exists(): p.error(f'Baseline reference missing: {ref}')
        common+=['--morphology-cache',str(cache),'--baseline-reference',str(ref)]
    if a.method==upstream_geometry.UH:
        common+=['--uherding-radius',str(a.uherding_radius),'--uherding-temperature',str(a.uherding_temperature)]
    print('Method:',a.method,'\nArchitecture:',a.architecture,'\nWarmup:',warm,'\nProvenance:',json.dumps(source),flush=True)
    parent=2
    for budget in (5,10,20,30,40):
        if budget>a.max_budget: break
        cmd=common+['--single-pct',str(budget),'--continue-from-pct',str(parent)]
        print('[UPSTREAM PAL]',shlex.join(cmd),flush=True)
        if not a.dry_run: subprocess.run(cmd,cwd=ROOT,check=True)
        parent=budget
    if a.dry_run: print('Plan only; no acquisition or training performed.')

if __name__=='__main__': main()
