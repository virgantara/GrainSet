#!/usr/bin/env python3
"""Run actual author code in an isolated process, no selector fallback."""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
UPSTREAM=(ROOT/'external'/'TAILOR').resolve()
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(UPSTREAM))
from al.tailor_upstream import provenance, PORTFOLIO


def run(inp,out):
    provenance()
    try:
        import wandb
        from strategy.strategies import get_strategies
        from strategy.meta.thompson_meta import ThompsonMetaProcedure
    except ImportError as e:
        raise RuntimeError('Original TAILOR dependencies missing. Install wandb and submodlib (upstream requirements); no local selector fallback.') from e
    actual=Path(sys.modules[ThompsonMetaProcedure.__module__].__file__).resolve()
    for name,module in tuple(sys.modules.items()):
        if name=='strategy' or name.startswith('strategy.'):
            path=getattr(module,'__file__',None)
            if path and not Path(path).resolve().is_relative_to(UPSTREAM):
                raise RuntimeError(f'Upstream strategy module shadowed: {name}: {path}')
    if actual != UPSTREAM/'strategy/meta/thompson_meta.py':
        raise RuntimeError(f'Unexpected selector import: {actual}')
    with np.load(inp,allow_pickle=False) as r:
        p,z,y,l,s=(r[k] for k in ('probabilities','embeddings','labels','labeled','stats'))
        count=int(r['count']); seed=int(r['seed'])
    np.random.seed(seed % (2**32))
    onehot=np.eye(8,dtype=np.float64)[y]
    trainer=SimpleNamespace(n_class=8,multi_label_flag=False,metric=None)
    sample, selector=get_strategies('thompson_div',list(PORTFOLIO))
    if type(selector) is not ThompsonMetaProcedure: raise RuntimeError('Wrong upstream strategy')
    selector.stats=s.copy()
    capture={}
    original_log=selector.log
    def capture_log(algs,num_algs,sub_ps):
        capture['actions']=np.asarray(algs,dtype=np.int64)
        capture['arms']=np.asarray([str(x) for x in sub_ps])
        original_log(algs,num_algs,sub_ps)
    # Observe the upstream logging hook only. The actual sample/get_v and all
    # subprocedure selection/update methods are left untouched.
    selector.log=capture_log
    weights=selector.get_v(onehot,l,trainer.metric)
    print(f'[UPSTREAM TAILOR] executing {actual}',flush=True)
    wandb.init(mode='disabled')
    try:
        selected=sample(trainer,None,z,p,onehot,l,range(len(y)),count)
    finally:
        wandb.finish()
    np.savez(out,selected=selected,actions=capture['actions'],arms=capture['arms'],weights=weights,stats=selector.stats)

if __name__=='__main__':
    run(sys.argv[1],sys.argv[2])
