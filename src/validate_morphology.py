#!/usr/bin/env python3
import argparse,json
from pathlib import Path
import numpy as np
from al.data import read_manifest,verify_manifests
from morphology.cache import attach,digest
from morphology.features import NAMES
if __name__=='__main__':
    p=argparse.ArgumentParser(description='Check feature cache vs current manifests; inspect audit masks separately')
    p.add_argument('--data-root',default='datasets/rice'); p.add_argument('--cache',default='feature_cache/rice/morphology_v1.npz')
    a=p.parse_args(); root=Path(a.data_root).resolve(); m={s:read_manifest(root,s) for s in ('train','val','test')}; verify_manifests(*m.values()); result=attach(root,m,a.cache)
    with np.load(a.cache,allow_pickle=False) as f:
        for s in m:
            idx=f['splits']==s; print(f'{s}: {result[s].morphology.shape}; invalid/imputed={int((~f["valid"][idx]).sum())}')
        print('Constant / near-constant train features:',[n for n,std in zip(NAMES,np.nanstd(f['raw'][(f['splits']=='train')&f['valid']],axis=0)) if std<1e-8])
    print('PASS: schema, shape, finite descriptors and split/path alignment; sha256='+digest(a.cache))
    print('Visual mask quality still requires inspection: '+str(Path(a.cache).parent/(Path(a.cache).stem+'_audit')))
