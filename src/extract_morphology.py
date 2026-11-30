#!/usr/bin/env python3
import argparse
from pathlib import Path
from al.data import read_manifest,verify_manifests
from morphology.cache import build

if __name__=='__main__':
    p=argparse.ArgumentParser(description='Offline image-only morphology extraction')
    p.add_argument('--data-root',default='datasets/rice'); p.add_argument('--output',default='feature_cache/rice/morphology_v1.npz')
    p.add_argument('--allow-invalid',action='store_true',help='Explicit opt-in: mean-impute failed descriptors after reviewing audit')
    a=p.parse_args(); root=Path(a.data_root).resolve()
    m={s:read_manifest(root,s) for s in ('train','val','test')}; verify_manifests(*m.values())
    build(root,m,a.output,a.allow_invalid)
