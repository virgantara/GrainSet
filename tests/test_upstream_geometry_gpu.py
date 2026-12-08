"""Run real original geometry selectors on a tiny synthetic pool with CUDA.
Requires actual GPU FAISS for TypiClust and CUDA for UHerding; no test doubles.
Usage: python tests/test_upstream_geometry_gpu.py --method typiclust
       python tests/test_upstream_geometry_gpu.py --method uherding
"""
import argparse,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from al import upstream_geometry as g
p=argparse.ArgumentParser();p.add_argument('--method',choices=['typiclust','uherding'],required=True);a=p.parse_args()
rng=np.random.default_rng(123); n=160
# Four separated clusters, eight labeled points; small batch avoids large-batch exhaustion.
centers=np.eye(4,16)*6
z=(centers[np.arange(n)%4]+rng.normal(0,.1,(n,16))).astype(np.float32)
logits=rng.normal(size=(n,8)).astype(np.float32)
l=np.arange(8);u=np.arange(8,n)
method=g.TC if a.method=='typiclust' else g.UH
selected,diagnostics=g.query(method,z,logits,l,u,4,123,radius=.2 if method==g.UH else 0.)
assert len(selected)==4 and not set(selected)&set(l)
print('ORIGINAL GPU SELECTOR PASS:',method,selected.tolist(),diagnostics)
