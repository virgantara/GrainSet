"""UHerding margin-coverage objective, independently implemented for GrainSet.

Reference: Bae, Sutherland, Oliveira, ICLR 2025, github.com/BorealisAI/uherding.
Uses the round classifier's features, all unlabeled candidates, and lazy exact
marginal maximization. No pool labels or evaluation images are used.
"""
from __future__ import annotations
import math
import time
import numpy as np
import torch


@torch.no_grad()
def query(prob, pool_features, labeled_features, count, *, device='cpu',
          radius=0.0, temperature=1.0, block=256, lazy_batch=32):
    """Return local pool rows and diagnostics; radius=0 selects adaptive radius.

    Dense float32 kernel: O(N^2) storage; blockwise construction and lazy
    greedy avoid allocating an N x N gain matrix at every acquisition step.
    """
    start = time.perf_counter()
    p = torch.as_tensor(prob, dtype=torch.float32, device=device)
    x = torch.as_tensor(pool_features, dtype=torch.float32, device=device)
    l = torch.as_tensor(labeled_features, dtype=torch.float32, device=device)
    n = len(x)
    if x.ndim != 2 or l.ndim != 2 or l.shape[1] != x.shape[1] or p.ndim != 2 or len(p)!=n or p.shape[1]<2:
        raise ValueError('Incompatible feature/probability dimensions')
    if not 0 < count <= n or block < 1 or lazy_batch < 1 or not math.isfinite(radius) or radius < 0 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Invalid budget or UHerding configuration')
    for v in (p,x,l):
        if not torch.isfinite(v).all(): raise ValueError('Non-finite inputs')
    if (p<0).any() or not torch.allclose(p.sum(1),torch.ones(n,device=device),atol=1e-4):
        raise ValueError('Invalid probabilities')
    if (x.norm(dim=1)<=1e-12).any() or (l.norm(dim=1)<=1e-12).any():
        raise ValueError('Zero-norm embeddings cannot be normalized')
    x = torch.nn.functional.normalize(x,dim=1)
    l = torch.nn.functional.normalize(l,dim=1)
    if temperature != 1:
        p = (p.clamp_min(1e-30).log()/temperature).softmax(1)
    top = p.topk(2,dim=1).values
    u = (1-top[:,0]+top[:,1]).clamp(0,1)
    def dist2(a,b):
        # Unit vectors: squared L2 distance; use FP32, no AMP.
        return (2-2*(a@b.T)).clamp_min_(0)
    adaptive = radius == 0
    if adaptive:
        closest = float('inf')
        for i in range(0,len(l),block):
            d=dist2(l[i:i+block],l)
            r=torch.arange(len(d),device=device)
            d[r,r+i]=float('inf')
            # Ignore exact duplicates / numerical zeros (float32).
            d.masked_fill_(d<=1e-12,float('inf'))
            closest=min(closest,float(d.min()))
        if not math.isfinite(closest):
            raise ValueError('Adaptive radius undefined; set --uherding-radius explicitly')
        radius=math.sqrt(closest)
    h2=radius**2
    coverage=torch.zeros(n,device=device)
    for i in range(0,len(l),block):
        k=(-dist2(l[i:i+block],x)/h2).exp_()
        coverage=torch.maximum(coverage,k.amax(0))
    # Avoid CUDA OOM on smaller cards; full matrix required by this variant.
    matrix_bytes=4*n*n
    if str(device).startswith('cuda'):
        free,_=torch.cuda.mem_get_info(torch.device(device))
        if matrix_bytes + 4*max(block,lazy_batch)*n*4 + 256*1024**2 > free:
            raise MemoryError(f'Insufficient free GPU memory for UHerding kernel ({matrix_bytes/2**30:.2f} GiB); use --uherding-device cpu or a GPU with more free memory')
    K=torch.empty((n,n),dtype=torch.float32,device=device)
    bounds=torch.empty(n,device=device)
    for i in range(0,n,block):
        k=(-dist2(x[i:i+block],x)/h2).exp_()
        r=torch.arange(len(k),device=device)
        k[r,r+i]=1.
        K[i:i+block]=k
        bounds[i:i+block]=((k-coverage).clamp_min_(0)*u).sum(1)
    selected=[]; evals=n
    for t in range(count):
        # Submodularity makes previous gains upper bounds after adding samples.
        while True:
            ids=bounds.topk(min(lazy_batch,n-len(selected))).indices
            gain=((K[ids]-coverage).clamp_min_(0)*u).sum(1)
            bounds[ids]=gain
            evals+=len(ids)
            j=int(gain.argmax()); candidate=int(ids[j])
            if float(gain[j])>=float(bounds.max()): break
        selected.append(candidate)
        bounds[candidate]=-torch.inf
        coverage=torch.maximum(coverage,K[candidate])
        if (t+1)%100==0 or t+1==count:
            print(f'[UHerding] {t+1}/{count} selected; elapsed={time.perf_counter()-start:.1f}s',flush=True)
    return np.asarray(selected,dtype=np.int64), dict(
        algorithm='uherding_margin_classifier_v1', radius=radius,
        adaptive_radius=adaptive, temperature=temperature, candidates=n,
        labeled=len(l), queried=count, device=str(device),
        kernel_bytes=matrix_bytes, marginal_evaluations=evals,
        weighted_coverage=float((coverage*u).sum()),
        acquisition_seconds=time.perf_counter()-start)
