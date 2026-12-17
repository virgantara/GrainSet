"""Label-free PAL51 quota selection and readiness utilities (NumPy only)."""
from __future__ import annotations
import math
import numpy as np

QUOTAS = (0., .10, .25)
MIN_GAIN = .05
RETAIN = .90
GATE_THRESHOLD_PP = 1.0
DECAY = {10:.25, 20:.10, 30:.05, 40:0.}

def quota_count(k, rho):
    if not 0 <= rho < 1 or k < 1:
        raise ValueError("invalid quota or batch")
    return k - math.floor((1-rho)*k)

def variance(precision, gradients):
    v = float(np.mean(np.einsum('ij,ij->i', gradients,
                                np.linalg.solve(precision, gradients.T).T)))
    if not np.isfinite(v) or v < -1e-12:
        raise ValueError("invalid proxy variance")
    return max(0., v)

def information_update(p, z, q, mask):
    z, q = z[mask], q[mask]
    return p + (z.T * (q*(1-q))) @ z

def choose_quota(variances, min_gain=MIN_GAIN, retain=RETAIN):
    """Additional estimated reduction vs an equal-size all-RMS query."""
    if 0. not in variances or not all(np.isfinite(v) and v>=0 for v in variances.values()):
        raise ValueError("invalid candidate variances")
    v0 = variances[0.]
    gains = {rho: (v0-v)/max(v0, 1e-15) for rho,v in variances.items()}
    best = max(gains.values())
    if best < min_gain:
        return 0., gains, "below_minimum_gain"
    chosen = min(rho for rho,gain in gains.items() if gain >= retain*best-1e-12)
    return chosen, gains, "smallest_retaining_gain"

def candidate_plan(pool, rms_order, z, q, zl, ql, g, k, params, quant_select, precision,
                   quotas=QUOTAS):
    """Use one common RMS ranking and the unchanged PAL48B Fisher block selector.
    No unlabeled true labels enter this API. q=0 has exactly k RMS samples.
    """
    pool = np.asarray(pool, dtype=np.int64)
    rms_order = np.asarray(rms_order, dtype=np.int64)
    if len(rms_order)!=k or len(set(rms_order.tolist()))!=k or not np.isin(rms_order,pool).all():
        raise ValueError("invalid RMS ranking")
    p0 = precision(zl, ql, params['ridge'])
    plans = {}
    for rho in quotas:
        nq = quota_count(k,rho); c=rms_order[:k-nq]
        if nq:
            qi, scores, first = quant_select(pool,z,q,zl,ql,g,c,nq,'fisher',params)
        else:
            qi=np.empty(0,dtype=np.int64);scores=np.empty(0);first=np.zeros(len(pool))
        ids=np.concatenate((c,qi))
        if len(ids)!=k or len(np.unique(ids))!=k or not np.isin(ids,pool).all():
            raise ValueError("invalid candidate allocation")
        pc=information_update(p0,z,q,np.isin(pool,c))
        pq=information_update(pc,z,q,np.isin(pool,qi))
        plans[rho] = dict(classification=c, quantification=qi, scores=scores,
                          first=first, variance=variance(pq,g),
                          variance_after_classification=variance(pc,g))
    return plans,variance(p0,g)

def labeled_split(ids, revealed_labels, seed, fraction=.20):
    """Stratified inner holdout from CURRENT labeled pool only, no external val labels."""
    ids=np.asarray(ids,dtype=np.int64); y=np.asarray(revealed_labels)
    if len(ids)!=len(y) or len(np.unique(ids))!=len(ids):
        raise ValueError("invalid inner split")
    rng=np.random.default_rng(seed); hold=[]
    # Defer readiness when any class has fewer than two labels.
    if any(np.count_nonzero(y==j)<2 for j in range(8)):
        return None
    for j in range(8):
        ix=ids[y==j].copy();rng.shuffle(ix)
        hold.extend(ix[:min(len(ix)-1,max(1,round(fraction*len(ix))))].tolist())
    h=set(hold)
    return [int(i) for i in ids if int(i) not in h], [int(i) for i in ids if int(i) in h]
