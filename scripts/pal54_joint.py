"""PAL54 acquisition math, independent of GrainSet and GPU for offline checks."""
import math
import numpy as np

METHODS = ("Morph-RGB-BADGE", "Morph-Fusion-BADGE", "Morph-Fusion-BADGE-Fisher", "MQAL++")
CANDIDATE = METHODS[-1]
BUDGETS = (5, 10, 20, 30, 40)
SEEDS = (45, 46, 47, 48, 49)
DECAY = {10: .25, 20: .10, 30: .05, 40: 0.}
VERSION = "pal54_joint_gradient_v1"
EPS = 1e-12

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def residual(logits):
    z = np.asarray(logits, dtype=np.float64)
    check(z.ndim == 2 and z.shape[1] > 1 and np.isfinite(z).all(), "bad logits")
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    p[np.arange(len(p)), z.argmax(1)] -= 1.
    return p

def quant_embedding(z, q, precision, gradients):
    """Squared row norms equal PAL48B Fisher utility (fixed precision)."""
    z, q, precision, gradients = map(lambda v: np.asarray(v, dtype=np.float64),
                                     (z, q, precision, gradients))
    check(z.ndim == gradients.ndim == 2 and len(gradients) and
          z.shape[1] == gradients.shape[1] and q.shape == (len(z),) and
          precision.shape == (z.shape[1], z.shape[1]), "bad quantification shapes")
    check(all(np.isfinite(v).all() for v in (z,q,precision,gradients)) and
          np.all((q>=0)&(q<=1)), "nonfinite or bad probabilities")
    check(np.allclose(precision,precision.T), "nonsymmetric precision")
    np.linalg.cholesky(precision)
    v = np.linalg.solve(precision, z.T).T
    w = q * (1-q)
    den = 1 + w * np.einsum("ij,ij->i", z, v)
    check(np.all(den > 0), "invalid Fisher denominator")
    u = (v @ gradients.T) * np.sqrt(w / (len(gradients)*den))[:,None]
    check(np.isfinite(u).all(), "bad quantification embedding")
    return u

def fisher_precision(z, q, ridge):
    z,q = np.asarray(z,dtype=np.float64),np.asarray(q,dtype=np.float64)
    return ridge*np.eye(z.shape[1]) + (z.T*(q*(1-q))) @ z

def joint_components(h, logits, qembed, alpha):
    h = np.asarray(h,dtype=np.float64)
    r = residual(logits)
    check(h.ndim==2 and len(h)==len(r) and len(h)>0 and np.isfinite(h).all() and
          0<=alpha<=1,"bad classification embedding")
    cn = np.einsum("ij,ij->i",h,h)*np.einsum("ij,ij->i",r,r)
    sc = float(np.sqrt(cn.mean()))
    h = h * (math.sqrt(1-alpha)/max(sc,EPS))
    if alpha:
        u = np.asarray(qembed,dtype=np.float64)
        check(u.ndim==2 and len(u)==len(h) and np.isfinite(u).all(),"bad Fisher embedding")
        sq = float(np.sqrt(np.einsum("ij,ij->i",u,u).mean()))
        u = u * (math.sqrt(alpha)/max(sq,EPS))
    else:
        sq = 0.
        u = np.empty((len(h),0),dtype=np.float64)
    return h,r,u,dict(scale_classification=sc,scale_quantification=sq,alpha=float(alpha))

def select(ids, h, logits, count, seed, qembed=None, alpha=0., device="cpu"):
    """Factorized BADGE D² seeding, with optional joint Fisher block.
    Identical law at alpha=0 (not byte-identical author RNG). No dense C*d matrix.
    GPU float64 avoids cancellation; CPU path identical in mathematical objective.
    """
    ids=np.asarray(ids)
    check(ids.ndim==1 and ids.dtype.kind in "iu" and len(np.unique(ids))==len(ids)
          and 0<count<=len(ids),"bad IDs/count")
    h,r,u,diag=joint_components(h,logits,qembed,alpha)
    check(len(ids)==len(h),"ID/feature mismatch")
    if str(device).startswith("cuda"):
        import torch
        h,r,u=[torch.as_tensor(x,device=device,dtype=torch.float64) for x in (h,r,u)]
        cn=(h*h).sum(1)*(r*r).sum(1); un=(u*u).sum(1); norms=cn+un
        norm=norms.cpu().numpy()
        def dist(i):
            dot=(h@h[i])*(r@r[i])
            if u.shape[1]:dot=dot+u@u[i]
            return (norms+norms[i]-2*dot).cpu().numpy()
    else:
        norm=np.einsum("ij,ij->i",h,h)*np.einsum("ij,ij->i",r,r)+np.einsum("ij,ij->i",u,u)
        def dist(i):
            dot=(h@h[i])*(r@r[i])
            if u.shape[1]:dot+=u@u[i]
            return norm+norm[i]-2*dot
    check(np.isfinite(norm).all(),"nonfinite joint norm")
    rng=np.random.default_rng(seed); remaining=np.ones(len(ids),dtype=bool)
    nearest=np.full(len(ids),np.inf); chosen=[]; zeros=0
    # Stable manifest order for exact ties. First center is max squared norm.
    i=int(np.argmax(norm))
    for step in range(count):
        if step:
            mass=np.where(remaining,nearest,0.); total=float(mass.sum())
            check(np.isfinite(total) and total>=0,"invalid D2 mass")
            if total<=EPS:
                # Explicit degenerate-space rule; all remaining points have zero distance.
                i=int(rng.choice(np.flatnonzero(remaining)));zeros+=1
            else:
                i=int(rng.choice(len(ids),p=mass/total))
        check(remaining[i],"duplicate query")
        chosen.append(i);remaining[i]=False
        if step+1<count:
            d=dist(i)
            check(np.isfinite(d).all() and float(d.min())>=-1e-8*max(1.,float(norm.max())),"bad D2")
            nearest=np.minimum(nearest,np.maximum(d,0.));nearest[~remaining]=0.
    return ids[chosen], dict(diag,degenerate_uniform_steps=zeros,selected_count=count,
                              gradient_dim=int(h.shape[1]*r.shape[1]),quant_dim=int(u.shape[1]),
                              sampler="factorized_kmeanspp_d2",rng="numpy_default_rng",
                              precision="float64",device=str(device))

def quota_count(k,rho):
    return k-math.floor((1-rho)*k)
