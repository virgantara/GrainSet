"""PAL56 GrainSet acquisition: upstream CCMA score with explicit RGB/Morph adaptation.

The verified source snapshot is supplied by the user's external/CCMA clone.
Only the scoring routines are loaded; no Lightning, FAISS or VLM model is
needed in the existing grainset-env. The selector never receives labels.
"""
from __future__ import annotations
import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Optional, Tuple
import numpy as np
import pal54_joint as badge

VERSION = "pal56_ccma_mqal_v1"
METHODS = ("PAL56-CCMA-Morph", "PAL56-MQAL-CCMA", "PAL56-MQAL-BADGE")
SEEDS = (45,46,47,48,49)
BUDGETS = (5,10,20,30,40)
CCMA_FILE = "external/CCMA/ALFM/src/query_strategies/disagreement.py"
UPSTREAM_SHA = "ed211d165ca6bbc1c2f7a9dc93ef2cc7d0d53bef46f01c14d594f8c87d58f7a6"
Q_WEIGHT = 0.25
CANDIDATE_MULTIPLIER = 3
IM_CLASS = 7
STUDENT_SET = 5
TEACHER_SET = 3

def require(ok, msg):
    if not ok: raise ValueError(msg)

def source_tree(root):
    src = Path(root)/CCMA_FILE
    require(src.is_file(), f"CCMA clone missing: {src}")
    raw = src.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==UPSTREAM_SHA,
            "CCMA source differs from the uploaded snapshot; do not mix implementations")
    return src, ast.parse(raw, filename=str(src))

def scoring_nodes(tree):
    """Return only the exact upstream numerical routines, not package imports."""
    funcs = {n.name:n for n in tree.body if isinstance(n, ast.FunctionDef)}
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name=="Disagreement")
    methods = {n.name:n for n in cls.body if isinstance(n,ast.FunctionDef)}
    result = [funcs["joint_entropy"], funcs["_js_divergence"]]
    # Module-level @staticmethod wrappers aren't callable under Python 3.9.
    # Remove that decorator only. Numerical body remains unchanged.
    require(len(result[1].decorator_list)==1 and isinstance(result[1].decorator_list[0],ast.Name)
            and result[1].decorator_list[0].id=="staticmethod","upstream decorator drift")
    result[1].decorator_list=[]
    result.extend(methods[n] for n in ("_solve_q_for_target","_prediction_sets","_conformal_score"))
    return result

def upstream_score(root, p_student, p_teacher):
    """Execute source-pinned CCMA routines. Current clone uses target-size
    thresholds on the current pool, NOT a held-out split-conformal guarantee."""
    import torch
    src, tree = source_tree(root)
    nodes = [ast.ImportFrom(module="__future__",names=[ast.alias(name="annotations")],level=0)]
    nodes += scoring_nodes(tree)
    mod = ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[]))
    ns = {"torch":torch, "np":np, "Optional":Optional, "Tuple":Tuple}
    exec(compile(mod,str(src),"exec"), ns)
    import types
    obj = SimpleNamespace(target_set_size_student=STUDENT_SET,target_set_size_teacher=TEACHER_SET)
    for name in ("_solve_q_for_target","_prediction_sets","_conformal_score"):
        setattr(obj,name,types.MethodType(ns[name],obj))
    ps,pt = [torch.from_numpy(np.asarray(x,dtype=np.float32)) for x in (p_student,p_teacher)]
    with torch.no_grad():
        gi,gt = obj._prediction_sets(ps,pt,ensure_nonempty=True)
        score = obj._conformal_score(gi,gt,image_probs=ps,text_probs=pt).numpy()
    require(np.isfinite(score).all(),"invalid upstream score")
    return score, {"student_set_mean":float(gi.sum(1).float().mean().item()),
                   "teacher_set_mean":float(gt.sum(1).float().mean().item()),
                   "union_set_mean":float((gi|gt).sum(1).float().mean().item())}

def softmax(z):
    z=np.asarray(z,np.float64)
    require(z.ndim==2 and z.shape[1]==8 and np.isfinite(z).all(),"bad 8-class logits")
    v=np.exp(z-z.max(1,keepdims=True));return v/v.sum(1,keepdims=True)

def rank01(x):
    """Tie-aware normalized midrank; a constant signal is neutral (0.5)."""
    x=np.asarray(x,np.float64)
    require(x.ndim==1 and len(x) and np.isfinite(x).all(),"invalid rank input")
    _,inv,counts=np.unique(x,return_inverse=True,return_counts=True)
    if len(counts)==1:return np.full(len(x),.5)
    starts=np.cumsum(counts)-counts
    # Normalize to [0,1] even if endpoints contain ties.
    mid=starts+(counts-1)/2
    return ((mid-mid[0])/(mid[-1]-mid[0]))[inv]

def scores(method,base,ps,pt):
    require(method in METHODS,"unknown method")
    ps,pt=np.asarray(ps),np.asarray(pt)
    require(ps.shape==pt.shape and ps.ndim==2 and ps.shape[1]==8
            and len(base)==len(ps),"probability alignment")
    require(all(np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1) for p in (ps,pt)),
            "invalid probability")
    rq=np.abs(ps[:,IM_CLASS]-pt[:,IM_CLASS])
    basic=rank01(base)
    weight=0. if method==METHODS[0] else Q_WEIGHT
    return (1-weight)*basic+weight*rank01(rq),rq

def shortlist(ids,score,k):
    ids=np.asarray(ids);score=np.asarray(score)
    require(ids.ndim==1 and ids.dtype.kind in "iu" and len(np.unique(ids))==len(ids)
            and score.shape==ids.shape and np.isfinite(score).all() and 0<k<=len(ids),"invalid candidate pool")
    n=min(len(ids),CANDIDATE_MULTIPLIER*k)
    return np.lexsort((ids,-score))[:n]

def kcenter(ids,features,k,seed,device="cpu"):
    """Cosine k-center in teacher pre-logit space; no FAISS fallback.
    Mirrors upstream optional kcenter objective, with explicit RNG/duplicate handling
    and GPU vector operations. First center uniformly seeded (not score-ranked).
    """
    ids=np.asarray(ids);x=np.asarray(features,np.float32)
    require(x.ndim==2 and len(x)==len(ids) and np.isfinite(x).all() and 0<k<=len(ids),"bad kcenter features")
    norms=np.linalg.norm(x,axis=1,keepdims=True)
    x=x/np.maximum(norms,1e-12)
    rng=np.random.default_rng(seed); i=int(rng.integers(len(ids)))
    chosen=[]
    if str(device).startswith("cuda"):
        import torch
        v=torch.from_numpy(x).to(device)
        nearest=torch.full((len(ids),),float("inf"),device=device)
        remaining=torch.ones(len(ids),device=device,dtype=torch.bool)
        for step in range(k):
            chosen.append(i);remaining[i]=False
            if step+1<k:
                nearest=torch.minimum(nearest,(1-v@v[i]).clamp_min(0))
                i=int(nearest.masked_fill(~remaining,-float("inf")).argmax().item())
        torch.cuda.synchronize(device)
    else:
        nearest=np.full(len(ids),np.inf,dtype=np.float32); remaining=np.ones(len(ids),bool)
        for step in range(k):
            chosen.append(i);remaining[i]=False
            if step+1<k:
                nearest=np.minimum(nearest,np.maximum(1-x@x[i],0))
                i=int(np.argmax(np.where(remaining,nearest,-np.inf)))
    require(len(set(chosen))==k,"duplicate kcenter ID")
    return ids[chosen]

def select(method,ids,h_rgb,h_morph,z_rgb,z_morph,base,k,seed,device="cpu"):
    ps,pt=softmax(z_rgb),softmax(z_morph)
    score,rq=scores(method,base,ps,pt)
    ids=np.asarray(ids);h_rgb=np.asarray(h_rgb);h_morph=np.asarray(h_morph)
    require(len(ids)==len(h_rgb)==len(h_morph)==len(ps),"features not pool-aligned")
    cand=shortlist(ids,score,k)
    if method==METHODS[2]:
        got,sd=badge.select(ids[cand],h_rgb[cand],z_rgb[cand],k,seed,device=device)
    else:
        got=kcenter(ids[cand],h_morph[cand],k,seed,device)
        sd={"sampler":"teacher_cosine_kcenter","selected_count":k}
    use=np.isin(ids,got)
    require(len(got)==len(set(got.tolist()))==k and set(got.tolist())<=set(ids[cand].tolist()),"invalid selector result")
    diag=dict(sd,candidate_count=len(cand),candidate_fraction=len(cand)/len(ids),
              quantification_weight=0. if method==METHODS[0] else Q_WEIGHT,
              pool_ccma_mean=float(np.mean(base)),selected_ccma_mean=float(np.mean(base[use])),
              pool_impurity_disagreement=float(np.mean(rq)),selected_impurity_disagreement=float(np.mean(rq[use])),
              pool_top1_disagreement=float(np.mean(ps.argmax(1)!=pt.argmax(1))),
              selected_top1_disagreement=float(np.mean(ps[use].argmax(1)!=pt[use].argmax(1))),
              selected_score_mean=float(np.mean(score[use])))
    return got.tolist(),diag,score,rq,ids[cand]
