"""PAL55: bounded task-Fisher weighting of the original BADGE D² law.

No new labels are used inside a batch. The expected Fisher precision is updated
after each selected ID, while the proxy bag gradients and classifier stay fixed
for the round. The unweighted arm calls the PAL54 factorized engine unchanged.
"""
import math
import numpy as np
import pal54_joint as badge

VERSION = "pal55_conditional_task_fisher_v1"
METHODS = ("PAL55-BADGE-Control", "PAL55-BADGE-StaticQ", "PAL55-BADGE-ConditionalQ")
CANDIDATE = METHODS[-1]
BUDGETS = (5, 10, 20, 30, 40)
SEEDS = (45, 46, 47, 48, 49)
WEIGHT = 0.20
REBASE = 128
EPS = badge.EPS

def policy(method):
    if method not in METHODS:
        raise ValueError("unknown method")
    return (0.0 if method == METHODS[0] else WEIGHT,
            method == CANDIDATE)

def check(condition, message):
    if not condition:
        raise ValueError(message)

def precision(z, q, ridge):
    z, q = np.asarray(z, np.float64), np.asarray(q, np.float64)
    check(z.ndim == 2 and q.shape == (len(z),) and np.isfinite(z).all()
          and np.isfinite(q).all() and np.all((q >= 0) & (q <= 1)) and ridge > 0,
          "invalid labeled Fisher state")
    return ridge * np.eye(z.shape[1]) + (z.T * (q * (1-q))) @ z

def proxy_variance(P, R):
    R = np.asarray(R, np.float64)
    return float(np.mean(np.einsum("ij,ij->i", R, np.linalg.solve(P, R.T).T)))

def direct_gain(P, Z, q, R):
    """Exact local linearized marginal variance reduction by Sherman-Morrison."""
    Z, q, R = map(lambda x: np.asarray(x, np.float64), (Z, q, R))
    B = np.linalg.solve(P, Z.T).T
    w = q * (1-q)
    return w * ((B @ R.T)**2).sum(1) / (len(R) * (1+w*np.einsum("ij,ij->i", Z, B)))

class FisherState:
    """Incremental rank-one updates, with periodic exact rebase.

    Keeps Z Sigma, diag(Z Sigma Z^T), Z Sigma R^T; no N² or Cd Fisher matrix.
    """
    def __init__(self, P, Z, q, R, device="cpu", rebase=REBASE):
        self.P0, self.Z0, q, self.R0 = map(lambda x: np.asarray(x, np.float64), (P,Z,q,R))
        check(self.Z0.ndim == 2 and self.R0.ndim == 2 and len(self.R0)>0
              and self.R0.shape[1]==self.Z0.shape[1] and q.shape==(len(self.Z0),)
              and self.P0.shape==(self.Z0.shape[1],)*2
              and all(np.isfinite(x).all() for x in (self.P0,self.Z0,q,self.R0))
              and np.all((q>=0)&(q<=1)) and np.allclose(self.P0,self.P0.T),
              "invalid task Fisher state")
        np.linalg.cholesky(self.P0)
        self.w0=q*(1-q)
        self.gpu=str(device).startswith("cuda")
        self.device=device
        if self.gpu:
            import torch
            self.xp=torch
            self.array=lambda x: torch.as_tensor(x,device=device,dtype=torch.float64)
            self.cpu=lambda x: x.detach().cpu().numpy()
        else:
            self.xp=np
            self.array=lambda x: np.asarray(x,np.float64)
            self.cpu=np.asarray
        self.Z, self.R, self.w = map(self.array,(self.Z0,self.R0,self.w0))
        self.J=len(self.R0)
        self.indices=[]
        self.rebase=int(rebase)
        check(self.rebase>=1,"invalid rebase interval")
        self.rebase_count=0
        self.max_rebase_error=0.
        self._reset()

    def _current_precision(self):
        if not self.indices:
            return self.P0.copy()
        z=self.Z0[self.indices]; w=self.w0[self.indices]
        return self.P0+(z.T*w)@z

    def _reset(self):
        Sigma=np.linalg.solve(self._current_precision(),np.eye(self.P0.shape[0]))
        Sigma=(Sigma+Sigma.T)*.5
        self.V=self.Z @ self.array(Sigma)
        self.L=(self.Z*self.V).sum(1)
        self.T=self.V @ self.R.T

    def gain(self):
        if self.gpu:
            L=self.L.clamp_min(0.)
        else:
            L=np.maximum(self.L,0.)
        g=self.w*(self.T*self.T).sum(1)/(self.J*(1+self.w*L))
        result=self.cpu(g)
        check(np.isfinite(result).all() and np.all(result>=0),"invalid marginal gain")
        return result

    def update(self,i):
        check(0<=i<len(self.Z0) and i not in self.indices,"invalid Fisher update ID")
        # All RHS terms use the state BEFORE adding the expected Fisher information.
        v=self.V[i].clone() if self.gpu else self.V[i].copy()
        t=self.T[i].clone() if self.gpu else self.T[i].copy()
        a=self.Z @ v
        ell=self.L[i].clone() if self.gpu else float(self.L[i])
        if self.gpu:
            ell=ell.clamp_min(0.)
        else:
            ell=max(ell,0.)
        kappa=self.w[i]/(1+self.w[i]*ell)
        self.V-=kappa*a[:,None]*v[None,:]
        self.T-=kappa*a[:,None]*t[None,:]
        self.L-=kappa*a*a
        self.indices.append(i)
        if len(self.indices)%self.rebase==0:
            old=self.gain().copy()
            self._reset()
            new=self.gain()
            self.max_rebase_error=max(self.max_rebase_error,float(np.max(np.abs(new-old))))
            self.rebase_count+=1

def select(ids, h, logits, count, seed, state=None, weight=WEIGHT,
           conditional=True, device="cpu", ridge=1.):
    """Original BADGE geometry; first center original max norm; remaining mass
    D² * (1+weight*clip(delta/scale,0,1)). Scale fixed at initial pool max.

    weight=0 delegates to original PAL54 engine (same RNG, first point, fallback).
    """
    ids=np.asarray(ids)
    check(ids.ndim==1 and ids.dtype.kind in "iu" and len(np.unique(ids))==len(ids)
          and 0<count<=len(ids),"invalid IDs or count")
    check(math.isfinite(weight) and 0<=weight<=1,"weight outside [0,1]")
    if weight==0:
        selected,d=badge.select(ids,h,logits,count,seed,device=device)
        return selected,dict(d,mode="unweighted",lambda_fisher=0.,fisher_updates=0)
    check(state is not None,"weighted mode needs Fisher state")
    P=precision(state["z_labeled"],state["q_labeled"],ridge)
    fs=FisherState(P,state["z_pool"],state["q_pool"],state["bag_gradients"],device)
    check(len(fs.Z0)==len(ids),"pool/Fisher row mismatch")
    h,r,_,diag=badge.joint_components(h,logits,None,0.)
    check(len(h)==len(ids),"pool/gradient row mismatch")
    if fs.gpu:
        h,r=fs.array(h),fs.array(r)
        n=(h*h).sum(1)*(r*r).sum(1)
        norm=fs.cpu(n)
        def dist(i):
            return fs.cpu(n+n[i]-2*(h@h[i])*(r@r[i]))
    else:
        norm=np.einsum("ij,ij->i",h,h)*np.einsum("ij,ij->i",r,r)
        def dist(i):
            return norm+norm[i]-2*(h@h[i])*(r@r[i])
    check(np.isfinite(norm).all(),"invalid BADGE norm")
    gain0=fs.gain()
    scale=float(gain0.max())
    rng=np.random.default_rng(seed)
    remaining=np.ones(len(ids),bool); nearest=np.full(len(ids),np.inf)
    chosen=[]; observed_gains=[]; factors=[]; zeros=0; saturated=0; total_candidates=0
    i=int(np.argmax(norm))
    for step in range(count):
        gain=fs.gain() if conditional and step else gain0
        if scale>0.:
            raw=gain/scale
            factor=1+weight*np.clip(raw,0,1)
        else:
            raw=np.zeros(len(ids)); factor=np.ones(len(ids))
        if step:
            saturated+=int(np.sum((raw>1.) & remaining))
            total_candidates+=int(remaining.sum())
            mass=np.where(remaining,nearest*factor,0.)
            total=float(mass.sum())
            check(np.isfinite(total) and total>=0,"invalid weighted D² mass")
            if total<=EPS:
                i=int(rng.choice(np.flatnonzero(remaining)));zeros+=1
            else:
                i=int(rng.choice(len(ids),p=mass/total))
        check(remaining[i],"duplicate query")
        chosen.append(i); remaining[i]=False
        observed_gains.append(float(gain[i]))
        factors.append(float(factor[i]) if step else 1.)
        if conditional:
            fs.update(i)
        if step+1<count:
            d=dist(i)
            check(np.isfinite(d).all() and float(d.min())>=-1e-8*max(1.,float(norm.max())),
                  "invalid BADGE distance")
            nearest=np.minimum(nearest,np.maximum(d,0.));nearest[~remaining]=0.
    z=fs.Z0[chosen]; w=fs.w0[chosen]
    after=P+(z.T*w)@z
    before_v=proxy_variance(P,fs.R0); after_v=proxy_variance(after,fs.R0)
    reduction=before_v-after_v
    if conditional:
        # True within the frozen surrogate; every marginal gain telescopes.
        check(np.isclose(sum(observed_gains),reduction,rtol=3e-6,atol=1e-12),
              "conditional marginal gains failed telescoping audit")
    diag.update(mode="conditional" if conditional else "static",lambda_fisher=float(weight),
                normalization="round_initial_max_clip",fisher_scale=scale,
                fisher_updates=len(fs.indices),rebase_count=fs.rebase_count,
                max_rebase_abs_error=fs.max_rebase_error,
                degenerate_uniform_steps=zeros,selected_count=count,
                gradient_dim=int(h.shape[1]*r.shape[1]),quant_dim=int(fs.J),
                fisher_dim=int(fs.Z0.shape[1]),sampler="factorized_weighted_D2",
                rng="numpy_default_rng",precision="float64",device=str(device),
                first_center_rule="original_BADGE_max_norm",mean_selected_factor=float(np.mean(factors)),
                max_selected_factor=float(max(factors)),
                clipped_candidate_fraction=float(saturated/max(1,total_candidates)),
                selected_gain_sum=float(sum(observed_gains)),
                proxy_variance_before=before_v,proxy_variance_after=after_v,
                proxy_variance_reduction=reduction,
                proxy_variance_reduction_fraction=float(reduction/before_v) if before_v else 0.)
    return ids[chosen],diag
