"""Differentiable acquisition surrogate. No oracle pool labels accepted."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

class WeightNet(nn.Module):
    def __init__(self, mode, state_dim=7):
        super().__init__(); self.mode=mode
        if mode=='global': self.logits=nn.Parameter(torch.zeros(4))
        else:
            self.net=nn.Sequential(nn.Linear(state_dim+(4 if mode=='sample' else 0),32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,4))
            nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self,state,scores,mask):
        if self.mode=='global': z=self.logits.expand(len(scores),-1)
        elif self.mode=='context': z=self.net(state).expand(len(scores),-1)
        else: z=self.net(torch.cat((state.expand(len(scores),-1),scores),1))
        return z.masked_fill(~mask,-1e9).softmax(-1)

def bags(y,seed,sizes=(100,200,500),rates=(.01,.02,.05,.1),reps=4):
    rng=np.random.default_rng(seed); imp=np.flatnonzero(y==7); clean=np.flatnonzero(y!=7); out=[]
    for n in sizes:
        for r in rates:
            k=round(n*r)
            if k>len(imp) or n-k>len(clean): continue
            for _ in range(reps): out.append(np.r_[rng.choice(imp,k,False),rng.choice(clean,n-k,False)])
    if not out: raise ValueError('No feasible meta bags')
    return out

def optimize(net,state,scores,heads,labels,bag_ids,mask,steps=10,lr=.001,virtual_lr=.001,tau=.2,confidence=.8,cls=True,quant=True,optimizer=None):
    """heads: (linear head, pool features, labeled features, labeled y, meta features, teacher probs).
    All features frozen. Exact mixed gradient for one virtual SGD head step.
    """
    if not (cls or quant): raise ValueError('Empty meta objective')
    opt=optimizer or torch.optim.Adam(net.parameters(),lr=lr); history=[]
    for _ in range(steps):
        opt.zero_grad(); weights=net(state,scores,mask); q=(weights*scores).sum(1)
        losses=[]; ces=[]; qs=[]
        for head,hp,hl,yl,hv,teacher in heads:
            w=head.weight.detach().clone().requires_grad_(); b=head.bias.detach().clone().requires_grad_()
            valid=teacher.max(1).values>=confidence
            if not valid.any(): raise RuntimeError('No confident pseudo labels; no silent fallback')
            acq=(q/tau).masked_fill(~valid,-1e9).softmax(0)
            pseudo=teacher.argmax(1)
            inner=F.cross_entropy(F.linear(hl,w,b),yl)+(acq*F.cross_entropy(F.linear(hp,w,b),pseudo,reduction='none')).sum()
            dw,db=torch.autograd.grad(inner,(w,b),create_graph=True)
            z=F.linear(hv,w-virtual_lr*dw,b-virtual_lr*db)
            ce=F.cross_entropy(z,labels); p=z.softmax(1)[:,7]; truth=(labels==7).float()
            qloss=torch.stack([(p[ix].mean()-truth[ix].mean()).square() for ix in bag_ids]).mean()
            losses.append((ce if cls else 0)+(100*qloss if quant else 0)); ces.append(ce); qs.append(qloss)
        entropy=-(weights*weights.clamp_min(1e-12).log()).sum(1).mean()
        loss=torch.stack(losses).mean()-.001*entropy
        loss.backward(); norm=torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
        if not torch.isfinite(norm): raise RuntimeError('Nonfinite meta gradient')
        opt.step(); history.append(dict(loss=float(loss.detach()),ce=float(torch.stack(ces).mean().detach()),quant=float(torch.stack(qs).mean().detach()),gradient_norm=float(norm)))
    return history
