import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
import pal57_meta as m

def test_meta():
    torch.manual_seed(57); n=32; d=8
    s=torch.rand(n,4); state=torch.rand(7); y=torch.arange(n)%8
    h=torch.randn(n,d); head=torch.nn.Linear(d,8); teacher=torch.nn.functional.one_hot(y,8).float()
    for mode in ('global','context','sample'):
        net=m.WeightNet(mode); mask=torch.tensor([True,True,False,True]); before=net(state,s,mask).detach().clone()
        hist=m.optimize(net,state,s,[(head,h,h,y,h,teacher)],y,[torch.arange(n)],mask,steps=3)
        after=net(state,s,mask).detach(); assert torch.allclose(after.sum(1),torch.ones(n)); assert (after[:,2]==0).all(); assert not torch.equal(before,after); assert all(x['gradient_norm']>0 for x in hist)
        assert all(p.grad is None for p in head.parameters())
if __name__=='__main__':test_meta(); print('PAL57 synthetic meta gradient PASS')
