#!/usr/bin/env python3
import csv, sys, tempfile, unittest, zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import run_pal47 as p
import torch
from torch import nn
from PIL import Image
from al.data import Manifest
import train_al as al

class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__(); self.proj=nn.Linear(3,2048); self.fc=nn.Linear(2048,8)
    def forward(self,x): return self.fc(self.proj(x.mean((2,3))))

def tiny_factory(backend,pretrained=True,morphology=False):
    from morphology.model import MorphologyFusion
    m=TinyBackbone(); return MorphologyFusion(m) if morphology else m

class Controls(unittest.TestCase):
    def test_shuffle(self):
        ids=[3,6,1,9,7]; ds=Manifest(tuple(map(str,range(10))),np.arange(10)%8,np.arange(300,dtype=np.float32).reshape(10,30))
        t,v,m=p.shuffled_data(ds,ds,ids,2)
        self.assertEqual(set(m['train_donors']),set(ids)); self.assertTrue(all(i!=j for i,j in zip(ids,m['train_donors'])))
        np.testing.assert_array_equal(t.morphology[ids],ds.morphology[m['train_donors']]); np.testing.assert_array_equal(t.morphology[[0,2,4,5,8]],ds.morphology[[0,2,4,5,8]])
        self.assertEqual(m,p.shuffled_data(ds,ds,ids,2)[2]); self.assertEqual(p.mapping_sha(m),p.mapping_sha(p.shuffled_data(ds,ds,ids,2)[2]))
    def test_models(self):
        fake=SimpleNamespace(make_model=tiny_factory); x=torch.rand(4,3,8,8); d=torch.rand(4,30)
        models={}
        for v in p.VARIANTS:
            torch.manual_seed(300045); m=p.make_model(fake,v,'timm',False); models[v]=m
            inp=x if v in ('rgb','rgb_matched') else (x,d)
            y=m(inp); self.assertEqual(tuple(y.shape),(4,8)); y.sum().backward()
        count=lambda m:sum(q.numel() for q in m.parameters())
        self.assertEqual(count(models['true_morph'])-count(models['rgb']),13120)
        self.assertEqual(count(models['true_morph']),count(models['rgb_matched'])); self.assertEqual(count(models['true_morph']),count(models['shuffled_morph']))
        self.assertEqual(count(models['morph_only']),13128)
        for k,v in models['true_morph'].state_dict().items():
            torch.testing.assert_close(v,models['rgb_matched'].state_dict()[k],rtol=0,atol=0)
            torch.testing.assert_close(v,models['shuffled_morph'].state_dict()[k],rtol=0,atol=0)
    def test_training_and_skip(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp, patch.object(al,'make_model',tiny_factory):
            root=Path(tmp); paths=[]
            for i in range(16):
                f=root/f'{i}.png'; Image.fromarray(np.random.default_rng(i).integers(0,255,(12,12,3),dtype=np.uint8)).save(f); paths.append(str(f))
            ds=Manifest(tuple(paths),np.arange(16)%8); md=Manifest(ds.paths,ds.labels,np.random.default_rng(0).normal(size=(16,30)).astype(np.float32))
            td,vd,mp=p.shuffled_data(md,md,list(range(16)),2)
            for v in p.VARIANTS:
                cfg=dict(pal47_variant=v,round_seed=300045,backend='timm',pretrained=False,epochs=1,patience=1,batch_size=8,pool_batch_size=8,lr=.0002,weight_decay=.0001,image_size=8,deterministic=False,bag_sizes=[8],bag_rates=[.125],bag_repetitions=2,single_pct=2)
                if v=='shuffled_morph': cfg['shuffle_mapping_sha256']=p.mapping_sha(mp)
                s=dict(config=cfg,method='pal47_fixed_set',seed=42,labeled_indices=list(range(16)),initial_indices=list(range(16)),queried_indices=[],acquisition_executed=False)
                tr,va,mapping=(td,vd,mp) if v=='shuffled_morph' else (md,md,None) if v in ('true_morph','morph_only') else (ds,ds,None)
                r=p.train_one(root/v,cfg,s,tr,va,torch.device('cpu'),al,mapping)
                self.assertEqual(r['acquired'],0); self.assertEqual(r,p.train_one(root/v,cfg,s,tr,va,torch.device('cpu'),al,mapping))
                with np.load(root/v/'val_predictions.npz') as z: self.assertEqual(z['probabilities'].shape,(16,8))

def audit(archive):
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(archive) as z:
        root=Path(tmp); prefix='runs/pal46/native_fixed50/'; paths=['']*24767; labels=np.full(24767,-1,dtype=int)
        for n in z.namelist():
            if not n.startswith(prefix) or n.endswith('/'): continue
            f=root/n; f.parent.mkdir(parents=True,exist_ok=True); f.write_bytes(z.read(n))
            if n.endswith('/labeled_samples.csv'):
                for r in csv.DictReader(f.open()):
                    i=int(r['index']); assert not paths[i] or (paths[i]==r['path'] and labels[i]==int(r['revealed_label'])); paths[i]=r['path']; labels[i]=int(r['revealed_label'])
        native=root/prefix; cfg=p.base.read(p.base.stage(native/'rgb',5,'margin',42)/'result.json')['config']; protocol={k:cfg[k] for k in p.base.KEYS}
        train=Manifest(tuple(paths),labels,np.zeros((24767,30),np.float32)); val=Manifest(tuple(map(str,range(3095))),np.zeros(3095,dtype=int),np.zeros((3095,30),np.float32))
        warm,sources,pv=p.cr.audit_sources(native,train,Path(cfg['data_root']),protocol,p.cr.METHODS,[5,10],check_checkpoints=False)
        code=p.cr.verify_code(warm,pv)
        for arch in p.cr.ARCHS:
            for method in p.cr.METHODS:
                src=p.make_sources(warm,sources,arch,method); maps={b:p.shuffled_data(train,val,src[b]['ids'],b)[2] for b in p.BUDGETS}
                plans=p.build_plans(src,protocol,warm[1]['config']['morphology'],code,root/'out',arch,method,maps)
                assert len(plans)==45 and len({x[0] for x in plans})==45
                for _,b,seed,v,c,s in plans:
                    assert s['labeled_indices']==src[b]['ids'] and not s['acquisition_executed'] and c['source_selection_seed']==42
                    assert c['patience']==(50 if b==2 else 10) and c['round_seed']==seed+300003
                    assert len(s['labeled_indices'])=={2:495,5:1238,10:2477}[b]
        print('[PASS] Actual WC archive: 2 warmups, 8 native stages, source code fingerprints, 4 source combinations x 45 plans. Selected-row manifest only; no checkpoint bytes or cache available.')
if __name__=='__main__':
    if len(sys.argv)>1: audit(sys.argv.pop(1))
    unittest.main()
