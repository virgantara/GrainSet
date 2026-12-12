#!/usr/bin/env python3
import ast,csv,sys,tempfile,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
from dataclasses import replace
import numpy as np
import torch
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src'),str(ROOT/'tests')]
import run_pal48b as b
from test_pal47 import TinyBackbone
from test_oo4al_upstream import cpu_worker
from al.data import Manifest

class Tiny(TinyBackbone):
    def forward_features(self,x):return self.proj(x.mean((2,3)))
    def forward_head(self,z,pre_logits=False):return z if pre_logits else self.fc(z)

def factory(backend,pretrained=True,morphology=False):
    from morphology.model import MorphologyFusion
    m=Tiny();return MorphologyFusion(m) if morphology else m

class Tests(unittest.TestCase):
    def test_fisher_matches_direct_inverse(self):
        rng=np.random.default_rng(3); z=rng.normal(size=(13,5));q=rng.uniform(.01,.99,13);g=rng.normal(size=(7,5));p=b.precision(z,q,1.)
        s=b.fisher_scores(z,q,p,g);base=np.linalg.inv(p)
        expected=[np.mean(np.einsum('ij,jk,ik->i',g,base-np.linalg.inv(p+qi*(1-qi)*np.outer(zi,zi)),g)) for zi,qi in zip(z,q)]
        np.testing.assert_allclose(s,expected,rtol=1e-10,atol=1e-12)
    def test_head_and_quotas(self):
        rng=np.random.default_rng(1);zl=rng.normal(size=(24,7));zu=rng.normal(size=(80,7));y=np.arange(24)%8
        zl,zu,ql,q,_,_,_=b.head_fit(zl,zu,y,b.PARAMS);g,ids,offsets=b.proxy_bags(zu,q,b.PARAMS,42)
        self.assertEqual(len(g),48);self.assertEqual(offsets[-1],len(ids));self.assertTrue(np.isfinite(g).all())
        pool=np.arange(80)+100;c=pool[:13];params=dict(b.PARAMS,block=3)
        for k in ('binary','fisher'):
            sel,_,_=b.quant_select(pool,zu,q,zl,ql,g,c,11,k,params);self.assertEqual(len(set(sel)),11);self.assertFalse(set(sel)&set(c));np.testing.assert_array_equal(sel,b.quant_select(pool,zu,q,zl,ql,g,c,11,k,params)[0])
        with self.assertRaises(ValueError):b.head_fit(zl,zu,np.zeros(24),b.PARAMS)
    def test_four_online_resume(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp,patch.object(b.a.al,'make_model',factory),patch.object(b.a.rms.subprocess,'run',side_effect=cpu_worker):
            root=Path(tmp);paths=[]
            for i in range(400):
                f=root/f'{i}.png';Image.fromarray(np.random.default_rng(i).integers(0,255,(12,12,3),dtype=np.uint8)).save(f);paths.append(str(f))
            tr=Manifest(tuple(paths),np.arange(400)%8);va=Manifest(tuple(paths[:24]),np.arange(24)%8)
            md=replace(tr,morphology=np.random.default_rng(7).normal(size=(400,30)).astype(np.float32));mv=replace(va,morphology=md.morphology[:24]);data=dict(rgb=(tr,va),morph=(md,mv))
            cfg=dict(backend='timm',pretrained=False,epochs=1,patience=1,batch_size=8,pool_batch_size=32,lr=.0002,weight_decay=.0001,image_size=8,deterministic=False,bag_sizes=[8],bag_rates=[.125],bag_repetitions=2,candidate_multiplier=3)
            ctx={'rms_provenance':b.a.rms.provenance()};initial=b.a.base.initial_ids(400,42);source=root/'a';switched=root/'s';out=root/'b';device=torch.device('cpu')
            b.a.train_model(b.a.warm_path(source,42,'morph_only'),'morph_only',initial,42,2,cfg,ctx,{'kind':'shared_random_initial'},data,device)
            b.a.run_trajectory(source,42,'morph_only','margin',[5],initial,cfg,ctx,data,device)
            v=b.s.sources(source,42,400,cfg,ctx,('margin',))['margin'];shared=b.s.shared(switched,42,'margin');b.a.train_model(shared,'true_morph',v['ids'],42,5,cfg,dict(ctx,first_method='margin',first_stage=v['binding'],role='shared_fusion_selector'),v['binding'],data,device)
            before={p:p.read_bytes() for p in source.rglob('*.json')};params=dict(b.PARAMS,block=3,dimension=8,sizes=[8],rates=[.125],repetitions=2)
            for case in b.CASES:b.execute(out,case,v,shared,cfg,ctx,data,device,[10],params)
            b.summarize(out,v,shared,cfg,ctx,400,params);self.assertEqual(len(list(out.rglob('result.json'))),4)
            for case in b.CASES:b.execute(out,case,v,shared,cfg,ctx,data,device,[10,20],params)
            b.summarize(out,v,shared,cfg,ctx,400,params);self.assertEqual(len(list(out.rglob('result.json'))),10)
            self.assertEqual(len(list(csv.DictReader((out/'integrated.csv').read_text().splitlines()))),8)
            for case in b.CASES:
                r=b.read(out/case/'single_10pct/acquisition.json');self.assertEqual(r['labeled_indices'][:20],v['ids']);self.assertEqual(len(r['quantification_indices']),5)
                d=r['diagnostics']; self.assertGreaterEqual(d['proxy_variance_before']+1e-12,d['proxy_variance_after_classification']);self.assertGreaterEqual(d['proxy_variance_after_classification']+1e-12,d['proxy_variance_after_all'])
                r2=b.read(out/case/'single_20pct/acquisition.json');self.assertEqual(r2['labeled_indices'][:40],r['labeled_indices'])
                with np.load(out/case/'single_10pct/pool_predictions.npz') as x:self.assertFalse(any('label' in k for k in x.files))
            for v1,v2 in [('Lite-Binary','Lite-Fisher'),('Full-Binary','Full-Fisher')]:
                x=b.read(out/v1/'single_10pct/acquisition.json');y=b.read(out/v2/'single_10pct/acquisition.json');self.assertEqual(x['classification_indices'],y['classification_indices'])
            with patch.object(b.a.al,'train_round',side_effect=AssertionError('unexpected retraining')),patch.object(b,'infer_projected',side_effect=AssertionError('unexpected inference')):
                for case in b.CASES:b.execute(out,case,v,shared,cfg,ctx,data,device,[10,20],params)
            for p,content in before.items():self.assertEqual(p.read_bytes(),content)
            (out/'Lite-Fisher/single_10pct/quantification_state.npz').write_bytes(b'bad')
            with self.assertRaises(ValueError):b.execute(out,'Lite-Fisher',v,shared,cfg,ctx,data,device,[10],params)

if __name__=='__main__':
    ast.parse((ROOT/'scripts/run_pal48b.py').read_text(),feature_version=(3,9));unittest.main()
