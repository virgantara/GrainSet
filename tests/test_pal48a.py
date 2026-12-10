#!/usr/bin/env python3
import sys, tempfile, unittest, zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src'),str(ROOT/'tests')]
import run_pal48a as p
from test_pal47 import tiny_factory
from test_oo4al_upstream import cpu_worker
from al.data import Manifest

class PAL48A(unittest.TestCase):
    def test_cache_only_no_images_or_labels(self):
        ds=p.DescriptorPool(np.zeros((20,30),np.float32),[2,8])
        self.assertFalse(hasattr(ds,'labels')); self.assertFalse(hasattr(ds,'paths'))
        x,i=ds[1]; self.assertEqual(i,8); self.assertEqual(tuple(x[1].shape),(30,))
        m=p.p47.make_model(p.al,'morph_only','timm',False)
        invalid=Manifest(tuple('/missing' for _ in range(20)),np.arange(20)%8,np.zeros((20,30),np.float32))
        with patch('PIL.Image.open',side_effect=AssertionError('image access')):
            z,q=p.infer_pool(m,invalid,np.array([2,8]),'morph_only',None,{'pool_batch_size':8},torch.device('cpu'))
        self.assertEqual(z.shape,(2,8)); np.testing.assert_allclose(q.sum(1),1,atol=1e-6)
    def test_online_all_six_resume_and_tamper(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp, patch.object(p.al,'make_model',tiny_factory):
            root=Path(tmp); paths=[]
            for i in range(200):
                f=root/f'{i}.png'; Image.fromarray(np.random.default_rng(i).integers(0,255,(12,12,3),dtype=np.uint8)).save(f); paths.append(str(f))
            tr=Manifest(tuple(paths),np.arange(200)%8); va=Manifest(tuple(paths[:24]),np.arange(24)%8)
            from dataclasses import replace
            md=replace(tr,morphology=np.random.default_rng(7).normal(size=(200,30)).astype(np.float32)); mv=replace(va,morphology=md.morphology[:24])
            data=dict(rgb=(tr,va),morph=(md,mv)); cfg=dict(backend='timm',pretrained=False,epochs=1,patience=1,batch_size=8,pool_batch_size=32,lr=.0002,weight_decay=.0001,image_size=8,deterministic=False,bag_sizes=[8],bag_rates=[.125],bag_repetitions=2,candidate_multiplier=3)
            context={'rms_provenance':p.rms.provenance()}; initial=p.base.initial_ids(len(tr),42); out=root/'out'; device=torch.device('cpu')
            # Actual pinned author code with subprocess/CUDA transfer mocked only in CPU test.
            with patch.object(p.rms.subprocess,'run',side_effect=cpu_worker) as mock:
                for v in p.ARCHS: p.train_model(p.warm_path(out,42,v),v,initial,42,2,cfg,context,{'kind':'shared_random_initial'},data,device)
                for bs in ([5],[5,10]):
                    for method in p.METHODS:
                        for v in p.ARCHS:p.run_trajectory(out,42,v,method,bs,initial,cfg,context,data,device)
                p.summarize(out)
                self.assertEqual(mock.call_count,6)
                self.assertEqual(len(list(out.glob('**/result.json'))),19)
                self.assertEqual(len(list(out.glob('**/acquisition.json'))),12)
                self.assertEqual(len(list(out.glob('**/selector/result.json'))),4)
                for method in p.METHODS:
                    for v in p.ARCHS:
                        a=p.read(p.stage(out,42,method,v,5)/'acquisition.json'); b=p.read(p.stage(out,42,method,v,10)/'acquisition.json')
                        self.assertEqual(b['labeled_indices'][:10],a['labeled_indices']);self.assertEqual(a['labeled_indices'][:4],initial)
                        self.assertEqual(len(b['labeled_indices']),20)
                        self.assertEqual(p.read(p.stage(out,42,method,v,10)/'target_rgb/result.json')['metrics']['variant'],'rgb')
                with patch.object(p.al,'train_round',side_effect=AssertionError('unexpected retrain')):
                    for method in p.METHODS:
                        for v in p.ARCHS:p.run_trajectory(out,42,v,method,[5,10],initial,cfg,context,data,device)
                self.assertEqual(mock.call_count,6)
                corrupt=p.stage(out,42,'margin','rgb',5)/'pool_predictions.npz'; corrupt.write_bytes(b'bad')
                with self.assertRaises(ValueError):p.run_trajectory(out,42,'rgb','margin',[5,10],initial,cfg,context,data,device)


def audit(archive):
    with tempfile.TemporaryDirectory() as tmp,zipfile.ZipFile(archive) as z:
        root=Path(tmp); prefix='runs/pal47/rgb_margin/single_2pct/'
        for v in p.ARCHS:
            for f in ('selection.json','result.json'):
                n=prefix+v+'/seed_42/'+f; path=root/n;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(z.read(n))
        proto,cfg=p.get_protocol(root/'runs/pal47/rgb_margin');assert proto['epochs']==50 and proto['patience']==10
        print('[PASS] PAL47 actual archived reference configs and initial IDs, source fingerprints. Checkpoints not consumed.')
if __name__=='__main__':
    if len(sys.argv)>1:audit(sys.argv.pop(1))
    unittest.main()
