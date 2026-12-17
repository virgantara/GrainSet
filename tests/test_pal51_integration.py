"""Optional CPU integration with the project's common trainer and mocked RMS adapter.
Run in GrainSet env; verifies lineage, resume, real Fisher and gate paths, not CUDA author execution.
"""
import csv,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from dataclasses import replace
import numpy as np
import torch
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src'),str(ROOT/'tests')]
import run_pal51 as d
from test_pal50_final import factory,rms,RMS_PROV
from al.data import Manifest
class Integration(unittest.TestCase):
    def test_adaptive_trajectory_resume(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp,patch.object(d.a.al,'make_model',factory),patch.object(d.a.rms,'query',side_effect=rms),patch.object(d,'GATE_THRESHOLD_PP',100.):
            root=Path(tmp);paths=[]
            for i in range(800):
                f=root/f'{i}.png';Image.fromarray(np.random.default_rng(i).integers(0,255,(12,12,3),dtype=np.uint8)).save(f);paths.append(str(f))
            tr=Manifest(tuple(paths),np.arange(800)%8)
            va=Manifest(tuple(paths[:24]),np.arange(24)%8)
            md=replace(tr,morphology=np.random.default_rng(7).normal(size=(800,30)).astype(np.float32))
            mv=replace(va,morphology=md.morphology[:24])
            data=dict(rgb=(tr,va),morph=(md,mv))
            cfg=dict(backend='timm',pretrained=False,epochs=1,patience=1,batch_size=8,pool_batch_size=32,lr=.0002,weight_decay=.0001,image_size=8,deterministic=False,bag_sizes=[8],bag_rates=[.125],bag_repetitions=2,candidate_multiplier=3)
            ctx={'rms_provenance':RMS_PROV};seed=51;initial=list(range(16));out=root/'runs';sr=out/'seed_51';device=torch.device('cpu')
            cases=('Full-RMS','MQAL-Full','MQAL-AdaptiveQ','AMQAL')
            params=dict(d.b.PARAMS,dimension=8,block=3,sizes=[8],rates=[.125],repetitions=2)
            with patch.object(d.b,'PARAMS',params):
                for case in cases:d.trajectory(sr,case,seed,initial,[5,10],cfg,ctx,data,device)
                d.p.summarize(out)
                with (out/'summary.csv').open() as f:rows=list(csv.DictReader(f))
                self.assertEqual(len(rows),8)
                for case in cases:
                    records=[x for x in rows if x['method']==case];old=initial
                    for row in records:
                        target=Path(row['result_path']);ids=d.read(target/'selection.json')['labeled_indices']
                        self.assertEqual(ids[:len(old)],old);self.assertEqual(len(ids),round(800*int(row['label_pct'])/100));old=ids
                for case in ('MQAL-AdaptiveQ','AMQAL'):
                    q=d.read(sr/case/'single_10pct'/'acquisition.json')
                    self.assertEqual(len(q['diagnostics']['candidates']),3)
                    self.assertEqual(len(q['queried_indices']),40)
                self.assertTrue((sr/'shared/initial_gate/gate.json').exists())
                with patch.object(d.a.al,'train_round',side_effect=AssertionError('unexpected retraining')),patch.object(d,'infer_projected',side_effect=AssertionError('unexpected adaptive inference')):
                    for case in cases:d.trajectory(sr,case,seed,initial,[5,10],cfg,ctx,data,device)
                (sr/'MQAL-AdaptiveQ/single_10pct/adaptive_state.npz').write_bytes(b'bad')
                with self.assertRaises(ValueError):d.trajectory(sr,'MQAL-AdaptiveQ',seed,initial,[5,10],cfg,ctx,data,device)
if __name__=='__main__':unittest.main()
