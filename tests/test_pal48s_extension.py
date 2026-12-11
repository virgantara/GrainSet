#!/usr/bin/env python3
"""Offline archive audit and CPU-only integration test of the actual switching runner."""
import sys, tempfile, unittest, zipfile, ast, csv
from pathlib import Path
from unittest.mock import patch
from dataclasses import replace
import numpy as np
import torch
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src'),str(ROOT/'tests')]
import run_pal48s as s
from test_pal47 import tiny_factory
from test_oo4al_upstream import cpu_worker
from al.data import Manifest

def audit(archive):
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(archive) as z:
        source=Path(tmp)/'runs/pal48a'
        for name in z.namelist():
            if name.startswith(('runs/pal48a/warmup/seed_42/morph_only/', 'runs/pal48a/seed_42/margin/morph_only/single_5pct/', 'runs/pal48a/seed_42/oo4al_upstream_rankedms/morph_only/single_5pct/')) and not name.endswith('/'):
                path=Path(tmp)/name; path.parent.mkdir(parents=True,exist_ok=True); path.write_bytes(z.read(name))
        cfg=s.read(s.a.warm_path(source,42,'morph_only')/'result.json')['config']; ctx=cfg['context']; proto={k:cfg[k] for k in s.a.base.KEYS}; proto['patience']=10
        for f,h in ctx['code_sha256'].items():s.a.cr.verify_hash(ROOT/f,h)
        assert s.a.rms.provenance()==ctx['rms_provenance']
        src=s.sources(source,42,24767,proto,ctx,('margin',s.RMS),archive=True)
        for method,v in src.items():
            assert len(v['ids'])==1238 and len(v['query']['queried_indices'])==743
            print('[PASS] actual archive',method,'5% F1',v['target']['metrics']['val_macro_f1'],'ordered IDs, pool, fingerprints; checkpoint bytes unavailable')
        try:s.sources(source,42,24767,proto,ctx,('margin',s.RMS))
        except ValueError:print('[PASS] production validation rejects absent checkpoints')
        else:raise AssertionError('Absent checkpoint accepted')

class Switch(unittest.TestCase):
    def test_six_cases_resume_and_tamper(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp, patch.object(s.a.al,'make_model',tiny_factory), patch.object(s.a.rms.subprocess,'run',side_effect=cpu_worker):
            root=Path(tmp); paths=[]
            for i in range(200):
                f=root/f'{i}.png'; Image.fromarray(np.random.default_rng(i).integers(0,255,(12,12,3),dtype=np.uint8)).save(f); paths.append(str(f))
            tr=Manifest(tuple(paths),np.arange(200)%8); va=Manifest(tuple(paths[:24]),np.arange(24)%8)
            md=replace(tr,morphology=np.random.default_rng(7).normal(size=(200,30)).astype(np.float32)); mv=replace(va,morphology=md.morphology[:24])
            data=dict(rgb=(tr,va),morph=(md,mv)); cfg=dict(backend='timm',pretrained=False,epochs=1,patience=1,batch_size=8,pool_batch_size=32,lr=.0002,weight_decay=.0001,image_size=8,deterministic=False,bag_sizes=[8],bag_rates=[.125],bag_repetitions=2,candidate_multiplier=3)
            ctx={'rms_provenance':s.a.rms.provenance()}; initial=s.a.base.initial_ids(len(tr),42); source=root/'a'; out=root/'s'; device=torch.device('cpu')
            s.a.train_model(s.a.warm_path(source,42,'morph_only'),'morph_only',initial,42,2,cfg,ctx,{'kind':'shared_random_initial'},data,device)
            for method in ('margin',s.RMS):s.a.run_trajectory(source,42,'morph_only',method,[5],initial,cfg,ctx,data,device)
            src=s.sources(source,42,200,cfg,ctx,('margin',s.RMS)); original={p:p.read_bytes() for p in source.rglob('*.json')}
            for case in s.CASES:s.execute(out,42,case,src,cfg,ctx,data,device)
            s.summarize(out,42,src)
            self.assertEqual(len(list(out.glob('**/result.json'))),8); self.assertEqual(len(list(out.glob('**/acquisition.json'))),6)
            self.assertEqual(len(list(csv.DictReader((out/'integrated.csv').read_text().splitlines()))),6)
            self.assertEqual(len(list(csv.DictReader((out/'summary.csv').read_text().splitlines()))),12)
            for case,(first,variant,method) in s.CASES.items():
                q=s.read(s.branch(out,42,case)/'acquisition.json');self.assertEqual(q['labeled_indices'][:10],src[first]['ids']);self.assertEqual(len(q['labeled_indices']),20)
                self.assertEqual(q['metadata']['acquisition_model'],variant);self.assertEqual(q['metadata']['method'],method)
                self.assertEqual(s.read(s.branch(out,42,case)/'target_rgb/result.json')['metrics']['variant'],'rgb')
            import run_pal48s_extension as e
            ext=root/'extension'
            infos={c:e.parent10(out,c,src,cfg,ctx,200) for c in e.CASES}
            before={p:p.read_bytes() for folder in (source,out) for p in folder.rglob('*.json')}
            for c in e.CASES:e.execute(ext,c,infos[c],cfg,data,device,[20,30,40])
            e.summarize(ext,infos,cfg,200)
            self.assertEqual(len(list(ext.rglob('result.json'))),12)
            self.assertEqual(len(list(ext.rglob('acquisition.json'))),9)
            self.assertEqual(len(list(csv.DictReader((ext/'summary.csv').read_text().splitlines()))),15)
            self.assertEqual(len(list(csv.DictReader((ext/'integrated.csv').read_text().splitlines()))),12)
            for c in e.CASES:
                q=e.read(ext/c/'single_40pct/acquisition.json'); self.assertEqual(q['labeled_indices'][:20],infos[c]['query']['labeled_indices']); self.assertEqual(len(q['labeled_indices']),80)
            with patch.object(s.a.al,'train_round',side_effect=AssertionError('retraining')),patch.object(s.a,'infer_pool',side_effect=AssertionError('requery')):
                for c in e.CASES:e.execute(ext,c,infos[c],cfg,data,device,[20,30,40])
            for p,b in before.items():self.assertEqual(p.read_bytes(),b)
            (ext/'S01/single_20pct/pool_predictions.npz').write_bytes(b'bad')
            with self.assertRaises(ValueError):e.execute(ext,'S01',infos['S01'],cfg,data,device,[20])

if __name__=='__main__':
    ast.parse((ROOT/'scripts/run_pal48s_extension.py').read_text(),feature_version=(3,9)); unittest.main()
