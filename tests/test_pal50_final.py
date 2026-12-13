"""CPU fixture: real common trainer + Fisher; mocked author selector adapters only."""
import ast,csv,sys,tempfile,unittest,subprocess
from pathlib import Path
from unittest.mock import patch
from dataclasses import replace
import numpy as np
import torch
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src'),str(ROOT/'tests')]
import run_pal50_final as p
from torch import nn
class Tiny(nn.Module):
    def __init__(self):
        super().__init__();self.proj=nn.Linear(3,2048);self.fc=nn.Linear(2048,8)
    def forward_features(self,x):return self.proj(x.mean((2,3)))
    def forward_head(self,z,pre_logits=False):return z if pre_logits else self.fc(z)
    def forward(self,x):return self.fc(self.forward_features(x))
def factory(backend,pretrained=True,morphology=False):
    from morphology.model import MorphologyFusion
    m=Tiny();return MorphologyFusion(m) if morphology else m
from al.data import Manifest

RMS_PROV={'fixture':True}; GEO={'fixture':'geometry'}; TAILOR={'fixture':'tailor'}

def rms(logits,pool,count,seed,batch):
    prob=torch.from_numpy(logits).softmax(1).numpy();selected=p.a.al.select_indices('margin',pool,count,prob,None,seed)
    return selected,dict(provenance=RMS_PROV,pool_size=len(pool),selected_count=count,seed=seed,batch_size=batch,logits_sha256=p.a.array_sha(logits),pool_sha256=p.a.array_sha(pool),selected_indices=selected.tolist(),selection_seconds=0.)

def native(model,tr,previous,k,method,args,tf,device,seed,round_i):
    pool=p.a.al.complement(len(tr),previous);selected=p.a.al.select_indices('random',pool,k,None,None,seed+10007*round_i)
    if method in (p.g.UH,p.g.TC):args.upstream_geometry_diagnostics=dict(provenance=GEO)
    if method==p.t.METHOD:
        arms=np.arange(k)%len(p.t.ARMS);w=p.t.class_weights(tr.labels[previous]);after,counts=p.t.audit_update(args.tailor_alpha,arms,tr.labels[selected]);args.tailor_record=dict(version=p.t.VERSION,arms=list(p.t.ARMS),gamma=p.t.GAMMA,provenance=TAILOR,queried_indices=selected.tolist(),arm_indices=arms.tolist(),class_weights=w.tolist(),stats_before=args.tailor_alpha.tolist(),stats_after=after.tolist(),arm_class_counts=counts.tolist())
    return selected

class Test(unittest.TestCase):
    def test_locked_config(self):
        lock=p.read(p.LOCK);self.assertEqual(lock['params'],p.b.PARAMS);self.assertEqual(lock['seeds'],list(p.SEEDS));self.assertEqual(len(p.ALL),11)
        self.assertEqual(p.PROPOSED['MQAL-Full'],('morph_only','true_morph','fisher'));self.assertEqual(p.PROPOSED['MQAL-Lite'],('morph_only','rgb','fisher'))
        for f in (p.LOCK.with_name('run_pal50_final.py'),p.LOCK.with_name('evaluate_pal50_final_test.py')):ast.parse(f.read_text(),feature_version=(3,9))
    def test_shared_online_resume(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp,patch.object(p.a.al,'make_model',factory),patch.object(p.a.rms,'query',side_effect=rms),patch.object(p.a.al,'acquire',side_effect=native),patch.object(p.t,'provenance',return_value=TAILOR):
            root=Path(tmp);paths=[]
            for i in range(400):
                f=root/f'{i}.png';Image.fromarray(np.random.default_rng(i).integers(0,255,(12,12,3),dtype=np.uint8)).save(f);paths.append(str(f))
            tr=Manifest(tuple(paths),np.arange(400)%8);va=Manifest(tuple(paths[:24]),np.arange(24)%8);md=replace(tr,morphology=np.random.default_rng(7).normal(size=(400,30)).astype(np.float32));mv=replace(va,morphology=md.morphology[:24]);data=dict(rgb=(tr,va),morph=(md,mv))
            cfg=dict(backend='timm',pretrained=False,epochs=1,patience=1,batch_size=8,pool_batch_size=32,lr=.0002,weight_decay=.0001,image_size=8,deterministic=False,bag_sizes=[8],bag_rates=[.125],bag_repetitions=2,candidate_multiplier=3)
            ctx={'rms_provenance':RMS_PROV,'upstream':{p.g.UH:GEO,p.g.TC:GEO,p.t.METHOD:TAILOR,p.a.rms.METHOD:RMS_PROV}};seed=45;initial=p.a.base.initial_ids(400,seed);out=root/'runs';out.mkdir();sr=out/'seed_45';device=torch.device('cpu')
            # Synthetic fixture uses smaller proxy bag sizes, same code/selection logic.
            with patch.object(p.b,'PARAMS',dict(p.b.PARAMS,dimension=8,block=3,sizes=[8],rates=[.125],repetitions=2)):
                for case in p.ALL:p.trajectory(sr,case,seed,initial,[5,10],cfg,ctx,data,device)
                p.summarize(out);rows=list(csv.DictReader((out/'summary.csv').open()));self.assertEqual(len(rows),22)
                for case in p.ALL:
                    rr=[x for x in rows if x['method']==case];p5=Path(rr[0]['result_path']);p10=Path(rr[1]['result_path']);self.assertEqual(p.read(p5/'selection.json')['labeled_indices'][:len(initial)],initial);self.assertEqual(p.read(p10/'selection.json')['labeled_indices'][:20],p.read(p5/'selection.json')['labeled_indices'])
                self.assertEqual(len({r['result_path'] for r in rows if r['method'] in ('MQAL-Lite','MQAL-Full','Full-RMS','Full-Binary') and r['label_pct']=='5'}),1)
                x=p.read(sr/'MQAL-Full/single_10pct/acquisition.json');y=p.read(sr/'Full-Binary/single_10pct/acquisition.json');self.assertEqual(x['classification_indices'],y['classification_indices']);self.assertEqual(len(x['quantification_indices']),5)
                self.assertEqual(x['metadata']['seed'],45);self.assertEqual(p.read(sr/'MQAL-Full/single_10pct/target_rgb/result.json')['config']['round_seed'],300048)
                with patch.object(p.a.al,'train_round',side_effect=AssertionError('retrain')),patch.object(p.b,'infer_projected',side_effect=AssertionError('re-infer')):
                    for case in p.ALL:p.trajectory(sr,case,seed,initial,[5,10],cfg,ctx,data,device)
                for case in p.ALL:p.trajectory(sr,case,seed,initial,[5,10,20,30,40],cfg,ctx,data,device)
                p.summarize(out)
                with (out/'summary.csv').open() as f:full=list(csv.DictReader(f))
                self.assertEqual(len(full),55);self.assertEqual(len(list(sr.rglob('result.json'))),69)
                for case in p.ALL:
                    rs=[x for x in full if x['method']==case];prev=initial
                    for r in rs:
                        ids=p.read(Path(r['result_path'])/'selection.json')['labeled_indices'];self.assertEqual(ids[:len(prev)],prev);self.assertEqual(len(ids),round(400*int(r['label_pct'])/100));prev=ids
                from report_pal50_final import summarize
                with (out/'integrated.csv').open() as f:ss,cc=summarize(list(csv.DictReader(f)),'val')
                self.assertTrue(all(x['status']=='incomplete_not_ranked' for x in ss))
                with patch.object(p.a.al,'acquire',side_effect=subprocess.CalledProcessError(1,['fixture'])):
                    z=p.trajectory(out/'failure_fixture','TypiClust',seed,initial,[5,10],cfg,ctx,data,device);self.assertEqual(z,[]);self.assertTrue((out/'failure_fixture/TypiClust/single_5pct/failure.json').exists())
if __name__=='__main__':unittest.main()
