"""Upstream TAILOR integration with real GrainSet training, synthetic CPU images.
Run with real wandb/submodlib installed, or use the explicitly test-only environment
used by the accompanying test log (logging and unused SMI imports only).
"""
import sys, tempfile, unittest, json, csv
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image, ImageDraw
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from al.tailor_upstream import initial_state
from al.data import Manifest, make_transforms
from train_al import run_single, single_settings, single_init_indices
from morphology.cache import build,attach,digest

# Optional faster integration check; this does not certify ResNet50 training.
if '--tiny' in sys.argv:
    sys.argv.remove('--tiny')
    import train_al
    class Tiny(torch.nn.Module):
        def __init__(self,morphology):
            super().__init__(); self.morphology=morphology
            self.net=torch.nn.Sequential(torch.nn.Linear(3+(30 if morphology else 0),24),torch.nn.GELU())
            self.head=torch.nn.Linear(24,8)
        def forward_features(self,inputs):
            if self.morphology:
                x,m=inputs; x=torch.cat((x.mean(dim=(2,3)),m),1)
            else: x=inputs.mean(dim=(2,3))
            return self.net(x)
        def forward_head(self,z,pre_logits=False): return z if pre_logits else self.head(z)
        def forward(self,x): return self.forward_head(self.forward_features(x))
    train_al.make_model=lambda backend,pretrained=True,morphology=False: Tiny(morphology)
    print('[TEST ONLY] Tiny classifier fixture; real training/selection/state code.',flush=True)

class UpstreamPipelineTests(unittest.TestCase):
    def test_pipeline(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); data=root/'rice'; data.mkdir(); manifests={}
            for split,n in [('train',100),('val',16),('test',16)]:
                paths=[]
                for i in range(n):
                    p=data/f'{split}_{i}.png'; im=Image.new('RGB',(64,64),(0,0,0)); draw=ImageDraw.Draw(im)
                    draw.ellipse((12,20,49,40+i%5),fill=(180+i%40,130,70)); im.save(p); paths.append(str(p))
                manifests[split]=Manifest(tuple(paths),np.arange(n,dtype=np.int64)%8)
            cache=root/'morph.npz'; build(data,manifests,cache); m=attach(data,manifests,cache)
            tf,ev=make_transforms(64); device=torch.device('cpu')
            initial=single_init_indices(100,42,2)
            args=SimpleNamespace(data_root=str(data),backend='torchvision',pretrained=False,epochs=1,patience=1,batch_size=5,pool_batch_size=16,lr=2e-4,weight_decay=1e-4,image_size=64,candidate_multiplier=3,deterministic=True,start_pct=2,max_pct=50,step_pct=2,bag_repetitions=1,bag_sizes=[8],bag_rates=[.25],single_pct=2,single_initial_pct=2,continue_from_pct=None,single_eval_test=False,workers=0,morphology_cache=None,baseline_reference=None,replay_selection=False,tailor_gamma=.9,methods=['random'])
            # Baseline reference fixtures, only for protocol validation.
            for budget,parent in [(5,None),(10,5)]:
                for method in ('random','margin'):
                    stage=root/'baseline'/f'single_{budget}pct'/method/'seed_42'; stage.mkdir(parents=True)
                    cfg=single_settings(args); cfg.update(single_pct=budget,continue_from_pct=parent)
                    ids=single_init_indices(100,42,budget)
                    (stage/'result.json').write_text(json.dumps({'config':cfg,'metrics':{}}))
                    (stage/'selection.json').write_text(json.dumps(dict(method=method,seed=42,initial_indices=initial,labeled_indices=ids,continued_from_pct=parent)))
                    with (stage/'labeled_samples.csv').open('w',newline='') as f:
                        w=csv.writer(f);w.writerow(['index','path','revealed_label']);w.writerows((i,manifests['train'].paths[i],int(manifests['train'].labels[i])) for i in ids)
            for architecture,source in [('rgb',manifests),('morph',m)]:
                train,val,test=(source[s] for s in ('train','val','test')); output=root/architecture
                args.single_pct=2; args.continue_from_pct=None; args.methods=['random']
                if architecture=='morph':
                    args.morphology_cache=str(cache); args.morphology_digest=digest(cache); args.baseline_reference=str(root/'baseline')
                run_single('random',42,train,val,test,args,device,tf,ev,output/'single_2pct')
                args.methods=['tailor_upstream_div']; prev=2; prev_alpha=initial_state(); prev_ids=initial
                for b in [5,10]:
                    args.single_pct=b; args.continue_from_pct=prev
                    run_single('tailor_upstream_div',42,train,val,test,args,device,tf,ev,output/f'single_{b}pct')
                    stage=output/f'single_{b}pct'/'tailor_upstream_div'/'seed_42'
                    sel=json.loads((stage/'selection.json').read_text()); rec=sel['tailor_state']
                    self.assertEqual(len(sel['labeled_indices']),b); self.assertEqual(sel['labeled_indices'],prev_ids+sel['queried_indices'])
                    np.testing.assert_allclose(rec['stats_before'],prev_alpha)
                    self.assertEqual(sum(map(sum,rec['arm_class_counts'])),b-prev)
                    self.assertTrue((stage/'tailor_arm_history.csv').exists())
                    # completed-run skip preserves canonical state and can regenerate diagnostics
                    (stage/'tailor_state.json').unlink()
                    run_single('tailor_upstream_div',42,train,val,test,args,device,tf,ev,output/f'single_{b}pct')
                    self.assertEqual(json.loads((stage/'selection.json').read_text()),sel)
                    self.assertTrue((stage/'tailor_state.json').exists())
                    prev_alpha=rec['stats_after']; prev_ids=sel['labeled_indices']; prev=b
                # Corrupt state and prove resume refuses it.
                sel['tailor_state']['stats_after'][0][0][0]+=1
                (stage/'selection.json').write_text(json.dumps(sel))
                with self.assertRaises(AssertionError):
                    run_single('tailor_upstream_div',42,train,val,test,args,device,tf,ev,output/'single_10pct')


if __name__=='__main__': unittest.main()
