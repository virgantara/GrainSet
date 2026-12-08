"""CPU smoke test; synthetic images, torchvision fallback, no pretrained download."""
import sys,tempfile,unittest,json,csv
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image,ImageDraw
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from morphology.features import extract
from morphology.cache import build,attach,digest
from al.data import Manifest,UnlabeledDataset,make_transforms
from al.engine import make_model,make_loader,inference
from train_al import run_single,single_settings,single_init_indices

class TypiClustPAL(unittest.TestCase):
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
            with Image.open(manifests['train'].paths[0]) as im:
                v,mask=extract(np.array(im)); self.assertEqual(v.shape,(30,)); self.assertGreater(mask.sum(),100)
            cache=root/'morph.npz'; build(data,manifests,cache); m=attach(data,manifests,cache)
            self.assertEqual(m['train'].morphology.shape,(100,30)); self.assertTrue(np.isfinite(m['train'].morphology).all())
            np.testing.assert_allclose(m['train'].morphology.mean(0),0,atol=1e-5)
            train,val,test=(m[s] for s in ('train','val','test')); tf,ev=make_transforms(64)
            ds=UnlabeledDataset(train.paths,[0,1],ev,train.morphology)
            model=make_model('torchvision',False,morphology=True)
            i,y,p,f=inference(model,make_loader(ds,2,0),torch.device('cpu'),True)
            self.assertEqual(len(y),0); self.assertEqual(f.shape,(2,2112)); self.assertEqual(p.shape,(2,8))
            rgb=make_model('torchvision',False); self.assertEqual(sum(p.numel() for p in model.parameters())-sum(p.numel() for p in rgb.parameters()),13120)
            del model,rgb
            args=SimpleNamespace(data_root=str(data),backend='torchvision',pretrained=False,epochs=1,patience=1,batch_size=5,pool_batch_size=16,lr=2e-4,weight_decay=1e-4,image_size=64,candidate_multiplier=3,deterministic=True,start_pct=2,max_pct=50,step_pct=2,bag_repetitions=1,bag_sizes=[8],bag_rates=[.25],single_pct=2,single_initial_pct=2,continue_from_pct=None,single_eval_test=False,workers=0,morphology_cache=str(cache),morphology_digest=digest(cache),baseline_reference=str(root/'baseline'),replay_selection=False)
            initial=single_init_indices(100,42,2); ids=single_init_indices(100,42,5)
            for method in ('random','margin'):
                stage=root/'baseline'/'single_5pct'/method/'seed_42'; stage.mkdir(parents=True)
                cfg=single_settings(args); cfg.pop('morphology'); cfg.update(single_pct=5,continue_from_pct=None)
                (stage/'result.json').write_text(json.dumps({'config':cfg,'metrics':{}}))
                (stage/'selection.json').write_text(json.dumps(dict(method=method,seed=42,initial_indices=initial,labeled_indices=ids,continued_from_pct=None)))
                with (stage/'labeled_samples.csv').open('w',newline='') as f:
                    w=csv.writer(f);w.writerow(['index','path','revealed_label']);w.writerows((i,train.paths[i],int(train.labels[i])) for i in ids)
            output=root/'proposed'; device=torch.device('cpu')
            run_single('random',42,train,val,test,args,device,tf,ev,output/'single_2pct')
            args.single_pct=5; args.continue_from_pct=2
            args.typiclust_max_clusters=5; args.typiclust_threads=2
            for method in ('typiclust_classifier','typiclust_morphology'):
                args.methods=[method]
                run_single(method,42,train,val,test,args,device,tf,ev,output/'single_5pct')
                stage=output/'single_5pct'/method/'seed_42'
                sel=json.loads((stage/'selection.json').read_text())
                self.assertEqual(len(sel['labeled_indices']),5)
                self.assertTrue(set(initial)<=set(sel['labeled_indices']))
                self.assertEqual(len(set(sel['labeled_indices'])),5)
                diag=json.loads((stage/'acquisition_diagnostics.json').read_text())
                self.assertEqual(diag['feature_dim'],30 if method.endswith('morphology') else 2112)
                self.assertTrue((stage/'val_predictions.npz').is_file())
                run_single(method,42,train,val,test,args,device,tf,ev,output/'single_5pct')

    def test_typicality_and_exhaustion(self):
        from al.typiclust import select_from_clusters, query
        x=np.array([[0.], [10.], [10.1], [10.2], [14.], [20.], [20.1]],dtype='f')
        ids,stats=select_from_clusters(x,np.array([0,1,1,1,1,2,2]),1,6,min_size=0)
        self.assertEqual(ids[0],2)
        self.assertEqual(set(ids),set(range(1,7)))
        ids,stats=select_from_clusters(x,np.array([0,1,1,1,1,2,2]),1,6,min_size=5)
        self.assertEqual(stats['small_cluster_fallback_picks'],6)
        rng=np.random.default_rng(2); u=rng.normal(size=(100,30)); l=rng.normal(size=(10,30))
        ids,stats=query(u,l,75,max_clusters=5,threads=2)
        ids2,_=query(u,l,75,max_clusters=5,threads=2)
        np.testing.assert_array_equal(ids,ids2)
        self.assertEqual(len(set(ids)),75)

    def test_objective(self):
        from al.uherding import query
        rng=np.random.default_rng(9)
        x=rng.normal(size=(60,12)).astype('f'); l=rng.normal(size=(7,12)).astype('f')
        p=rng.dirichlet(np.ones(8),60).astype('f')
        ids,stats=query(p,x,l,12,radius=.9,lazy_batch=4)
        x/=np.linalg.norm(x,axis=1,keepdims=True); l/=np.linalg.norm(l,axis=1,keepdims=True)
        k=np.exp(-((x[:,None]-x[None,:])**2).sum(2)/.9**2)
        c=np.exp(-((l[:,None]-x[None,:])**2).sum(2)/.9**2).max(0)
        sp=np.sort(p,axis=1); u=1-sp[:,-1]+sp[:,-2]; expected=[]
        for _ in range(12):
            g=(np.maximum(k-c,0)*u).sum(1); g[expected]=-np.inf
            j=g.argmax(); expected.append(j); c=np.maximum(c,k[j])
        np.testing.assert_array_equal(ids,expected)
        ids,stats=query(p,x,l,12,radius=0,lazy_batch=4)
        self.assertEqual(len(set(ids)),12); self.assertGreater(stats['radius'],0)

if __name__=='__main__': unittest.main()
