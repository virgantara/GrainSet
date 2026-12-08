#!/usr/bin/env python3
"""Call original selectors. GrainSet-specific feature/dataset adapters only."""
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from al.upstream_geometry import UH, TC, TM, provenance


def run(method,tmp):
    info=provenance(method)
    base=(ROOT/'external'/info['repository']/'deep-al').resolve()
    sys.path.insert(0,str(base))
    with np.load(tmp/'input.npz',allow_pickle=False) as f:
        logits,l,u=(f[k] for k in ('logits','labeled','pool'))
        count=int(f['count']); seed=int(f['seed']); radius=float(f['radius']); temp=float(f['temperature'])
    np.random.seed(seed % 2**32)
    if method in (TC,TM):
        import faiss
        if not hasattr(faiss,'index_cpu_to_all_gpus') or faiss.get_num_gpus()<1:
            raise RuntimeError('Original TypiClust requires FAISS GPU. No sklearn or CPU fallback.')
        from pycls.al.typiclust import TypiClust
        from pycls.datasets.utils import features
        # Register the GrainSet feature file in the authors' loader; their
        # normalization, kmeans, FAISS typicality, and select_samples are used.
        features.DATASET_FEATURES_DICT['train']['GRAINSET']=str(tmp/'features.npy')
        original=Path(sys.modules[TypiClust.__module__].__file__).resolve()
        if original!=base/'pycls/al/typiclust.py': raise RuntimeError('Unexpected TypiClust import')
        print(f'[UPSTREAM TypiClust] executing {original}',flush=True)
        cfg={'DATASET':{'NAME':'GRAINSET'},'RNG_SEED':seed}
        selector=TypiClust(cfg,l,u,count,is_scan=False)
        # Deliberately no cluster-exhaustion fix: changes to the algorithm must
        # be a separate adaptation, not silently included in this baseline.
        selected,remaining=selector.select_samples()
    elif method==UH:
        import torch
        from torch.utils.data import Dataset,DataLoader
        if not torch.cuda.is_available(): raise RuntimeError('Original UHerding requires CUDA:0')
        torch.cuda.set_device(0)
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        from pycls.al.uherding import UHerding
        original=Path(sys.modules[UHerding.__module__].__file__).resolve()
        if original!=base/'pycls/al/uherding.py': raise RuntimeError('Unexpected UHerding import')
        z=np.load(tmp/'features.npy',allow_pickle=False)
        # The original class expects its own model output dictionary and loader.
        # Supply actual precomputed GrainSet logits/features via index lookup.
        # No true labels are exposed to the selector.
        class IndexRows(Dataset):
            def __init__(self,ids): self.ids=np.asarray(ids); self.no_aug=True
            def __len__(self): return len(self.ids)
            def __getitem__(self,i): return int(self.ids[i]),0
        class DataObject:
            def getSequentialDataLoader(self,indexes,batch_size,data):
                return DataLoader(IndexRows(indexes),batch_size=batch_size,shuffle=False,num_workers=0)
        class CachedClassifier(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.register_buffer('z',torch.from_numpy(z)); self.register_buffer('logits',torch.from_numpy(logits))
            def forward(self,x,y=None): return {'features':self.z[x.long()], 'preds':self.logits[x.long()]}
        class Config(dict):
            __getattr__=dict.__getitem__
        cfg=Config(DATASET={'NAME':'GRAINSET'},RNG_SEED=seed,EXP_DIR=str(tmp),NUM_GPUS=1,
                   TRAIN=SimpleNamespace(BATCH_SIZE=128),ACTIVE_LEARNING=SimpleNamespace(
                   UNC_TRANS_FN='identity',SAMPLING_FN='uherding_margin',NORMALIZE=True,
                   ADAPTIVE_DELTA=radius==0,UNC_FEATURE='classifier',FEATURE='classifier',TEMP=temp),
                   COVERAGE_PATH=str(tmp/'coverage.pkl'),UNCERTAINTY_PATH=str(tmp/'uncertainty.pkl'),
                   INDICES_PATH=str(tmp/'indices.pkl'),LOGIT_PATH=str(tmp/'logits.pkl'))
        print(f'[UPSTREAM UHerding] executing {original}',flush=True)
        selector=UHerding(cfg,l,u,count,radius if radius>0 else 1.,CachedClassifier(),weighted=False,
                         dataObj=DataObject(),dataset=IndexRows(np.arange(len(z))),kernel='rbf',device='cuda',permute=True)
        selected,remaining=selector.select_samples(); radius=selector.delta
    else: raise ValueError(method)
    np.savez(tmp/'output.npz',selected=np.asarray(selected,dtype=np.int64),remaining=np.asarray(remaining,dtype=np.int64),radius=radius)

if __name__=='__main__': run(sys.argv[1],Path(sys.argv[2]))
