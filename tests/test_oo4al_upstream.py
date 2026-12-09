"""CPU-only test harness. CUDA transfer mocked ONLY here; production requires GPU."""
import sys, unittest, tempfile, json, hashlib
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))
from al import oo4al_upstream as oo
# In production these namespaces are isolated by the worker process.
# Temporarily isolate them here to exercise author functions on CPU.
_oldpath=list(sys.path)
_names=lambda: [k for k in sys.modules if k.split('.')[0] in ('utils','models','data')]
_saved={k:sys.modules.pop(k) for k in _names()}
try:
    sys.path[:]=[p for p in sys.path if p != str(ROOT/'src')]
    import oo4al_upstream_worker as worker
finally:
    for k in _names(): sys.modules.pop(k)
    sys.modules.update(_saved)
    sys.path[:]=_oldpath


def cpu_worker(cmd, **kwargs):
    # Test the actual author code, not a substitute score implementation.
    p=Path(cmd[-1]); f=np.load(p/'input.npz',allow_pickle=False)
    with patch.object(torch.Tensor,'cuda',lambda self,*a,**k:self):
        order, selected=worker.select(f['logits'],int(f['count']),int(f['seed']),int(f['batch_size']))
    f.close()
    np.savez(p/'output.npz',order=order,selected=selected)


class Tests(unittest.TestCase):
    def test_provenance(self):
        self.assertEqual(oo.provenance()['recorded_commit'],'e28f8f33749492d30ace689a2d5cf1fe7e75cc97')
    def test_actual_author_and_mapping(self):
        x=np.random.default_rng(42).normal(size=(137,8)).astype(np.float32)
        pool=np.arange(137)*3+2
        with patch.object(oo.subprocess,'run',cpu_worker):
            ids,d=oo.query(x,pool,15,42,32)
        with patch.object(torch.Tensor,'cuda',lambda self,*a,**k:self):
            order, selected=worker.select(x,15,42,32)
        np.testing.assert_array_equal(ids,pool[selected]); self.assertEqual(d['selected_indices'],ids.tolist())
        self.assertEqual(d['pool_size'],137)
        # Independent formula oracle only for test, not production.
        p=torch.from_numpy(x).sort(dim=1,descending=True).values.softmax(1)
        scores=((p[:,:-1]-p[:,1:])/torch.arange(1,8)).sum(1).numpy()
        np.testing.assert_array_equal(selected,np.argsort(scores)[:15])
    def test_input_guard(self):
        with self.assertRaises(ValueError): oo.query(np.zeros((9,8)),np.arange(10),2,42,4)
        with self.assertRaises(ValueError): oo.query(np.zeros((10,8)),np.zeros(10),2,42,4)
        with self.assertRaises(ValueError): oo.query(np.full((10,8),np.nan),np.arange(10),2,42,4)
    def test_lineage(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); parent=root/'single_2pct/random/seed_42';parent.mkdir(parents=True)
            (parent/'selection.json').write_text(json.dumps(dict(method='random',seed=42,labeled_indices=[0,1])))
            pool=np.arange(2,100,dtype=np.int64)
            with patch.object(oo.subprocess,'run',cpu_worker):
                ids,diag=oo.query(np.random.default_rng(42).normal(size=(98,8)),pool,3,42,16)
            s=dict(method=oo.METHOD,seed=42,initial_indices=[0,1],continued_from_pct=2,previous_labeled_count=2,labeled_indices=[0,1]+ids.tolist(),queried_indices=ids.tolist(),upstream_acquisition=diag)
            oo.validate_selection(s,root/'single_5pct',100,[0,1],42,2,5)
            s['upstream_acquisition']['pool_sha256']='invalid'
            with self.assertRaises(ValueError): oo.validate_selection(s,root/'single_5pct',100,[0,1],42,2,5)
if __name__=='__main__': unittest.main()
