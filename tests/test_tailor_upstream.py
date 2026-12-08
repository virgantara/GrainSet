"""Tests actual upstream selector. --test-only-stubs substitutes only optional
logging and unused SMI imports for environments missing these packages.
Production worker never creates stubs; install real dependencies for real runs.
"""
import os,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from al import tailor_upstream as tu, upstream_geometry as geo
ALLOW_STUBS='--test-only-stubs' in sys.argv
if ALLOW_STUBS: sys.argv.remove('--test-only-stubs')

class UpstreamTests(unittest.TestCase):
    def test_provenance(self):
        self.assertEqual(tu.provenance()['recorded_commit'],'8a23e1407ea077cb4b4049ab0146d7ae15c370c0')
        self.assertTrue(geo.provenance(geo.UH)['upstream_selector_unmodified'])
        self.assertTrue(geo.provenance(geo.TC)['upstream_selector_unmodified'])
    def test_original_rounds(self):
        rng=np.random.default_rng(7); n=150
        y=np.r_[np.zeros(90,dtype=int),np.arange(60)%8]; z=rng.normal(size=(n,24)).astype('float32'); p=rng.dirichlet(np.ones(8),n).astype('float32')
        l=np.r_[np.arange(10),90+np.arange(8)]; alpha=tu.initial_state()
        with tempfile.TemporaryDirectory() as tmp:
            env=os.environ.copy()
            if ALLOW_STUBS:
                # Disabled log only, SMI deliberately absent from active portfolio.
                Path(tmp,'wandb.py').write_text('def init(*a,**kw): pass\ndef finish(*a,**kw): pass\ndef log(*a,**kw): pass\n')
                Path(tmp,'submodlib.py').write_text('def __getattr__(name): raise RuntimeError("SMI must never execute in this test")\n')
                env['PYTHONPATH']=tmp+os.pathsep+env.get('PYTHONPATH','')
                print('[TEST ONLY] W&B disabled stub; unused SMI import stub. Original selection and arms untouched.',flush=True)
            with patch.dict(os.environ,env,clear=True):
                for i,count in enumerate((12,18)):
                    chosen,actions,w,after,counts,source=tu.query(p,z,y,l,alpha,count,42+i)
                    assert len(chosen)==count and not set(chosen)&set(l)
                    np.testing.assert_array_equal(tu.query(p,z,y,l,alpha,count,42+i)[0],chosen)
                    if i==0: self.assertLess(w[0],0)
                    rec=dict(version=tu.VERSION,arms=list(tu.ARMS),gamma=.9,provenance=source,queried_indices=chosen.tolist(),arm_indices=actions.tolist(),class_weights=w.tolist(),stats_before=alpha.tolist(),stats_after=after.tolist(),arm_class_counts=counts.tolist())
                    np.testing.assert_allclose(tu.validate_record(rec,chosen.tolist(),alpha,y[chosen],w,.9),after)
                    rec['stats_after'][0][0][0]+=1
                    with self.assertRaises(AssertionError): tu.validate_record(rec,chosen.tolist(),alpha,y[chosen],w,.9)
                    alpha=after; l=np.r_[l,chosen]
    def test_geometry_input_guard(self):
        with self.assertRaises(ValueError): geo.query(geo.TC,np.zeros((10,4)),None,[0],[*range(1,10)],2,42)

if __name__=='__main__': unittest.main()
