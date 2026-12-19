"""CPU-only isolated contract tests. Source fixtures are mocks, not original upstream."""
import sys,unittest,tempfile,subprocess
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import pal53_upstream as u
class TestPAL53(unittest.TestCase):
    def test_gradient(self):
        h=np.array([[1.,2.],[-1.,3.]],dtype="float32");z=np.array([[0.,1.,2.],[3.,2.,1.]],dtype="float32")
        g=u.gradient_embedding(h,z)
        e=np.exp(z-z.max(1,keepdims=True));p=e/e.sum(1,keepdims=True);c=np.eye(3)[z.argmax(1)]-p
        np.testing.assert_allclose(g,(c[:,:,None]*h[:,None,:]).reshape(2,6),rtol=1e-6,atol=1e-7)
    def test_query_contract(self):
        ids=np.array([10,14,23,36,45]);h=np.arange(10,dtype=np.float32).reshape(5,2);z=np.zeros((5,8))
        with patch.object(u,"badge_init",return_value=([1,2],{})):
            q,_=u.select("BADGE",ids,h,z,np.array([14]),2,45);self.assertEqual(q,[23,36])
        with patch.object(u,"core_init",return_value=([0,3],{})):
            q,_=u.select("CoreSet",ids,h,z,np.array([14]),2,45);self.assertEqual(q,[10,36])
        with patch.object(u,"core_init",return_value=([1,3],{})):
            with self.assertRaises(RuntimeError):u.select("CoreSet",ids,h,z,np.array([14]),2,45)
        with patch.object(u,"badge_init",return_value=([1,1],{})):
            with self.assertRaises(RuntimeError):u.select("BADGE",ids,h,z,np.array([14]),2,45)
    def test_mock_author_function_ast(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);(root/"query_strategies").mkdir()
            (root/"query_strategies/badge_sampling.py").write_text("import unavailable_training_stack\ndef init_centers(X,K):\n    return list(np.argsort(np.linalg.norm(X,axis=1))[-K:])\nclass BadgeSampling: pass\n")
            with patch.dict(u.REPOS,{"badge":("JordanAsh/badge",root)}):
                q,d=u.badge_init(np.ones((4,2)),np.zeros((4,8)),2)
                self.assertEqual(len(q),2);self.assertEqual(d["gradient_shape"],[4,16])
    def test_remote(self):
        self.assertEqual(u.remote_name("git@github.com:JordanAsh/badge.git"),"jordanash/badge")
        self.assertNotEqual(u.remote_name("https://other.com/JordanAsh/badge.git"),"jordanash/badge")
    def test_nonfinite(self):
        with self.assertRaises(RuntimeError):u.gradient_embedding(np.array([[float("nan")]]),np.zeros((1,2)))
if __name__=="__main__":unittest.main()
