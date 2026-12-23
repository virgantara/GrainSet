"""CPU unit checks; torch-dependent upstream smoke test runs in grainset-env."""
import ast,importlib.util,sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import pal56_ccma as j

class PAL56(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(56)
        self.ids=np.arange(10,50,dtype=np.int64)
        self.h=rng.normal(size=(40,12)).astype(np.float32)
        self.hm=rng.normal(size=(40,7)).astype(np.float32)
        self.z=rng.normal(size=(40,8))
        self.zm=rng.normal(size=(40,8))
        self.base=rng.random(40)
    def test_source_pinned(self):
        _,tree=j.source_tree(ROOT)
        nodes=j.scoring_nodes(tree)
        self.assertEqual([n.name for n in nodes],
                         ["joint_entropy","_js_divergence","_solve_q_for_target","_prediction_sets","_conformal_score"])
        # Syntax-check extracted methods even on CPU-only systems without torch.
        compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),"ccma","exec")
    def test_softmax_and_impurity(self):
        p=j.softmax(self.z);q=j.softmax(self.zm)
        np.testing.assert_allclose(p.sum(1),1)
        s,rq=j.scores(j.METHODS[1],self.base,p,q)
        np.testing.assert_allclose(rq,np.abs(p[:,7]-q[:,7]))
        self.assertTrue(np.all((s>=0)&(s<=1)))
        _,same=j.scores(j.METHODS[1],self.base,p,p)
        self.assertTrue(np.all(same==0))
    def test_rank_ties_and_constant(self):
        np.testing.assert_allclose(j.rank01([1,2,2,3]),[0,.5,.5,1])
        np.testing.assert_allclose(j.rank01([5,5,5]),[.5,.5,.5])
    def test_candidate_bound_and_tie(self):
        ids=np.array([6,1,5,2,9,4,11,10])
        c=j.shortlist(ids,np.ones(8),1)
        np.testing.assert_array_equal(ids[c],[1,2,4])
        self.assertEqual(len(j.shortlist(ids,np.ones(8),8)),8)
    def test_deterministic_valid_batch(self):
        for m in j.METHODS:
            v,_,score,rq,cand=j.select(m,self.ids,self.h,self.hm,self.z,self.zm,self.base,8,56)
            again,*_=j.select(m,self.ids,self.h,self.hm,self.z,self.zm,self.base,8,56)
            self.assertEqual(v,again)
            self.assertEqual(len(set(v)),8)
            self.assertTrue(set(v)<=set(cand))
        # All-identical and zero embeddings must still give distinct IDs.
        self.assertEqual(len(set(j.kcenter(self.ids,np.zeros_like(self.hm),40,56))),40)
    def test_equal_candidate_set_for_diversity_ablation(self):
        args=(self.ids,self.h,self.hm,self.z,self.zm,self.base,8,56)
        _,_,score1,_,c1=j.select(j.METHODS[1],*args)
        _,_,score2,_,c2=j.select(j.METHODS[2],*args)
        np.testing.assert_array_equal(c1,c2)
        np.testing.assert_array_equal(score1,score2)
    def test_quantification_can_change_candidates(self):
        # Both predictors class 0 confident except teacher class IM at the low CCMA end.
        s=np.zeros((40,8));s[:,0]=10.;t=s.copy();t[:10,0]=0.;t[:10,7]=10.
        base=np.linspace(0,1,40)
        # At least some relative scores increase vs unchanged CCMA ranking.
        a,_=j.scores(j.METHODS[0],base,j.softmax(s),j.softmax(t))
        b,_=j.scores(j.METHODS[1],base,j.softmax(s),j.softmax(t))
        self.assertGreater(float((b-a)[:10].mean()),0)
    def test_reject_duplicate_ids(self):
        with self.assertRaises(ValueError):j.shortlist([1,1,2],[.1,.2,.3],1)
    @unittest.skipUnless(importlib.util.find_spec("torch") is not None,"PyTorch absent in offline environment")
    def test_real_ccma_scoring(self):
        p,q=j.softmax(self.z),j.softmax(self.zm)
        s,d=j.upstream_score(ROOT,p,q)
        self.assertEqual(s.shape,(40,));self.assertTrue(np.isfinite(s).all())
        self.assertTrue(np.all(s>=-1e-7))
        self.assertTrue(1<=d["student_set_mean"]<=8)
        self.assertTrue(1<=d["teacher_set_mean"]<=8)
        # Identical distributions: JS=0; confidence gate ~0.5; score=0.5 entropy.
        same,_=j.upstream_score(ROOT,p,p)
        np.testing.assert_allclose(same,-.5*np.sum(p*np.log(p),axis=1),atol=1e-6)

if __name__=="__main__":unittest.main()
