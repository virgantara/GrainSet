"""CPU-only mathematical tests. Extract original NumPy Fisher functions without PyTorch."""
import ast, sys, unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from pal51_policy import *
def require(ok,msg):
    if not ok:raise ValueError(msg)
wanted={'precision','fisher_scores','rank_select','quant_select','proxy_bags'}
tree=ast.parse((ROOT/'scripts/run_pal48b.py').read_text())
source=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in wanted],type_ignores=[])
env={'np':np,'require':require};exec(compile(source,'PAL48B_original_fisher','exec'),env)
class Tests(unittest.TestCase):
    def test_quota_rule(self):
        self.assertEqual(choose_quota({0.:1.,.10:.98,.25:.96})[0],0.)
        self.assertEqual(choose_quota({0.:1.,.10:.81,.25:.80})[0],.10)
        self.assertEqual(choose_quota({0.:1.,.10:.93,.25:.75})[0],.25)
        self.assertEqual(choose_quota({0.:1.,.10:1.1,.25:1.2})[0],0.)
        self.assertEqual(choose_quota({0.:0.,.10:0.,.25:0.})[0],0.)
        self.assertEqual(quota_count(1239,.25),310)
    def test_actual_original_fisher(self):
        rng=np.random.default_rng(15);pool=np.arange(100,180);z=rng.normal(size=(80,5));q=rng.uniform(.01,.99,80)
        zl=rng.normal(size=(24,5));ql=rng.uniform(.01,.99,24);g=rng.normal(size=(9,5));params=dict(ridge=1.,block=3)
        plans,before=candidate_plan(pool,pool[:23],z,q,zl,ql,g,23,params,env['quant_select'],env['precision'])
        for rho,plan in plans.items():
            c,qi=plan['classification'],plan['quantification'];ids=np.concatenate((c,qi))
            self.assertEqual(len(ids),len(set(ids)));self.assertEqual(len(ids),23);self.assertEqual(len(qi),quota_count(23,rho))
            self.assertLessEqual(plan['variance'],before+1e-12)
            self.assertLessEqual(plan['variance'],plan['variance_after_classification']+1e-12)
            p=env['precision'](zl,ql,1.);mask=np.isin(pool,ids)
            direct=np.einsum('ij,jk,ik->i',g,np.linalg.inv(p+(z[mask].T*(q[mask]*(1-q[mask])))@z[mask]),g).mean()
            self.assertAlmostEqual(direct,plan['variance'])
        self.assertTrue(np.array_equal(plans[0.]['classification'],pool[:23]))
        fixed,original=plans[.25],env['quant_select'](pool,z,q,zl,ql,g,plans[.25]['classification'],quota_count(23,.25),'fisher',params)[0]
        np.testing.assert_array_equal(fixed['quantification'],original)
    def test_holdout_never_touches_unlabeled(self):
        ids=np.arange(100,140);y=np.arange(40)%8
        train,hold=labeled_split(ids,y,11)
        self.assertEqual(set(train)|set(hold),set(ids));self.assertFalse(set(train)&set(hold))
        self.assertEqual((train,hold),labeled_split(ids,y,11))
        self.assertIsNone(labeled_split(ids,y*0,11))
    def test_invalid_candidate(self):
        z=np.ones((10,2));q=np.full(10,.5);g=np.ones((1,2))
        with self.assertRaises(ValueError):
            candidate_plan(np.arange(10),[0,0,1],z,q,z,q,g,3,dict(ridge=1.,block=2),env['quant_select'],env['precision'])
    def test_python39_grammar(self):
        for f in ('pal51_policy.py','run_pal51.py','report_pal51.py','run_pal52.py','evaluate_pal52.py'):
            ast.parse((ROOT/'scripts'/f).read_text(),feature_version=(3,9))
if __name__=='__main__':unittest.main()
