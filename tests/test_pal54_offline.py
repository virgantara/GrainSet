import sys,unittest,ast
from types import SimpleNamespace
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import pal54_joint as j

class TestJoint(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(5)
        self.h=rng.normal(size=(36,12));self.logits=rng.normal(size=(36,8))
        self.z=rng.normal(size=(36,5));self.q=rng.uniform(.01,.99,36)
        self.g=rng.normal(size=(7,5)); self.ids=np.arange(100,136)
        self.p=j.fisher_precision(self.z[:8],self.q[:8],1.)
        self.u=j.quant_embedding(self.z,self.q,self.p,self.g)
    def test_fisher_norm_identity_and_true_variance_reduction(self):
        for i in range(len(self.z)):
            z=self.z[i];q=self.q[i];w=q*(1-q)
            post=self.p+w*np.outer(z,z)
            before=np.einsum("ij,ij->i",self.g,np.linalg.solve(self.p,self.g.T).T)
            after=np.einsum("ij,ij->i",self.g,np.linalg.solve(post,self.g.T).T)
            self.assertAlmostEqual(float(np.mean(before-after)),float(self.u[i]@self.u[i]),places=11)
    def test_factorized_equals_explicit(self):
        h,r,u,_=j.joint_components(self.h,self.logits,self.u,.25)
        dense=np.concatenate((np.einsum("ij,ik->ijk",r,h).reshape(len(h),-1),u),axis=1)
        kernel=(h@h.T)*(r@r.T)+u@u.T
        np.testing.assert_allclose(kernel,dense@dense.T,rtol=1e-10,atol=1e-10)
        n=np.diag(kernel);dist=n[:,None]+n[None,:]-2*kernel
        np.testing.assert_allclose(dist,((dense[:,None]-dense[None,:])**2).sum(2),atol=1e-10)
    def test_alpha_zero_exact_own_sampler(self):
        a,_=j.select(self.ids,self.h,self.logits,14,42)
        b,_=j.select(self.ids,self.h,self.logits,14,42,self.u,0.)
        np.testing.assert_array_equal(a,b)
    def test_alpha_one_independence_of_classification(self):
        a,_=j.select(self.ids,self.h,self.logits,14,42,self.u,1.)
        b,_=j.select(self.ids,self.h*99,self.logits+8,14,42,self.u,1.)
        np.testing.assert_array_equal(a,b)
    def test_deterministic_no_duplicates(self):
        a,_=j.select(self.ids,self.h,self.logits,36,42,self.u,.25)
        b,_=j.select(self.ids,self.h,self.logits,36,42,self.u,.25)
        np.testing.assert_array_equal(a,b);self.assertEqual(set(a),set(self.ids))
    def test_first_max_norm(self):
        h,r,u,_=j.joint_components(self.h,self.logits,self.u,.25)
        e=(h*h).sum(1)*(r*r).sum(1)+(u*u).sum(1)
        selected,_=j.select(self.ids,self.h,self.logits,10,42,self.u,.25)
        self.assertEqual(selected[0],self.ids[e.argmax()])
    def test_duplicate_and_nonfinite_rejected(self):
        ids=self.ids.copy();ids[1]=ids[0]
        with self.assertRaises(ValueError):j.select(ids,self.h,self.logits,10,42)
        h=self.h.copy();h[0,0]=np.nan
        with self.assertRaises(ValueError):j.select(self.ids,h,self.logits,10,42)
    def test_degenerate_geometry(self):
        h=np.zeros_like(self.h);q,d=j.select(self.ids,h,self.logits,10,42)
        self.assertEqual(len(set(q)),10);self.assertEqual(d["degenerate_uniform_steps"],9)
    def test_quota_and_protocol(self):
        self.assertEqual(j.quota_count(1240,.25),310)
        self.assertEqual(j.quota_count(2476,.10),248)
        self.assertEqual(j.quota_count(2476,0),0)
        self.assertEqual(len(j.METHODS),4)
    def test_scale_retains_relative_magnitude(self):
        h,r,u,d=j.joint_components(self.h,self.logits,self.u,.25)
        self.assertAlmostEqual(float(np.mean((h*h).sum(1)*(r*r).sum(1))),.75)
        self.assertAlmostEqual(float(np.mean((u*u).sum(1))),.25)
    def test_invalid_precision(self):
        with self.assertRaises(np.linalg.LinAlgError):
            j.quant_embedding(self.z,self.q,-np.eye(5),self.g)

class TestRunnerPolicy(unittest.TestCase):
    def test_original_fisher_and_query_branches(self):
        scripts=Path(__file__).resolve().parents[1]/"scripts"
        ns={"np":np,"require":j.check}
        tree=ast.parse((scripts/"run_pal48b.py").read_text())
        nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ("precision","fisher_scores","rank_select","quant_select")]
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(scripts/"run_pal48b.py"),"exec"),ns)
        b=SimpleNamespace(PARAMS={"ridge":1.,"block":64},fisher_scores=ns["fisher_scores"],quant_select=ns["quant_select"])
        runner={"np":np,"j":j,"b":b,"METHODS":j.METHODS,"require":j.check}
        tree=ast.parse((scripts/"run_pal54.py").read_text())
        exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ("query","policy")],type_ignores=[]),str(scripts/"run_pal54.py"),"exec"),runner)
        rng=np.random.default_rng(17);h=rng.normal(size=(96,16)); logits=rng.normal(size=(96,8))
        ids=np.arange(96);state=dict(z_pool=rng.normal(size=(96,6)),z_labeled=rng.normal(size=(20,6)),q_pool=rng.uniform(.01,.99,96),q_labeled=rng.uniform(.01,.99,20),bag_gradients=rng.normal(size=(9,6)))
        for method in j.METHODS:
            for budget in (10,20,30,40):
                q,c,f,d=runner["query"](method,budget,45,ids,h,logits,state if method in j.METHODS[2:] and budget<40 else {},12,"cpu")
                rho,alpha,kc,kq=runner["policy"](method,budget,12)
                self.assertEqual((len(c),len(f)),(kc,kq));self.assertEqual(q,c+f)
                self.assertEqual(len(q),len(set(q)));self.assertEqual(d["alpha"],alpha)
                if alpha:self.assertLess(d["fisher_identity_max_abs_error"],1e-10)
        a=runner["query"](j.METHODS[1],40,45,ids,h,logits,{},12,"cpu")[0]
        for m in j.METHODS[2:]:
            self.assertEqual(a,runner["query"](m,40,45,ids,h,logits,{},12,"cpu")[0])

if __name__=="__main__":unittest.main()
