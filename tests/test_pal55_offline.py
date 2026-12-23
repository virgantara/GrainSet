import importlib.util,math,sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import pal54_joint as badge
import pal55_conditional as j

class ConditionalTests(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(173)
        self.ids=np.arange(100,180)
        self.h=r.normal(size=(80,13));self.logits=r.normal(size=(80,8))
        self.state=dict(z_pool=r.normal(size=(80,6)),q_pool=r.uniform(.02,.98,80),
                        z_labeled=r.normal(size=(16,6)),q_labeled=r.uniform(.02,.98,16),
                        bag_gradients=r.normal(size=(11,6)))
        self.P=j.precision(self.state["z_labeled"],self.state["q_labeled"],1.)
        self.Z=self.state["z_pool"];self.q=self.state["q_pool"];self.R=self.state["bag_gradients"]

    def select(self,n=24,seed=51,weight=j.WEIGHT,conditional=True,device="cpu"):
        return j.select(self.ids,self.h,self.logits,n,seed,self.state,weight,conditional,device)

    def direct_ref(self,count,seed,conditional):
        h,r,_,_=badge.joint_components(self.h,self.logits,None,0.)
        dense=np.einsum("ij,ik->ijk",r,h).reshape(len(h),-1)
        D=((dense[:,None]-dense[None,:])**2).sum(2)
        norms=(dense*dense).sum(1)
        gain0=j.direct_gain(self.P,self.Z,self.q,self.R);scale=gain0.max()
        P=self.P.copy();chosen=[];remaining=np.ones(len(self.ids),bool)
        nearest=np.full(len(self.ids),np.inf);rng=np.random.default_rng(seed)
        i=int(norms.argmax())
        for step in range(count):
            if step:
                g=j.direct_gain(P,self.Z,self.q,self.R) if conditional else gain0
                f=1+j.WEIGHT*np.clip(g/scale,0,1)
                mass=np.where(remaining,nearest*f,0)
                i=int(rng.choice(len(self.ids),p=mass/mass.sum()))
            chosen.append(i);remaining[i]=False
            w=self.q[i]*(1-self.q[i]);P+=w*np.outer(self.Z[i],self.Z[i])
            nearest=np.minimum(nearest,D[:,i]);nearest[~remaining]=0
        return self.ids[chosen]

    def test_gain_vs_direct_inverse(self):
        gain=j.direct_gain(self.P,self.Z,self.q,self.R)
        for i in range(len(self.ids)):
            P2=self.P+self.q[i]*(1-self.q[i])*np.outer(self.Z[i],self.Z[i])
            self.assertAlmostEqual(gain[i],j.proxy_variance(self.P,self.R)-j.proxy_variance(P2,self.R),places=11)

    def test_pal54_fisher_identity(self):
        u=badge.quant_embedding(self.Z,self.q,self.P,self.R)
        np.testing.assert_allclose((u*u).sum(1),j.direct_gain(self.P,self.Z,self.q,self.R),rtol=1e-10,atol=1e-12)

    def test_rank_one_against_fresh_solve_with_rebase(self):
        fs=j.FisherState(self.P,self.Z,self.q,self.R,rebase=4);P=self.P.copy()
        for i in [12,3,58,7,23,6,51,22,4,79]:
            np.testing.assert_allclose(fs.gain(),j.direct_gain(P,self.Z,self.q,self.R),rtol=1e-9,atol=1e-12)
            fs.update(i);P+=self.q[i]*(1-self.q[i])*np.outer(self.Z[i],self.Z[i])
        np.testing.assert_allclose(fs.gain(),j.direct_gain(P,self.Z,self.q,self.R),rtol=1e-9,atol=1e-12)
        self.assertEqual(fs.rebase_count,2)
        with self.assertRaises(ValueError):fs.update(12)

    def test_static_and_conditional_match_explicit_reference(self):
        for mode in (False,True):
            got,d=self.select(40,19,conditional=mode)
            np.testing.assert_array_equal(got,self.direct_ref(40,19,mode))
            self.assertEqual(d["fisher_updates"],40 if mode else 0)
        self.assertTrue(any(np.any(self.select(40,s,conditional=False)[0]!=self.select(40,s,conditional=True)[0]) for s in range(4)))

    def test_telescoping_and_bounded_weight(self):
        got,d=self.select(32)
        self.assertAlmostEqual(d["selected_gain_sum"],d["proxy_variance_reduction"],places=10)
        self.assertGreaterEqual(d["mean_selected_factor"],1.)
        self.assertLessEqual(d["max_selected_factor"],1+j.WEIGHT+1e-12)
        self.assertGreaterEqual(d["proxy_variance_reduction_fraction"],0)
        self.assertLessEqual(d["proxy_variance_reduction_fraction"],1)

    def test_first_center_and_exact_zero_baseline(self):
        base,_=badge.select(self.ids,self.h,self.logits,24,51)
        zero,_=self.select(weight=0.)
        np.testing.assert_array_equal(base,zero)
        for conditional in (True,False):
            got,_=self.select(conditional=conditional)
            self.assertEqual(got[0],base[0])

    def test_all_zero_fisher_recovers_baseline(self):
        state=dict(self.state,bag_gradients=np.zeros_like(self.R))
        base,_=badge.select(self.ids,self.h,self.logits,25,51)
        for mode in (False,True):
            got,d=j.select(self.ids,self.h,self.logits,25,51,state,j.WEIGHT,mode)
            np.testing.assert_array_equal(base,got)
            self.assertEqual(d["fisher_scale"],0.)

    def test_determinism_and_no_duplicates(self):
        a,d=self.select(80);b,e=self.select(80)
        np.testing.assert_array_equal(a,b)
        self.assertEqual(set(a),set(self.ids));self.assertEqual(len(set(a)),80)
        self.assertEqual(d,e)

    def test_degenerate_geometry(self):
        got,d=j.select(self.ids,np.zeros_like(self.h),self.logits,24,51,self.state,j.WEIGHT,True)
        self.assertEqual(len(set(got)),24);self.assertEqual(d["degenerate_uniform_steps"],23)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):self.select(weight=1.1)
        with self.assertRaises(ValueError):j.select(self.ids,self.h,self.logits,2,51,None,j.WEIGHT)
        with self.assertRaises(ValueError):j.FisherState(self.P,self.Z,self.q[:-1],self.R)
        with self.assertRaises(np.linalg.LinAlgError):j.FisherState(-self.P,self.Z,self.q,self.R)
        q=self.q.copy();q[0]=float("nan")
        with self.assertRaises(ValueError):j.FisherState(self.P,self.Z,q,self.R)
        ids=self.ids.copy();ids[1]=ids[0]
        with self.assertRaises(ValueError):j.select(ids,self.h,self.logits,2,51,self.state,j.WEIGHT)

    def test_policy_frozen(self):
        self.assertEqual(j.policy(j.METHODS[0]),(0.,False))
        self.assertEqual(j.policy(j.METHODS[1]),(j.WEIGHT,False))
        self.assertEqual(j.policy(j.METHODS[2]),(j.WEIGHT,True))

    def test_cuda_if_available(self):
        try:import torch
        except ImportError:self.skipTest("PyTorch absent")
        if not torch.cuda.is_available():self.skipTest("CUDA absent")
        fs=j.FisherState(self.P,self.Z,self.q,self.R,"cuda:0",rebase=4);P=self.P.copy()
        for i in [7,4,50,2,10]:
            np.testing.assert_allclose(fs.gain(),j.direct_gain(P,self.Z,self.q,self.R),rtol=2e-9,atol=1e-12)
            fs.update(i);P+=self.q[i]*(1-self.q[i])*np.outer(self.Z[i],self.Z[i])
        g,d=self.select(32,device="cuda:0");g2,d2=self.select(32,device="cuda:0")
        np.testing.assert_array_equal(g,g2);self.assertEqual(len(set(g)),32)
        self.assertAlmostEqual(d["selected_gain_sum"],d["proxy_variance_reduction"],places=9)

class ReportTests(unittest.TestCase):
    def test_pilot_never_fabricates_later_budgets(self):
        import report_pal55 as rep
        rows=[]
        for m in j.METHODS:
            for b in (5,10):
                rows.append(dict(seed=45,method=m,label_pct=b,experiment="PAL55",val_macro_f1=91+b/10,
                                 val_impurity_mae_pp_soft=.1/b))
        result=rep.build(rows,"val")
        self.assertEqual({x["interval"] for x in result["combined_integrated"]},{"5-10"})
        self.assertTrue(all(x["status"]=="incomplete_not_ranked" for x in result["method_summary"]))
        self.assertTrue(all(x["n"]==1 for x in result["paired_effects"]))
        self.assertFalse(result["cost_summary"])

    def test_sign_test_and_actual_budget_distances(self):
        import report_pal55 as rep
        e=rep.effects([1.]*5);self.assertEqual(e["sign_p"],.0625)
        rows=[dict(seed=45,method=j.CANDIDATE,label_pct=b,experiment="PAL55",val_macro_f1=b) for b in (5,10,20,30,40)]
        raw,_=rep.integrate(rows,"val")
        d={x["interval"]:x["nAULC_macro_f1"] for x in raw}
        self.assertAlmostEqual(d["5-40"],22.5);self.assertAlmostEqual(d["10-40"],25.)

if __name__=="__main__":unittest.main()
