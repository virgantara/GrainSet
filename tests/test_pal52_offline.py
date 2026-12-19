"""CPU-only protocol, paired statistics and mock runner branch tests; no GPU/real training."""
import importlib.util,json,math,sys,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch,Mock
SCRIPTS=Path(__file__).resolve().parents[1]/"scripts"
sys.path.insert(0,str(SCRIPTS))
import pal52_protocol as plan
import report_pal52 as report

class ProtocolTest(unittest.TestCase):
    def test_design(self):
        self.assertEqual(len(plan.ALL),12)
        self.assertEqual(len(plan.COMPARISON),9)
        self.assertEqual(len(plan.ABLATION),5)
        self.assertEqual(tuple(plan.DECAY.values()),(.25,.10,.05,0.))
        self.assertEqual(sum(plan.expected_q(k,q) for k,q in zip((1239,2476,2477,2477),plan.DECAY.values())),682)
        self.assertEqual(sum(plan.expected_q(k,.25) for k in (1239,2476,2477,2477)),2169)
        self.assertLess(plan.ALL.index("MQAL-Full"),plan.ALL.index("MQAL-Decay"))
        self.assertLess(plan.ALL.index("Full-FusionFirst-Fisher"),plan.ALL.index("Full-FusionFirst-RMS"))
        with self.assertRaises(ValueError):plan.output_dir("fresh",True)
    def test_summary_full_and_incomplete(self):
        seeds=plan.COHORTS["pal50"];data=[]
        for seed in seeds:
            for method in plan.ALL:
                for interval in ("5-10","5-40"):
                    if method=="TypiClust" and seed==49:continue
                    val=1. if method==plan.CANDIDATE else 0.
                    data.append(dict(seed=seed,method=method,interval=interval,**{"nAULC_test_"+m:(.5-val*.1 if any(t in m for t in ("mae","brier","ece")) else 95+val) for m in report.METRICS}))
        s,p,r,i=report.summarize(data,"test",seeds,plan.ALL)
        target=next(x for x in p if x["family"]=="primary_sota" and x["reference"]=="UHerding")
        self.assertEqual(target["mean"],1.);self.assertEqual(target["wins"],5);self.assertEqual(target["sign_p"],.0625);self.assertEqual(target["holm_primary_p"],"")
        typ=next(x for x in p if x["family"]=="primary_sota" and x["reference"]=="TypiClust")
        self.assertEqual(typ["n"],4);self.assertEqual(typ["status"],"incomplete_descriptive_only")
        mae=next(x for x in p if x["metric"]=="impurity_mae_pp_soft" and x["method"]==plan.CANDIDATE and x["reference"]=="RMS")
        self.assertAlmostEqual(mae["mean"],.1)
        for seed in [49]:
            for interval in ("5-10","5-40"):
                data.append(dict(seed=seed,method="TypiClust",interval=interval,**{"nAULC_test_"+m:(.5 if any(t in m for t in ("mae","brier","ece")) else 95.) for m in report.METRICS}))
        _,p,_,_=report.summarize(data,"test",seeds,plan.ALL)
        self.assertTrue(all(x["holm_primary_p"]==.25 for x in p if x["family"]=="primary_sota"))

class BranchTest(unittest.TestCase):
    def test_decay_exact_prefix_and_quota(self):
        # Stub the PAL50 GPU dependency boundary, never pretend to validate actual training.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);sr=root/"seed_45";sr.mkdir()
            def write(path,obj):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj))
            def read(path):return json.loads(path.read_text())
            def require(cond,msg):self.assertTrue(cond,msg)
            def sha(path):return "fixture"
            a=types.SimpleNamespace(rms=types.SimpleNamespace(METHOD="rms"),parent_binding=lambda x:{"path":str(x)})
            b=types.SimpleNamespace(PARAMS={"rho":.25})
            upstream=types.SimpleNamespace(a=a,b=b,ROOT=root,require=require,read=read,sha=sha)
            def train(path,rep,ids,seed,budget,proto,ctx,binding,data,device):
                path.mkdir(parents=True,exist_ok=True)
                return {"metrics":{"training_seconds":1.,"timing_partial":False}}
            upstream.train=train
            def acquire(path,parent,prev,initial,budget,rho):
                k=round(1000*budget/100)-len(prev);q=list(range(len(prev),len(prev)+k));count=plan.expected_q(k,rho)
                d={"labeled_indices":prev+q,"queried_indices":q,"quantification_indices":q[-count:] if count else []}
                write(path/"acquisition.json",d);return d
            a.acquire_online=lambda path,parent,prev,initial,budget,seed,rep,method,proto,ctx,data,device:acquire(path,parent,prev,initial,budget,0.)
            b.acquire=lambda path,parent,prev,initial,budget,rep,kind,proto,ctx,data,device,params,seed:acquire(path,parent,prev,initial,budget,params["rho"])
            upstream.row=lambda seed,case,budget,target,r,q,*args:dict(seed=seed,method=case,label_pct=budget,result_path=str(target),query_count=len(q["queried_indices"]),quantification_count=len(q["quantification_indices"]))
            with patch.dict(sys.modules,{"run_pal50_final":upstream}):
                spec=importlib.util.spec_from_file_location("pal52_fixture_runner",SCRIPTS/"run_pal52.py")
                run=importlib.util.module_from_spec(spec);spec.loader.exec_module(run)
            old=sr/"MQAL-Full"/"single_10pct"
            write(old/"acquisition.json",{"labeled_indices":list(range(100))})
            selector=sr/"MQAL-Full"/"selector_10pct"
            write(selector/"result.json",{"config":{"binding":{"parent_acquisition_sha256":"fixture","target":{"path":str(old/"target_rgb")}}},"metrics":{"training_seconds":1.,"timing_partial":False}})
            write(selector/"selection.json",{"labeled_indices":list(range(100))})
            prefix=[dict(method="MQAL-Full",label_pct=5,result_path=str(sr/"shared"/"morph_only_margin_5pct"/"target_rgb"),origin="pal52_new",quantification_count=0),
                    dict(method="MQAL-Full",label_pct=10,result_path=str(old/"target_rgb"),origin="pal52_new",quantification_count=13)]
            logger=Mock()
            with patch.object(run,"prefix_rows",return_value=prefix),patch.object(run,"save_curve") as save:
                rr=run.new_branch(sr,"MQAL-Decay",45,list(range(20)),list(plan.BUDGETS),{}, {},{}, "cpu",logger)
            self.assertEqual([int(x["label_pct"]) for x in rr],list(plan.BUDGETS))
            self.assertEqual([x["result_path"] for x in rr[:2]],[x["result_path"] for x in prefix])
            self.assertEqual([x["quantification_count"] for x in rr[2:]],[10,5,0])
            self.assertEqual(logger.log.call_count,5)
            self.assertEqual(save.call_args.args[4],list(plan.BUDGETS))

if __name__=="__main__":unittest.main()
