"""Monitor tests use a fake W&B Run; no network, GPU, or W&B installation needed."""
import ast,json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
import run_pal51_wandb as w
class FakeRun:
    def __init__(self):self.summary={};self.history=[];self.definitions=[]
    def define_metric(self,*a,**kw):self.definitions.append((a,kw))
    def log(self,row):self.history.append(row)
def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj))
class Tests(unittest.TestCase):
    def test_case_mapping_matches_real_runner(self):
        tree=ast.parse((ROOT/'scripts/run_pal51.py').read_text())
        real=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='GROUPS' for t in n.targets))
        self.assertEqual(w.GROUPS,real)
    def test_epoch_parser_and_context(self):
        run=FakeRun()
        with tempfile.TemporaryDirectory() as tmp,patch.object(w,'OUT',Path(tmp)):
            m=w.Monitor(run,51,'MQAL-AdaptiveQ',10)
            m.line('[TRAIN] /private/grainset/seed_51/MQAL-AdaptiveQ/single_10pct/target_rgb rgb labels=2477 patience=10\n')
            m.line('    epoch 03/50 train_loss=0.4102 val_top1=98.31 val_top2=99.62 val_macro_f1=94.53 best_epoch=3\n')
            self.assertEqual(run.history[-1]['epoch/target_10pct/epoch'],3)
            self.assertEqual(run.history[-1]['epoch/target_10pct/val_macro_f1'],94.53)
            self.assertNotIn('/private/',str(run.history))
    def test_budget_payload_and_dedup(self):
        run=FakeRun()
        with tempfile.TemporaryDirectory() as tmp,patch.object(w,'OUT',Path(tmp)):
            seed=Path(tmp)/'seed_51';case=seed/'MQAL-AdaptiveQ';shared=seed/'shared/morph_only_margin_5pct'
            def stage(p,budget,rho):
                write(p/'target_rgb/result.json',{'metrics':{'seed':51,'label_pct':budget,'val_macro_f1':90+budget/10,'val_impurity_mae_pp_soft':.123,'labeled_count':round(24767*budget/100)}})
                write(p/'acquisition.json',{'queried_indices':[1,2,3,4], 'quantification_indices':[4] if rho else [],
                    'metadata':{'representation':'true_morph' if rho else 'morph_only'},
                    'diagnostics':{'rho_selected':rho,'proxy_variance_before':.02,'proxy_variance_after_all':.01,
                        'candidates':[{'rho':0.0,'gain_vs_rms':0.},{'rho':.1,'gain_vs_rms':.1},{'rho':.25,'gain_vs_rms':.2}]}})
            stage(shared,5,0);stage(case/'single_10pct',10,.25)
            m=w.Monitor(run,51,'MQAL-AdaptiveQ',10);m.poll(True);m.poll(True)
            self.assertEqual(len(run.history),2);self.assertEqual(run.history[-1]['acquisition/fisher_fraction'],.25)
            self.assertEqual(run.summary['pal51_logged_budgets'],[5,10])
            w.Monitor(run,51,'MQAL-AdaptiveQ',40).poll(True)
            self.assertEqual(len(run.history),2)
    def test_child_env(self):
        with patch.dict(w.os.environ,{'WANDB_MODE':'online','WANDB_RUN_ID':'x','OUTPUT':'bad'}):
            e=w.child_env();self.assertEqual(e['WANDB_MODE'],'disabled');self.assertNotIn('WANDB_RUN_ID',e);self.assertNotIn('OUTPUT',e)
    def test_py39(self):
        ast.parse((ROOT/'scripts/run_pal51_wandb.py').read_text(),feature_version=(3,9))
if __name__=='__main__':unittest.main()
