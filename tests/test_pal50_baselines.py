import ast,sys,unittest,zipfile,json,tempfile
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import run_pal50_baselines as b
import train_al_pal50 as train

class Tests(unittest.TestCase):
    def test_command(self):
        c=dict(data_root=str(ROOT/'datasets/rice'),backend='timm',epochs=50,patience=50,batch_size=32,pool_batch_size=128,lr=.0002,weight_decay=.0001,image_size=224,candidate_multiplier=3,deterministic=False,start_pct=2,max_pct=50,step_pct=2,bag_repetitions=30,bag_sizes=[100,200,500],bag_rates=[.01,.02,.05,.1],single_initial_pct=2,single_eval_test=False,pretrained=True)
        for arch in ('rgb','morphology'):
            cfg=dict(c)
            if arch=='morphology':cfg['morphology']={'reference':str(ROOT/'runs/pal50/baselines/rgb')}
            for seed in (43,44,45,46,47):
                for m in b.METHODS:
                    for n,p in zip(b.BUDGETS,[2,5,10,20,30]):
                        cmd=b.command(arch,ROOT/'runs/pal50/baselines'/arch,cfg,m,n,p,seed)
                        with patch.object(sys,'argv',cmd[1:]):args=train.args_parser()
                        self.assertEqual(args.methods,[m]);self.assertEqual(args.seeds,[seed]);self.assertEqual(args.patience,10);self.assertEqual(args.single_pct,n);self.assertEqual(args.continue_from_pct,p);self.assertFalse(args.single_eval_test)
    def test_warm_stage(self):
        # Fixture-only checkpoint; production validates actual files and source fingerprints.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);src=root/'src';src.mkdir();out=root/'out';cfg={'patience':50};r={'config':cfg};s={'config':cfg,'labeled_indices':[1,2]}
            for f in b.wc.FILES:(src/f).write_text(f)
            (src/'result.json').write_text(json.dumps(r));(src/'selection.json').write_text(json.dumps(s))
            h={f:b.sha(src/f) for f in b.wc.FILES};info=(src,cfg,s,r,dict(source_sha256=h,metadata_change='none'))
            p=b.prepare(out,43,info,False);b.prepare(out,43,info,False)
            self.assertEqual(b.sha(p/'best.pt'),h['best.pt']);(p/'best.pt').write_text('bad')
            with self.assertRaises(ValueError):b.prepare(out,43,info,False)
if __name__=='__main__':
    for f in (ROOT/'scripts/run_pal50_baselines.py',ROOT/'src/train_al_pal50.py'):ast.parse(f.read_text(),feature_version=(3,9))
    unittest.main()
