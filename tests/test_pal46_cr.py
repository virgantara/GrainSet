#!/usr/bin/env python3
"""Offline audit of exported WC results (no checkpoints or GPU needed)."""
import csv, json, sys, tempfile, zipfile, unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_pal46_cr as cr

class Contrasts(unittest.TestCase):
    def test_contrasts(self):
        cells={c:{m:v for m in cr.METRICS} for c,v in zip(('F00','F01','F10','F11'),(1,3,4,8))}
        r=cr.contrasts(cells,'margin',5)[0]
        self.assertEqual((r['representation_main_effect'],r['acquisition_main_effect'],r['interaction']),(3,4,2))
        rows=[dict(method='margin',label_pct=b,cell=c,**{m:v+b for m in cr.METRICS}) for b in cr.BUDGETS for c,v in zip(cells,(1,3,4,8))]
        rr=cr.summarize_curves(rows,['margin'],cr.BUDGETS)
        self.assertEqual(len(rr),2*len(cr.METRICS))
        self.assertEqual(rr[0]['F00'],8.5)
        self.assertEqual(rr[0]['interaction'],2)
        self.assertEqual(rr[len(cr.METRICS)]['F00'],23.5)
        self.assertEqual(cr.summarize_curves(rows[:-1],['margin'],cr.BUDGETS)[-1]['interval'],'5-10')

def archive_audit(archive):
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(archive) as z:
        root=Path(tmp); prefix='runs/pal46/native_fixed50/'
        paths=['']*24767; labels=np.full(24767,-1,dtype=int)
        for n in z.namelist():
            if not n.startswith(prefix) or n.endswith('/'): continue
            p=root/n; p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(z.read(n))
            if n.endswith('/labeled_samples.csv'):
                for r in csv.DictReader(p.open()):
                    i=int(r['index']); label=int(r['revealed_label'])
                    assert not paths[i] or (paths[i]==r['path'] and labels[i]==label)
                    paths[i]=r['path'];labels[i]=label
        train=SimpleNamespace(paths=paths,labels=labels); train=type('ManifestStub',(object,),{'__len__':lambda s:len(s.paths)})( )
        train.paths=paths;train.labels=labels
        native=root/prefix
        cfg=cr.read(cr.base.stage(native/'rgb',5,'margin',42)/'result.json')['config']
        protocol={k:cfg[k] for k in cr.base.KEYS}; data_root=Path(cfg['data_root'])
        w,s,p=cr.audit_sources(native,train,data_root,protocol,cr.METHODS,cr.BUDGETS,check_checkpoints=False)
        assert len(w)==2 and len(s)==20
        plans=cr.build_plans(s,cr.METHODS,cr.BUDGETS,{'test':'fixture'},root/'replay')
        assert len(plans)==20 and len({p[0] for p in plans})==20
        for path,i,j,b,m,c,sel in plans:
            assert i!=j and bool(c.get('morphology'))==bool(j)
            assert c['patience']==10 and c['epochs']==50 and sel['acquisition_executed'] is False
            assert sel['labeled_indices']==s[i,m,b]['ids'] and sel['queried_indices']==s[i,m,b]['query']
            assert c['replay_source']['source_selection_sha256']==s[i,m,b]['source_selection_sha256']
            mm=cr.prediction_metrics(Path(s[i,m,b]['source'])/'val_predictions.npz')
            assert 0<=mm['val_im_brier']<=1 and 0<=mm['val_im_ece_pp']<=100
        print('[PASS] 20 crossed plans: exact ordered IDs, target architecture/config, no acquisition; calibration of 20 native files')
        print('[PASS] 2 warmups + 20 WC native stages, exact metadata hashes, nested IDs, CSV labels/paths, source metrics')
        print('[NOTE] Archive test reconstructs selected-row manifest only; actual dataset/checkpoints require workstation preflight.')
        # Mutation must fail: parent fingerprint mismatch.
        f=cr.base.stage(native/'rgb',10,'margin',42)/'wc_parent.json'; d=cr.read(f); d['parent_selection_sha256']='0'*64; f.write_text(json.dumps(d))
        try: cr.audit_sources(native,train,data_root,protocol,cr.METHODS,cr.BUDGETS,check_checkpoints=False)
        except ValueError as e: assert 'parent metadata mismatch' in str(e); print('[PASS] tampered parent hash rejected')
        else: raise AssertionError('tampered parent accepted')

if __name__=='__main__':
    if len(sys.argv)>1: archive_audit(sys.argv.pop(1))
    unittest.main()
