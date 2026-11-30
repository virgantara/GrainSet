"""Read existing single-budget runs from directory or ZIP without modifying them."""
import json,csv,io,zipfile
from pathlib import Path
from .cache import relative

class Reference:
    def __init__(self,path):
        self.path=Path(path).resolve(); self.z=zipfile.ZipFile(self.path) if self.path.is_file() else None
        if self.z is None and not self.path.is_dir(): raise FileNotFoundError(path)
    def close(self):
        if self.z is not None: self.z.close()
    def read(self,budget,method,seed,name):
        suffix=f'single_{budget}pct/{method}/seed_{seed}/{name}'
        if self.z:
            matches=[n for n in self.z.namelist() if n==suffix or n.endswith('/'+suffix)]
            if len(matches)!=1: raise FileNotFoundError(f'Expected exactly one {suffix}; got {matches}')
            return self.z.read(matches[0]).decode('utf-8-sig')
        direct=self.path/suffix
        matches=[direct] if direct.is_file() else list(self.path.glob('**/'+suffix))
        if len(matches)!=1: raise FileNotFoundError(f'Expected exactly one {suffix}; got {matches}')
        return matches[0].read_text(encoding='utf-8-sig')
    def stage(self,budget,method,seed,train,root,settings):
        sel=json.loads(self.read(budget,method,seed,'selection.json'))
        res=json.loads(self.read(budget,method,seed,'result.json'))
        old=res['config']; oldroot=Path(old['data_root'])
        excluded={'data_root','single_pct','single_initial_pct','continue_from_pct','single_eval_test','morphology'}
        mismatches={k:(old.get(k),v) for k,v in settings.items() if k not in excluded and old.get(k)!=v}
        if mismatches: raise ValueError(f'Baseline hyperparameters mismatch: {mismatches}')
        if old['single_initial_pct']!=settings['single_initial_pct']: raise ValueError('Baseline initial budget mismatch')
        ids=list(map(int,sel['labeled_indices'])); initial=list(map(int,sel['initial_indices']))
        if len(ids)!=round(len(train)*budget/100) or len(set(ids))!=len(ids) or not set(initial)<=set(ids):
            raise ValueError('Invalid baseline selection')
        if sel['method']!=method or int(sel['seed'])!=seed: raise ValueError('Baseline method or seed mismatch')
        rows=list(csv.DictReader(io.StringIO(self.read(budget,method,seed,'labeled_samples.csv'))))
        if [int(r['index']) for r in rows]!=ids: raise ValueError('Baseline CSV order differs from selection')
        for r,i in zip(rows,ids):
            if not 0<=i<len(train) or Path(r['path']).relative_to(oldroot).as_posix()!=relative(train.paths[i],root):
                raise ValueError(f'Baseline sample path/index mismatch at {i}; manifest order must match')
            if int(r['revealed_label'])!=int(train.labels[i]): raise ValueError(f'Baseline revealed label mismatch at {i}')
        return sel
