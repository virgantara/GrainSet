"""Input/output adapter around the exact external UHerding/TypiClust classes.
No substitute acquisition algorithm. On upstream failure, fail the PAL stage.
"""
from __future__ import annotations
import hashlib,json,os,subprocess,sys,tempfile,time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
LOCK=ROOT/'scripts'/'geometry_upstream_lock.json'
UH='uherding_upstream_margin'
TC='typiclust_upstream_classifier'
TM='typiclust_upstream_morphology'
METHODS={UH,TC,TM}



def worker_runtime(method):
    """Use the same interpreter and environment for preflight and acquisition."""
    if method not in METHODS:
        raise ValueError(method)
    env = os.environ.copy()
    env['PYTHONUNBUFFERED'] = '1'
    for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        env.setdefault(k, '4')
    python = sys.executable
    if method in (TC, TM):
        configured = env.get('TYPICLUST_PYTHON')
        if configured:
            # Do not resolve symlinks: venv/bin/python must retain its venv path.
            python = os.path.abspath(os.path.expanduser(configured))
            if not os.path.isfile(python) or not os.access(python, os.X_OK):
                raise RuntimeError(f'TypiClust interpreter not executable: {python}')
            env.pop('PYTHONPATH', None)
            env.pop('PYTHONHOME', None)
            env['PYTHONNOUSERSITE'] = '1'
    return python, env


def check_typiclust_runtime(method):
    if method not in (TC, TM):
        raise ValueError(method)
    python, env = worker_runtime(method)
    print(f'[UPSTREAM TypiClust] Preflight Python: {python}', flush=True)
    code = """import sys
import numpy as np
import faiss
print('Python:', sys.executable, 'NumPy:', np.__version__, 'FAISS:', faiss.__version__, flush=True)
if not hasattr(faiss, 'index_cpu_to_all_gpus') or faiss.get_num_gpus() < 1:
    raise RuntimeError('Original TypiClust requires GPU-enabled FAISS')
print('[PASS] FAISS GPU available:', faiss.get_num_gpus(), flush=True)
"""
    subprocess.run([python, '-c', code], check=True, env=env, cwd=ROOT)


def provenance(method):
    if method not in METHODS: raise ValueError(method)
    name='uherding' if method==UH else 'TypiClust'
    lock=json.loads(LOCK.read_text())[name]; repo=ROOT/'external'/name
    for rel,h in lock['sha256'].items():
        f=repo/rel
        if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=h:
            raise RuntimeError(f'Pinned upstream source mismatch: {f}')
    if (repo/'.git').exists():
        head=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
        if head!=lock['recorded_commit']: raise RuntimeError(f'{name} HEAD differs from pinned version')
        subprocess.run(['git','-C',str(repo),'diff','--exit-code','HEAD','--','deep-al/pycls'],check=True,stdout=subprocess.DEVNULL)
    return {'version':'upstream_geometry_v1','repository':name,'recorded_commit':lock['recorded_commit'],
            'source_lock_sha256':hashlib.sha256(LOCK.read_bytes()).hexdigest(),
            'feature_space':'raw_morphology_normalized_by_upstream' if method==TM else 'round_classifier',
            'rng_protocol':'numpy_seed_per_pal_round','upstream_selector_unmodified':True}


def query(method, features, logits, labeled, pool, count, seed, radius=0., temperature=1.):
    source=provenance(method)
    z=np.asarray(features,dtype=np.float32); l=np.asarray(labeled,dtype=np.int64); u=np.asarray(pool,dtype=np.int64)
    if (z.ndim!=2 or not np.isfinite(z).all() or np.any(np.linalg.norm(z,axis=1)==0)
        or len(l)==0 or len(np.unique(np.r_[l,u]))!=len(z) or not np.array_equal(np.sort(np.r_[l,u]),np.arange(len(z)))
        or not 0<count<=len(u)):
        raise ValueError('Invalid feature rows, partition, budget, or zero-norm feature for upstream normalization')
    if method==UH:
        logits=np.asarray(logits,dtype=np.float32)
        if logits.shape!=(len(z),8) or not np.isfinite(logits).all(): raise ValueError('Original UHerding needs finite actual classifier logits')
    else: logits=np.empty((0,8),dtype=np.float32)
    tic=time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='pal-upstream-') as tmp:
        p=Path(tmp); np.save(p/'features.npy',z)
        np.savez(p/'input.npz',logits=logits,labeled=l,pool=u,count=count,seed=seed,radius=radius,temperature=temperature)
        worker_python, env = worker_runtime(method)
        print(f'[UPSTREAM {source["repository"]}] Worker Python: {worker_python}', flush=True)
        subprocess.run([worker_python,str(ROOT/'scripts'/'geometry_upstream_worker.py'),method,str(p)],check=True,env=env,cwd=ROOT/'external'/source['repository']/'deep-al')
        with np.load(p/'output.npz',allow_pickle=False) as f:
            selected=f['selected']; remaining=f['remaining']; delta=float(f['radius'])
    if (selected.shape!=(count,) or len(np.unique(selected))!=count or not np.isin(selected,u).all()
        or not np.array_equal(np.sort(np.r_[selected,remaining]),np.sort(u))):
        raise RuntimeError('Original selector returned invalid acquisition/remaining partition')
    return selected,dict(provenance=source,algorithm=method,feature_dimension=z.shape[1],candidates=len(u),queried=count,
                         radius=delta if method==UH else None,acquisition_seconds=time.perf_counter()-tic)
