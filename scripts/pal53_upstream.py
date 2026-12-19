"""Pin and execute author BADGE initializer and author-endorsed Google k-center greedy."""
from __future__ import annotations
import argparse, ast, hashlib, importlib, json, os, random, re, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
LOCK=Path(__file__).with_name("pal53_upstream_lock.json")
REPOS={"badge":("JordanAsh/badge",ROOT/"external/badge"),
       "coreset":("ozansener/active_learning_coreset",ROOT/"external/coreset"),
       "google":("google/active-learning",ROOT/"external/google-active-learning")}
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def git(root,*args): return subprocess.check_output(["git","-C",str(root),*args])
def remote_name(url):
    return re.sub(r"\.git$","",re.sub(r"^(https?://github\.com/|git@github\.com:|ssh://git@github\.com/)","",url.strip())).lower()
def badge_file(root):
    items=[]
    for f in sorted((root/"query_strategies").glob("*.py")):
        tree=ast.parse(f.read_text())
        if any(isinstance(n,ast.FunctionDef) and n.name=="init_centers" for n in tree.body) and any(isinstance(n,ast.ClassDef) and n.name=="BadgeSampling" for n in tree.body):items.append(f)
    require(len(items)==1,"Could not uniquely locate original BadgeSampling/init_centers in author repository")
    return items[0]
def snapshot():
    result={}
    for key,(name,root) in REPOS.items():
        require(root.is_dir(),f"Missing {root}; run install_pal53_sources.sh")
        remote=git(root,"remote","get-url","origin").decode().strip()
        require(remote_name(remote)==name.lower(),f"Wrong origin: {remote}")
        head=git(root,"rev-parse","HEAD").decode().strip()
        if key=="badge":
            paths=[badge_file(root),root/"query_strategies/strategy.py",root/"README.md"]
        elif key=="google":paths=[root/"sampling_methods/kcenter_greedy.py",root/"sampling_methods/sampling_def.py"]
        else:paths=[root/"README.md"]
        files={}
        for f in paths:
            rel=f.relative_to(root).as_posix(); raw=f.read_bytes()
            require(raw==git(root,"show",f"HEAD:{rel}"),f"Modified source: {f}")
            files[rel]=sha(f)
        result[key]=dict(repo=name,commit=head,files=files)
    return result
def read_lock():
    require(LOCK.exists(),"Missing source lock; run install_pal53_sources.sh")
    lock=json.loads(LOCK.read_text());require(lock==snapshot(),"Upstream commit or source changed; restore locked clones")
    return lock
def pin():
    actual=snapshot()
    if LOCK.exists():require(json.loads(LOCK.read_text())==actual,"Existing source lock differs; do not silently re-pin")
    else:
        tmp=LOCK.with_suffix(".tmp");tmp.write_text(json.dumps(actual,indent=2,sort_keys=True)+"\n");tmp.replace(LOCK)
    print(json.dumps(actual,indent=2))
def gradient_embedding(h,z):
    h=np.asarray(h,dtype=np.float32);z=np.asarray(z,dtype=np.float32)
    require(h.ndim==2 and z.ndim==2 and len(h)==len(z),"Invalid embeddings")
    require(np.isfinite(h).all() and np.isfinite(z).all(),"Nonfinite embeddings")
    exp=np.exp(z-z.max(1,keepdims=True));p=exp/exp.sum(1,keepdims=True)
    coeff=-p;coeff[np.arange(len(z)),z.argmax(1)]+=1
    out=np.empty((len(h),h.shape[1]*z.shape[1]),dtype=np.float32)
    for i in range(0,len(h),256):
        end=min(i+256,len(h));out[i:end]=(coeff[i:end,:,None]*h[i:end,None,:]).reshape(end-i,-1)
    return out
def badge_init(h,z,k):
    # Execute exact function body from pinned author code, without importing obsolete model/training stack.
    from scipy import stats
    from sklearn.metrics import pairwise_distances
    from sklearn.metrics.pairwise import euclidean_distances
    import math, scipy, pdb
    class Trap:
        @staticmethod
        def set_trace(): raise RuntimeError("Original BADGE entered debugger (degenerate embedding); no fallback")
    f=badge_file(REPOS["badge"][1]);tree=ast.parse(f.read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="init_centers")
    ns=dict(np=np,stats=stats,scipy=scipy,pairwise_distances=pairwise_distances,euclidean_distances=euclidean_distances,
            math=math,random=random,pdb=Trap,time=time)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(f),"exec"),ns)
    g=gradient_embedding(h,z)
    ids=ns["init_centers"](g,int(k))
    return ids,dict(gradient_shape=list(g.shape),gradient_bytes=int(g.nbytes))
def core_init(h,labeled,k,seed):
    root=REPOS["google"][1]
    sys.path.insert(0,str(root))
    mod=importlib.import_module("sampling_methods.kcenter_greedy")
    require(Path(mod.__file__).resolve()==(root/"sampling_methods/kcenter_greedy.py").resolve(),"Wrong Core-Set module")
    class Identity:
        def transform(self,X):return X
    obj=mod.kCenterGreedy(h,np.zeros(len(h),dtype=np.int64),int(seed))
    ids=obj.select_batch_(Identity(),list(map(int,labeled)),int(k))
    return ids,dict(feature_shape=list(h.shape))
def select(method,ids,h,z,labeled,k,seed):
    require(len(ids)==len(h)==len(z) and len(set(ids.tolist()))==len(ids),"Bad feature rows")
    require(np.isfinite(h).all() and np.isfinite(z).all(),"Nonfinite acquisition inputs")
    require(len(set(labeled.tolist()))==len(labeled) and set(labeled.tolist())<=set(ids.tolist()),"Invalid labeled indices")
    mask=~np.isin(ids,labeled);pool=ids[mask]
    require(0<k<=len(pool),"Invalid query count")
    np.random.seed(seed);random.seed(seed)
    start=time.perf_counter()
    if method=="BADGE":
        idx,d=badge_init(h[mask],z[mask],k);source=pool
    elif method=="CoreSet":
        positions=np.flatnonzero(~mask);idx,d=core_init(h,positions,k,seed);source=ids
    else:raise ValueError(method)
    idx=np.asarray(idx)
    require(idx.ndim==1 and len(idx)==k and np.issubdtype(idx.dtype,np.integer) and (idx>=0).all() and (idx<len(source)).all(),"Invalid upstream indices")
    chosen=source[idx].tolist()
    require(len(set(chosen))==k and set(chosen)<=set(pool.tolist()),"Upstream returned duplicate/labeled/out-of-pool samples; no fallback")
    d.update(selector_seconds=time.perf_counter()-start,query_seed=seed)
    return chosen,d
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--pin",action="store_true");ap.add_argument("--input",type=Path);ap.add_argument("--output",type=Path)
    ap.add_argument("--method",choices=("BADGE","CoreSet"));ap.add_argument("--count",type=int);ap.add_argument("--seed",type=int)
    args=ap.parse_args()
    if args.pin:pin();return
    read_lock()
    if args.input is None:
        rng=np.random.default_rng(1);ids=np.arange(96);h=rng.normal(size=(96,16)).astype(np.float32);z=rng.normal(size=(96,8)).astype(np.float32)
        for method in ("BADGE","CoreSet"):
            x,_=select(method,ids,h,z,ids[:5],10,45);y,_=select(method,ids,h,z,ids[:5],10,45)
            require(x==y,method+" deterministic smoke failed");print("[PASS]",method,x,flush=True)
        return
    with np.load(args.input,allow_pickle=False) as ar:
        q,d=select(args.method,ar["indices"],ar["features"],ar["logits"],ar["labeled"],args.count,args.seed)
    args.output.write_text(json.dumps(dict(queried_indices=q,diagnostics=d)))
if __name__=="__main__":main()
