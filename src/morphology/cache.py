"""Build/load a versioned descriptor cache. Fit imputation/scaling on train only."""
from pathlib import Path
import hashlib, json, time, csv
from dataclasses import replace
import numpy as np
import cv2
from PIL import Image
from .features import extract, NAMES, VERSION


def relative(path,root):
    return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()


def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def build(root, manifests, output, allow_invalid=False):
    out=Path(output); out.parent.mkdir(parents=True,exist_ok=True)
    audit=out.parent/(out.stem+'_audit'); audit.mkdir(exist_ok=True)
    rows=[]; raw=[]; splits=[]; failures=[]; start=time.perf_counter()
    rng=np.random.default_rng(42)
    for split,manifest in manifests.items():
        preview=set(rng.choice(len(manifest), min(48,len(manifest)),replace=False).tolist())
        for i,path in enumerate(manifest.paths):
            rel=relative(path,root); rows.append(rel); splits.append(split)
            rgb=None
            try:
                with Image.open(path) as im: rgb=np.array(im.convert('RGB'))
                v,mask=extract(rgb)
                if i in preview:
                    vis=rgb.copy(); vis[~mask]=(vis[~mask]*0.25).astype(np.uint8)
                    im=Image.fromarray(vis); im.thumbnail((300,300)); im.save(audit/f'{split}_{i:06d}.png')
                raw.append(v)
            except (ValueError,OSError,RuntimeError,cv2.error) as exc:
                raw.append(np.full(30,np.nan,np.float32)); failures.append((split,i,rel,str(exc)))
                if rgb is not None and len(failures)<=50:
                    im=Image.fromarray(rgb); im.thumbnail((300,300)); im.save(audit/f'FAILED_{split}_{i:06d}.png')
            if (i+1)%1000==0: print(f'{split}: {i+1}/{len(manifest)}',flush=True)
    x=np.array(raw,np.float32); ok=np.isfinite(x).all(1); train=np.array(splits)=='train'
    report={'version':VERSION,'features':list(NAMES),'counts':{s:len(m) for s,m in manifests.items()},
            'failed':len(failures),'failed_by_split':{s:sum(f[0]==s for f in failures) for s in manifests},
            'allow_invalid':allow_invalid,'seconds':time.perf_counter()-start,
            'scaler_fit':'valid training-pool descriptors only (no labels)'}
    (audit/'report.json').write_text(json.dumps(report,indent=2))
    with (audit/'failures.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['split','index','path','reason']); w.writerows(failures)
    if failures and not allow_invalid: raise RuntimeError(f'{len(failures)} invalid descriptors; inspect {audit}. No cache written.')
    if not (train&ok).any(): raise RuntimeError('No valid training descriptors')
    mu=x[train&ok].astype(np.float64).mean(0); sd=x[train&ok].astype(np.float64).std(0)
    sd=np.where(sd<1e-8,1.,sd)
    # Failed samples become mean-imputed vectors (zero after standardization).
    normalized=np.zeros_like(x); normalized[ok]=((x[ok]-mu)/sd).astype(np.float32)
    tmp=out.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,paths=np.array(rows),splits=np.array(splits),raw=x,features=normalized,
                        valid=ok,mean=mu,std=sd,names=np.array(NAMES),version=np.array(VERSION))
    tmp.replace(out); print(f'Cache: {out}; sha256={digest(out)}; audit={audit}')


def attach(root, manifests, path):
    with np.load(path,allow_pickle=False) as f:
        if str(f['version'])!=VERSION or tuple(f['names'])!=NAMES: raise ValueError('Cache schema mismatch')
        paths=f['paths'].tolist(); splits=f['splits']; features=f['features']
        if len(set(paths))!=len(paths) or features.shape!=(len(paths),30) or not np.isfinite(features).all():
            raise ValueError('Invalid morphology cache')
        lookup={p:i for i,p in enumerate(paths)}
        result={}
        for split,m in manifests.items():
            indices=[lookup[relative(p,root)] for p in m.paths]
            if not np.all(splits[indices]==split): raise ValueError('Cache split mismatch')
            result[split]=replace(m,morphology=np.ascontiguousarray(features[indices],dtype=np.float32))
    if len(paths)!=sum(map(len,manifests.values())): raise ValueError('Cache manifest size mismatch')
    return result
