"""GrainSet adapter: executes the supplied, unmodified TAILOR repository.

The multiclass launcher's active portfolio is galaxy/confidence/badge. This
module only marshals arrays, persists state, verifies provenance and audits
outputs. The selection loop, weights, and statistics update run upstream.
The original simulator reveals each selected label immediately to GALAXY;
this is intentionally NOT a blind-batch selector.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / 'external' / 'TAILOR'
LOCK = ROOT / 'scripts' / 'tailor_upstream_lock.json'
METHOD = 'tailor_upstream_div'
VERSION = 'upstream_tailor_multiclass_v1'
PORTFOLIO = ('galaxy', 'confidence', 'badge')
ARMS = tuple(f'GALAXY, Class #{i}' for i in range(8)) + ('Confidence', 'BADGE')
GAMMA = .9


def provenance():
    lock = json.loads(LOCK.read_text())
    for relative, expected in lock['sha256'].items():
        file = UPSTREAM / relative
        if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'Original source mismatch: {file}. Restore the pinned upstream snapshot; no fallback.')
    # If this is a live clone, additionally check its recorded revision. The
    # source file hashes are checked even when the archive lacks .git.
    if (UPSTREAM / '.git').exists():
        head = subprocess.check_output(['git','-C',str(UPSTREAM),'rev-parse','HEAD'],text=True).strip()
        if head != lock['recorded_commit']:
            raise RuntimeError(f'TAILOR HEAD {head} differs from pinned {lock["recorded_commit"]}')
        # Compare the tracked worktree to the pinned commit, not merely HEAD.
        subprocess.run(['git','-C',str(UPSTREAM),'diff','--exit-code','HEAD','--','strategy','mp_launcher_multi_class.py'],check=True,stdout=subprocess.DEVNULL)
    return {'version': VERSION, 'recorded_commit':lock['recorded_commit'],
            'source_lock_sha256':hashlib.sha256(LOCK.read_bytes()).hexdigest(),
            'portfolio':list(PORTFOLIO), 'arms':list(ARMS), 'gamma':GAMMA,
            'oracle_protocol':'upstream_sequential_within_batch',
            'rng_protocol':'numpy_seed_per_pal_round'}


def initial_state():
    return np.ones((2,len(ARMS),8),dtype=np.float64)


def class_weights(labels):
    """Audit expected upstream get_v; NOT used to choose any sample."""
    labels=np.asarray(labels,dtype=int)
    if not len(labels): raise ValueError('TAILOR requires labeled warmup')
    w=np.maximum(np.bincount(labels,minlength=8),1).astype(float)
    w[w/len(labels)>.5]*=-1
    return 1/w


def audit_update(stats, actions, revealed):
    """Independent verification of upstream state, not the selector update."""
    counts=np.zeros((len(ARMS),8),dtype=np.int64)
    np.add.at(counts,(np.asarray(actions,dtype=int),np.asarray(revealed,dtype=int)),1)
    negative=counts.sum(axis=1,keepdims=True)-counts
    return GAMMA*np.asarray(stats)+np.stack([counts,negative]), counts


def query(probabilities, embeddings, train_labels, labeled, stats, count, seed):
    """Invoke the upstream class in a separate interpreter to avoid namespace collision."""
    source=provenance()
    p=np.asarray(probabilities,dtype=np.float32); z=np.asarray(embeddings,dtype=np.float32)
    y=np.asarray(train_labels,dtype=np.int64); l=np.asarray(labeled,dtype=np.int64)
    s=np.asarray(stats,dtype=np.float64)
    n=len(y)
    if (p.shape!=(n,8) or z.ndim!=2 or z.shape[0]!=n or not np.isfinite(z).all()
        or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1,atol=1e-5)
        or y.ndim!=1 or (y<0).any() or (y>=8).any()
        or l.ndim!=1 or len(np.unique(l))!=len(l) or not len(l) or (l<0).any() or (l>=n).any()
        or not 0<count<=n-len(l) or s.shape!=initial_state().shape or not np.isfinite(s).all() or (s<=0).any()):
        raise ValueError('Invalid upstream TAILOR input arrays')
    with tempfile.TemporaryDirectory(prefix='tailor-upstream-') as tmp:
        inp=Path(tmp)/'input.npz'; out=Path(tmp)/'output.npz'
        np.savez(inp, probabilities=p, embeddings=z, labels=y, labeled=l, stats=s,
                 count=np.array(count), seed=np.array(seed))
        env=os.environ.copy(); env['WANDB_MODE']='disabled'; env['PYTHONUNBUFFERED']='1'
        # Avoid large BLAS thread oversubscription on repeated BADGE calls.
        for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
            env.setdefault(name,'4')
        subprocess.run([sys.executable,str(ROOT/'scripts'/'tailor_upstream_worker.py'),str(inp),str(out)],cwd=UPSTREAM,env=env,check=True)
        with np.load(out,allow_pickle=False) as r:
            selected=r['selected']; actions=r['actions']; weights=r['weights']; after=r['stats']; arms=tuple(r['arms'].tolist())
    if (arms!=ARMS or selected.shape!=(count,) or actions.shape!=(count,) or len(np.unique(selected))!=count
        or (selected<0).any() or (selected>=n).any() or np.intersect1d(selected,l).size
        or (actions<0).any() or (actions>=len(ARMS)).any()):
        raise RuntimeError('Invalid upstream selector output')
    np.testing.assert_allclose(weights,class_weights(y[l]),rtol=0,atol=1e-12)
    expected,counts=audit_update(s,actions,y[selected]); np.testing.assert_allclose(after,expected,rtol=0,atol=1e-10)
    return selected,actions,weights,after,counts,source


def validate_record(record, queried, previous_stats, labels, weights, gamma):
    if (record.get('version')!=VERSION or record.get('arms')!=list(ARMS) or gamma!=GAMMA
        or record.get('gamma')!=GAMMA or record.get('provenance')!=provenance() or record.get('queried_indices')!=list(queried)):
        raise ValueError('Upstream TAILOR state/provenance mismatch')
    actions=np.asarray(record['arm_indices'],dtype=int); labels=np.asarray(labels,dtype=int)
    if actions.shape!=labels.shape or (actions<0).any() or (actions>=len(ARMS)).any(): raise ValueError('Invalid arm history')
    np.testing.assert_allclose(record['stats_before'],previous_stats,rtol=0,atol=1e-10)
    np.testing.assert_allclose(record['class_weights'],weights,rtol=0,atol=1e-12)
    after,counts=audit_update(previous_stats,actions,labels)
    np.testing.assert_allclose(record['stats_after'],after,rtol=0,atol=1e-10)
    np.testing.assert_array_equal(record['arm_class_counts'],counts)
    return after
