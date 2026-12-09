"""PAL45: call the pinned OO4AL author selector; no local RMS formula."""
from __future__ import annotations
import hashlib, json, os, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / 'external/OO4AL'
LOCK = ROOT / 'scripts/oo4al_upstream_lock.json'
METHOD = 'oo4al_upstream_rankedms'
VERSION = 'oo4al_rankedms_upstream_v1'


def provenance():
    lock = json.loads(LOCK.read_text())
    for rel, expected in lock['sha256'].items():
        p = REPO / rel
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'OO4AL pinned source mismatch: {p}')
    if (REPO / '.git').exists():
        def git(*args):
            return subprocess.check_output(['git', '-C', str(REPO), *args], text=True).strip()
        if git('rev-parse', 'HEAD') != lock['recorded_commit']:
            raise RuntimeError('OO4AL Git HEAD differs from pinned archive commit')
        if git('status', '--porcelain', '--untracked-files=no'):
            raise RuntimeError('OO4AL tracked source modified')
        origin = git('remote', 'get-url', 'origin').replace('git@github.com:', 'https://github.com/').rstrip('/').removesuffix('.git')
        if origin.lower() != lock['repository_url'].lower():
            raise RuntimeError('OO4AL origin mismatch')
    return dict(version=VERSION, repository='OO4AL', recorded_commit=lock['recorded_commit'],
                source_lock_sha256=hashlib.sha256(LOCK.read_bytes()).hexdigest(),
                selector='utils/selection_methods.py:query_samples/get_RankedMS',
                upstream_selector_unmodified=True, training='unified_grainset_no_cmam',
                candidate_pool='all_unlabeled_manifest_order', class_num=8,
                inference='grainset_eval_autocast_logits_float32', selection='author_flag_1_ascending')


def runtime():
    env = os.environ.copy()
    env.pop('PYTHONPATH', None); env.pop('PYTHONHOME', None)
    env['PYTHONNOUSERSITE'] = '1'
    env['PYTHONUNBUFFERED'] = '1'
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        env.setdefault(key, '4')
    return [sys.executable, str(ROOT/'scripts/oo4al_upstream_worker.py')], env


def preflight():
    provenance()
    cmd, env = runtime()
    subprocess.run(cmd+['--preflight'], cwd=REPO, env=env, check=True)


def query(logits, pool, count, seed, batch_size):
    source = provenance()
    x = np.ascontiguousarray(logits, dtype=np.float32)
    u = np.asarray(pool, dtype=np.int64)
    if u.ndim != 1 or len(np.unique(u)) != len(u) or np.any(u < 0) or x.shape != (len(u), 8) or not np.isfinite(x).all() or not 0 < count <= len(u) or batch_size < 1:
        raise ValueError('Invalid OO4AL pool, logits, budget or batch size')
    tic = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='pal-oo4al-') as tmp:
        p = Path(tmp)
        np.savez(p/'input.npz', logits=x, count=count, seed=seed, batch_size=batch_size)
        cmd, env = runtime()
        subprocess.run(cmd+[str(p)], cwd=REPO, env=env, check=True)
        with np.load(p/'output.npz', allow_pickle=False) as f:
            order = f['order']; selected = f['selected']
        if (order.shape != (len(u),) or not np.array_equal(np.sort(order), np.arange(len(u))) or selected.shape != (count,) or not np.array_equal(selected, order[:count])):
            raise RuntimeError('OO4AL author ranking/selection invalid')
    ids = u[selected]
    return ids, dict(provenance=source, pool_size=len(u), selected_count=count,
                     seed=int(seed), batch_size=int(batch_size),
                     logits_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                     pool_sha256=hashlib.sha256(u.tobytes()).hexdigest(),
                     selected_indices=ids.tolist(), selection_seconds=time.perf_counter()-tic)


def validate_selection(selection, output_root, train_size, initial, seed, parent_pct, target_pct):
    """Protect resumed and completed PAL45 stages against changed lineage."""
    parent_method = 'random' if parent_pct == 2 else METHOD
    parent_dir = output_root.parent / f'single_{parent_pct}pct' / parent_method / f'seed_{seed}'
    parent = json.loads((parent_dir/'selection.json').read_text())
    previous = parent['labeled_indices']
    queried = selection['queried_indices']; ids = selection['labeled_indices']; d = selection['upstream_acquisition']
    if (parent['method'] != parent_method or parent['seed'] != seed or
        len(previous) != round(train_size*parent_pct/100) or len(set(previous)) != len(previous) or
        selection['method'] != METHOD or selection['seed'] != seed or selection['initial_indices'] != initial or
        selection['continued_from_pct'] != parent_pct or selection['previous_labeled_count'] != len(previous) or
        ids != previous+queried or len(ids) != round(train_size*target_pct/100) or len(set(ids)) != len(ids) or
        any(i < 0 or i >= train_size for i in ids) or not set(initial).issubset(previous) or
        d['provenance'] != provenance() or d['selected_indices'] != queried or
        d['selected_count'] != len(queried) or d['pool_size'] != train_size-len(previous)):
        raise ValueError('OO4AL selection or parent lineage mismatch')
    pool = np.setdiff1d(np.arange(train_size,dtype=np.int64), np.asarray(previous,dtype=np.int64))
    if d['pool_sha256'] != hashlib.sha256(pool.tobytes()).hexdigest():
        raise ValueError('OO4AL pool digest mismatch')
    return d
