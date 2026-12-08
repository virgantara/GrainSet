"""TAILOR-Div, multiclass Algorithm 2 (Zhang et al., NeurIPS 2023).
GrainSet adaptation: static ranking arms, batch labels revealed only after selection.
No dependency on upstream training framework. No hidden pool labels in query().
"""
from __future__ import annotations
import numpy as np
from .acquisition import scores

VERSION = 'grainset_rank_arms_v1'
N_CLASSES = 8
ARMS = ('random', 'least_confidence', 'entropy', 'margin') + tuple(f'mlp_{i}' for i in range(N_CLASSES))
METHODS = {'tailor_div', 'tailor_random_meta'}


def initial_state():
    return np.ones((len(ARMS), N_CLASSES), dtype=np.float64)


def query(pool_ids, probabilities, labeled_labels, alpha, count, seed, method='tailor_div'):
    """Return absolute IDs, arm indices, and fixed per-round reward weights.
    Arms are sampled BEFORE acquiring labels, and static rankings are traversed
    without replacement, skipping IDs already chosen by another arm.
    """
    ids = np.asarray(pool_ids, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(labeled_labels, dtype=np.int64)
    a = np.asarray(alpha, dtype=np.float64)
    if ids.ndim != 1 or len(np.unique(ids)) != len(ids) or not 0 <= count <= len(ids):
        raise ValueError('Invalid pool or batch size')
    if p.shape != (len(ids), N_CLASSES) or not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1, atol=1e-5):
        raise ValueError('Invalid probabilities')
    if y.ndim != 1 or (y < 0).any() or (y >= N_CLASSES).any():
        raise ValueError('Invalid revealed labels')
    if a.shape != initial_state().shape or not np.isfinite(a).all() or (a <= 0).any():
        raise ValueError('Invalid Dirichlet state')
    rng = np.random.default_rng(seed)
    counts = np.bincount(y, minlength=N_CLASSES)
    v = 1.0 / (N_CLASSES * np.maximum(counts, 1))
    if method == 'tailor_div':
        # Independent Dirichlet draws for every slot and arm; no updates within batch.
        draws = np.stack([rng.dirichlet(row, size=count) for row in a], axis=1)
        actions = np.argmax(draws @ v, axis=1)
    elif method == 'tailor_random_meta':
        actions = rng.integers(len(ARMS), size=count)
    else:
        raise ValueError(method)
    ranks = [rng.permutation(len(ids))]
    ranks += [np.argsort(-scores(p, m), kind='stable') for m in ARMS[1:4]]
    ranks += [np.argsort(-p[:, c], kind='stable') for c in range(N_CLASSES)]
    used = np.zeros(len(ids), dtype=bool)
    pointers = np.zeros(len(ARMS), dtype=np.int64)
    selected = np.empty(count, dtype=np.int64)
    for j, arm in enumerate(actions):
        rank = ranks[arm]
        k = pointers[arm]
        while used[rank[k]]:
            k += 1
        idx = rank[k]; pointers[arm] = k+1; used[idx] = True
        selected[j] = ids[idx]
    return selected, actions.astype(np.int64), v


def update(alpha, actions, revealed_labels, gamma=0.9):
    """Update only after ALL chosen IDs have been fixed and annotated."""
    a = np.asarray(alpha, dtype=np.float64)
    arms = np.asarray(actions, dtype=np.int64)
    y = np.asarray(revealed_labels, dtype=np.int64)
    if a.shape != initial_state().shape or not np.isfinite(a).all() or (a <= 0).any() or not 0 < gamma <= 1:
        raise ValueError('Invalid state or gamma')
    if y.ndim != 1 or arms.shape != y.shape or (arms < 0).any() or (arms >= len(ARMS)).any() or (y < 0).any() or (y >= N_CLASSES).any():
        raise ValueError('Invalid observed arm/class pairs')
    counts = np.zeros_like(a, dtype=np.int64)
    np.add.at(counts, (arms, y), 1)
    return gamma*a + counts, counts


def validate_record(record, queried, previous_alpha, labels, weights, gamma):
    """Reject partial/inconsistent state; the atomic selection is source of truth."""
    if record.get('version') != VERSION or record.get('arms') != list(ARMS) or record.get('gamma') != gamma:
        raise ValueError('TAILOR state schema mismatch')
    if record.get('queried_indices') != list(queried):
        raise ValueError('TAILOR state IDs mismatch')
    a = np.asarray(record['alpha_before'], dtype=float)
    np.testing.assert_allclose(a, previous_alpha, rtol=0, atol=1e-10)
    np.testing.assert_allclose(record['class_weights'], weights, rtol=0, atol=1e-12)
    after, observed = update(a, record['arm_indices'], labels, gamma)
    np.testing.assert_allclose(record['alpha_after'], after, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(record['arm_class_counts'], observed)
    return after
