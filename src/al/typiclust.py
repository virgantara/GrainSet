"""TypiClust selector adapted from Hacohen, Dekel & Weinshall (ICML 2022).
Reference: https://github.com/avihu111/TypiClust (MIT).
Independent implementation of clustering + cyclic density selection; CPU sklearn.
No ground truth or validation/test data enters the selector.
"""
from __future__ import annotations
from collections import deque
import time
import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

METHODS = ('typiclust_classifier', 'typiclust_morphology')


def _typical_pick(x, ids):
    """Exact squared-L2 typicality on the remaining members of one cluster."""
    n = len(ids)
    if n == 1:
        return int(ids[0])
    k = min(20, n // 2)
    v = x[ids]
    if n <= 2048:
        d = pairwise_distances(v, metric='euclidean', squared=True)
        np.fill_diagonal(d, np.inf)
        avg = np.partition(d, k-1, axis=1)[:, :k].mean(axis=1)
    else:
        # Bound memory in unusually large clusters. X=None excludes self.
        nn = NearestNeighbors(n_neighbors=k, algorithm='brute', metric='euclidean', n_jobs=1).fit(v)
        d, _ = nn.kneighbors()
        avg = np.square(d).mean(axis=1)
    return int(ids[np.argmin(avg)])


def select_from_clusters(x, assignments, labeled_count, count, min_size=5):
    """Return local rows, preserving official static cluster priority/cycling.
    Labeled rows precede unlabeled rows. Exclude small clusters until necessary;
    skip exhausted clusters and accept singleton members for large-batch PAL.
    """
    x = np.asarray(x, dtype=np.float32)
    assignments = np.asarray(assignments, dtype=np.int64)
    if x.ndim != 2 or assignments.shape != (len(x),) or not np.isfinite(x).all():
        raise ValueError('Invalid features or cluster assignments')
    if not 0 <= labeled_count <= len(x) or not 0 <= count <= len(x)-labeled_count:
        raise ValueError('Invalid label budget')
    members = {int(c): np.flatnonzero(assignments == c) for c in np.unique(assignments)}
    ordered = sorted(members, key=lambda c: (int((members[c] < labeled_count).sum()), -len(members[c]), c))
    available = {c: members[c][members[c] >= labeled_count] for c in ordered}
    primary = deque(c for c in ordered if len(members[c]) > min_size and len(available[c]))
    fallback = deque(c for c in ordered if len(members[c]) <= min_size and len(available[c]))
    initial_primary = len(primary)
    selected = []; fallback_picks = 0; exhausted = 0
    while len(selected) < count:
        queue = primary if primary else fallback
        if not queue:
            raise AssertionError('Insufficient available samples')
        c = queue.popleft()
        ids = available[c]
        pick = _typical_pick(x, ids)
        selected.append(pick)
        if len(selected) % 250 == 0:
            print(f'[TypiClust] selected {len(selected)}/{count}', flush=True)
        if queue is fallback:
            fallback_picks += 1
        available[c] = ids[ids != pick]
        if len(available[c]):
            queue.append(c)
        else:
            exhausted += 1
    return np.asarray(selected, dtype=np.int64), dict(eligible_clusters=initial_primary,
        exhausted_clusters=exhausted, small_cluster_fallback_picks=fallback_picks,
        selected_clusters=len(set(assignments[selected].tolist())))


def query(unlabeled_features, labeled_features, count, seed=42, max_clusters=500,
          threads=4, normalize=True):
    """Return positions in U, not global manifest IDs; no probabilities used."""
    t = time.perf_counter()
    u = np.asarray(unlabeled_features, dtype=np.float32)
    l = np.asarray(labeled_features, dtype=np.float32)
    if u.ndim != 2 or l.ndim != 2 or u.shape[1] != l.shape[1] or u.shape[1] == 0:
        raise ValueError('L and U must have matching feature dimensions')
    if not 0 < count <= len(u) or max_clusters < 1 or threads < 1:
        raise ValueError('Invalid TypiClust options')
    x = np.concatenate([l, u])
    if not np.isfinite(x).all():
        raise ValueError('Non-finite feature values')
    if normalize:
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    k = min(len(l)+count, max_clusters, len(x))
    with threadpool_limits(limits=threads):
        if k <= 50:
            km = KMeans(n_clusters=k, n_init=3, random_state=seed)
        else:
            km = MiniBatchKMeans(n_clusters=k, batch_size=5000, n_init=3, random_state=seed)
        assignments = km.fit_predict(x)
        cluster_seconds = time.perf_counter()-t
        print(f'[TypiClust] clustered {len(x)} rows into {len(np.unique(assignments))}/{k} clusters in {cluster_seconds:.2f}s', flush=True)
        picked, diagnostics = select_from_clusters(x, assignments, len(l), count)
    picked -= len(l)
    if len(np.unique(picked)) != count or (picked < 0).any() or (picked >= len(u)).any():
        raise AssertionError('Invalid TypiClust selection')
    diagnostics.update(requested_clusters=k, actual_clusters=int(len(np.unique(assignments))),
        cluster_seconds=cluster_seconds, selector_seconds=time.perf_counter()-t-cluster_seconds,
        feature_dim=int(x.shape[1]), candidate_count=len(u), labeled_count=len(l),
        selected_count=count, normalization='l2' if normalize else 'none_standardized_cache',
        random_state=seed, max_clusters=max_clusters, threads=threads,
        min_cluster_size_exclusive=5, max_neighbors=20, n_init=3,
        backend='sklearn_cpu', distance='squared_euclidean', priority='static_cyclic_skip_exhausted')
    return picked, diagnostics
