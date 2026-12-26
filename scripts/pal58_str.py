"""PAL58 / STR-AL selection logic (NumPy only; no GrainSet or GPU dependency).

STR-AL = BADGE on a committee-mean posterior + Surprise-Triggered Retraining:
labels are revealed in BADGE order and the committee is retrained as soon as it
has mispredicted alpha*|L| of the newly revealed labels.
"""
import numpy as np

VERSION = "pal58_str_v1"
REPORTED = (5, 10, 20, 30, 40)
# Fixed-schedule control: same acquisition and committee, no trigger.
FIXED = (3, 4, 5, 6.5, 8, 10, 15, 20, 25, 30, 35, 40)
# method -> (retraining schedule, committee size)
METHODS = {
    "PAL58-BADGE-K1": ("coarse", 1),
    "PAL58-BADGE-K3": ("coarse", 3),
    "PAL58-FIXED-K3": ("fixed", 3),
    "PAL58-STR-K1": ("str", 1),
    "PAL58-STR-K3": ("str", 3),
}
PILOT = ("PAL58-BADGE-K3", "PAL58-FIXED-K3", "PAL58-STR-K3")


def softmax(z):
    z = np.asarray(z, np.float64)
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def consensus(probabilities):
    p = np.mean(np.asarray(probabilities, np.float64), axis=0)
    if p.ndim != 2 or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("expected K x N x C finite probabilities")
    return p / p.sum(1, keepdims=True)


def consensus_logits(p):
    """softmax(consensus_logits(p)) == p, so the audited PAL54 BADGE code is reused as is."""
    return np.log(np.maximum(p, 1e-300))


def limit_for(schedule, labeled, n, end=40):
    """Labels that may be revealed before the next forced retraining."""
    grid = FIXED if schedule == "fixed" else REPORTED
    return next(round(n * b / 100) for b in grid if round(n * b / 100) > labeled) - labeled


def next_batch(ordered_ids, committee_prediction, reveal, labeled_count, limit, *, alpha=0.1, minimum=1):
    """Surprise trigger. ordered_ids: consensus_badge output (length >= limit is not required).

    committee_prediction: dict id -> argmax of the committee posterior, fixed BEFORE any label is revealed.
    reveal(id) -> label: the oracle. Called once per returned ID, in order; never for an ID that is not returned.
    limit: labels left before the next reported budget, so 5/10/20/30/40% are hit exactly.
    Returns (ids, labels, wrong_count). Every revealed label counts toward the budget.
    """
    if not (alpha > 0 and 0 < minimum and 0 < limit and labeled_count > 0):
        raise ValueError("bad trigger parameters")
    ids, labels, wrong = [], [], 0
    for i in list(ordered_ids)[:limit]:
        y = int(reveal(int(i))); ids.append(int(i)); labels.append(y)
        wrong += int(y != int(committee_prediction[int(i)]))
        # A tail shorter than `minimum` is absorbed, so no tiny round precedes a reported budget.
        if len(ids) >= minimum and limit - len(ids) >= minimum and wrong >= alpha * labeled_count:
            break
    return ids, labels, wrong
