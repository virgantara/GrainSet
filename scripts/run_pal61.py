#!/usr/bin/env python3
"""PAL61: Random, Margin and TAILOR with exactly the PAL58 v2 training, as fair baselines.

Only the acquisition rule changes. Trainer, 2% start, seeds, budgets, committee, schedule and the full
50 epochs (no early stopping) are those of run_pal58v2.py, which is reused unchanged.
  PAL61-RANDOM-K1, PAL61-MARGIN-K1, PAL61-TAILOR-K1    compare with PAL58-BADGE-K1  (1 model, 5/10/20/30/40%)
  PAL61-MARGIN-FIXED-K3, PAL61-TAILOR-FIXED-K3         compare with PAL58-FIXED-K3  (committee of 3, dense schedule)
Margin uses the committee-mean posterior. TAILOR runs the unmodified author code (external/TAILOR) on the
committee-mean posterior and member-0 features; as in the author code, labels are revealed inside a batch.

python scripts/run_pal61.py --seeds 50 --run-name pal61_a --prune-internal
Other options are those of run_pal58.py. Report: python scripts/report_pal61.py
"""
import argparse, sys
from pathlib import Path
from unittest import mock
import numpy as np
import run_pal58 as r
import run_pal58v2 as v2

METHODS = {"PAL61-RANDOM-K1": ("coarse", 1), "PAL61-MARGIN-K1": ("coarse", 1), "PAL61-TAILOR-K1": ("coarse", 1),
           "PAL61-MARGIN-FIXED-K3": ("fixed", 3), "PAL61-TAILOR-FIXED-K3": ("fixed", 3)}
t, require, read = r.p.t, r.require, r.read
_acquire = r.acquire


def random_select(ids, h, logits, count, seed, device="cpu"):
    return np.random.default_rng(seed).permutation(np.asarray(ids))[:count], dict(rule="random")


def margin_select(ids, h, logits, count, seed, device="cpu"):
    top = np.sort(np.exp(logits), 1)[:, -2:]      # logits are log posteriors; ties keep manifest order
    return np.asarray(ids)[np.argsort(top[:, 1] - top[:, 0], kind="stable")[:count]], dict(rule="margin")


def tailor_state(parent):
    """Reward statistics after the previous round; the author's initial state at the 2% warm-up."""
    f = parent / "acquisition.json"
    return np.asarray(read(f)["diagnostics"]["tailor"]["stats_after"]) if f.exists() else t.initial_state()


def acquire(path, parent, previous, seed, method, proto, ctx, data, device, cfg):
    kind = method.split("-")[1]; manifest = data["rgb"][0]

    def tailor_select(ids, h, logits, count, sd, device="cpu"):
        known = np.sort(np.asarray(previous, np.int64)); hk, qk = r.committee_infer(parent, METHODS[method][1], manifest, known, proto, device)
        p, z = np.empty((len(manifest), 8), np.float32), np.empty((len(manifest), h.shape[1]), np.float32)
        p[ids], z[ids], p[known], z[known] = np.exp(logits), h, qk, hk; before = tailor_state(parent)
        got, arms, w, after, counts, source = t.query(p, z, manifest.labels, previous, before, count, sd)
        return got, dict(rule="tailor", tailor=dict(version=t.VERSION, arms=list(t.ARMS), gamma=t.GAMMA, provenance=source, queried_indices=got.tolist(),
                         arm_indices=arms.tolist(), class_weights=w.tolist(), stats_before=before.tolist(), stats_after=after.tolist(), arm_class_counts=counts.tolist()))

    rule = dict(RANDOM=random_select, MARGIN=margin_select, TAILOR=tailor_select)[kind]
    with mock.patch.object(r.badge, "select", rule):
        q = _acquire(path, parent, previous, seed, method, proto, ctx, data, device, cfg)
    if kind == "TAILOR":      # also on resume
        y = np.asarray(manifest.labels); got = q["queried_indices"]
        t.validate_record(q["diagnostics"]["tailor"], got, tailor_state(parent), y[got], t.class_weights(y[previous]), t.GAMMA)
    return q


def main():
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--run-name", default="pal61"); ap.add_argument("--methods", nargs="+", choices=list(METHODS), default=list(METHODS))
    ap.add_argument("--seeds", nargs="+", default=["50", "51", "52", "53", "54"])
    own, rest = ap.parse_known_args()
    if "-h" in rest or "--help" in rest:
        print(__doc__); return
    if not own.run_name.startswith("pal61"):
        ap.error("--run-name must start with pal61")
    if any("TAILOR" in m for m in own.methods):
        r.p.preflight(["TAILOR"])
    version = "pal61_fair_baselines_v1_" + r.sha(Path(__file__))[:16] + "_" + r.sha(Path(v2.__file__))[:16]      # recorded in provenance.json
    argv = [sys.argv[0], *rest, "--seeds", *own.seeds, "--methods", *own.methods, "--run-name", own.run_name]
    with mock.patch.dict(r.s.METHODS, METHODS), mock.patch.object(r, "acquire", acquire), mock.patch.object(r, "fit", v2.fit), \
         mock.patch.object(r.s, "VERSION", version), mock.patch.object(sys, "argv", argv):
        r.main()


if __name__ == "__main__":
    main()
