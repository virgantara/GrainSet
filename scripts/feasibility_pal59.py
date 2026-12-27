#!/usr/bin/env python3
"""PAL59 / PASS-AL feasibility: could purity-aware stopping have worked on the finished PAL58 v2 runs?

CPU only, no training, writes one CSV. At every stored acquisition state it simulates drawing k audit
labels from the unlabeled pool. Hidden pool labels are used ONLY to simulate the oracle and to check the answer.

  python scripts/feasibility_pal59.py
  python scripts/feasibility_pal59.py --pattern "pal58v2_*" --audit 100 --grains 500 --kappa 0.5
"""
import argparse, csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PI = np.array([.01, .02, .05, .10])      # impurity rates that the claim must cover (same as the bag protocol)
IM = 7


def error_curve(m, f):
    """Signed purity error of the soft count at impurity rate PI; m: missed IM mass, f: false IM mass."""
    return -PI * np.asarray(m)[..., None] + (1 - PI) * np.asarray(f)[..., None]


def truth(q, y):
    return error_curve((1 - q[y]).mean(), q[~y].mean())


def proposal(q, eps, uniform=False):
    base = np.ones(len(q)) if uniform else np.sqrt(q * (1 - q)) + 1e-12
    return (1 - eps) * base / base.sum() + eps / len(q)


def audit(q, y, w, k, z, reps, rng):
    """reps independent audits of k labels: estimated error curve and its upper bound."""
    ix = rng.choice(len(q), (reps, k), p=w); v = 1 / (len(q) * w[ix]); qi, yi = q[ix], y[ix]
    a, b = yi * (1 - qi) * v, (~yi) * qi * v; A, F = a.mean(1), b.mean(1)
    n1 = np.clip(q.mean() + A - F, .005, .5); n0 = 1 - n1; est = error_curve(A / n1, F / n0)
    ga = -PI * (1 / n1 - A / n1**2)[:, None] + (1 - PI) * (F / n0**2)[:, None]
    gf = -PI * (A / n1**2)[:, None] + (1 - PI) * (1 / n0 - F / n0**2)[:, None]
    cov = ((a * b).mean(1) - A * F)[:, None]
    var = (ga**2 * a.var(1, ddof=1)[:, None] + gf**2 * b.var(1, ddof=1)[:, None] + 2 * ga * gf * cov) / k
    return est, np.abs(est) + z * np.sqrt(np.maximum(var, 0))


def train_labels():
    sys.path.insert(0, str(ROOT / "src"))
    from al.data import read_manifest
    return np.asarray(read_manifest(json.loads((ROOT / "scripts/pal50_final_lock.json").read_text())["data_root"], "train").labels)


def validation_error(acq):
    probs = []
    for p in acq["metadata"]["parent"]:
        with np.load(ROOT / p["path"] / "val_predictions.npz", allow_pickle=False) as z:
            probs.append(z["probabilities"][:, IM].astype(float)); y = z["y_true"] == IM
    return truth(np.mean(probs, 0), y)


def main(labels=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pattern", default="pal58v2_*"); ap.add_argument("--audit", type=int, default=100); ap.add_argument("--grains", type=int, default=500)
    ap.add_argument("--kappa", type=float, default=.5); ap.add_argument("--eps", type=float, default=.1); ap.add_argument("--z", type=float, default=2.33)
    ap.add_argument("--reps", type=int, default=1000); args = ap.parse_args()
    y_all = (train_labels() if labels is None else labels) == IM; limit = args.kappa * np.sqrt(PI * (1 - PI) / args.grains)
    rng = np.random.default_rng(59); rows, paths = [], defaultdict(list)
    for f in sorted((ROOT / "runs").glob(f"{args.pattern}/seed_*/PAL58-*-K3/round_*/acquisition.json")):
        acq = json.loads(f.read_text()); seed, method = f.parents[2].name[5:], f.parents[1].name[6:]
        with open(f.parent / "pool_state.npz", "rb") as h:
            z = np.load(h, allow_pickle=False); pool, q = z["pool_indices"], np.clip(z["probabilities"][:, IM].astype(float), 0, 1)
        y = y_all[pool]; pct = 100 * acq["previous_labeled_count"] / len(y_all); t = truth(q, y); v = validation_error(acq)
        est, ub = audit(q, y, proposal(q, args.eps), args.audit, args.z, args.reps, rng)
        ue, uu = audit(q, y, proposal(q, 1., True), args.audit, args.z, args.reps, rng)
        cert, ok_pool, ok_val = (ub <= limit).all(1), bool((abs(t) <= limit).all()), bool((abs(v) <= limit).all())
        rows.append(dict(seed=seed, method=method, label_pct=round(pct, 2), true_pool=100 * abs(t).mean(), true_val=100 * abs(v).mean(),
                         ratio_pool=(abs(t) / limit).max(), ratio_val=(abs(v) / limit).max(), ok_pool=ok_pool, ok_val=ok_val,
                         est_error=100 * abs(est - t).mean(), est_error_uniform=100 * abs(ue - t).mean(),
                         coverage=(abs(t) <= ub).all(1).mean(), stop_probability=cert.mean(), stop_probability_uniform=(uu <= limit).all(1).mean()))
        paths[seed, method].append((pct, cert, ok_pool, ok_val))
    if not rows:
        raise SystemExit(f"No acquisition states match runs/{args.pattern}")
    out = ROOT / "runs/pal59_feasibility.csv"
    with out.open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"audit={args.audit} labels, sample={args.grains} grains, kappa={args.kappa}, z={args.z}, eps={args.eps}")
    print("limit (pp) at impurity 1/2/5/10%:", np.round(100 * limit, 3))
    print("\nBY STATE, mean over seeds. 'ratio' = worst |error|/limit; below 1 means the model error is acceptable")
    print(f"{'method':9s}{'label%':>7s}{'n':>3s}{'true pool':>10s}{'true val':>9s}{'ratio pool':>11s}{'ratio val':>10s}{'est.err':>8s}{'(uniform)':>10s}{'cover':>6s}{'P(stop)':>8s}{'(uniform)':>10s}")
    group = defaultdict(list)
    for r in rows:
        group[r["method"], round(r["label_pct"] * 2) / 2 if r["method"] != "STR-K3" else round(r["label_pct"])].append(r)
    for (m, b), g in sorted(group.items()):
        a = lambda k: np.mean([r[k] for r in g])
        print(f"{m:9s}{b:7.1f}{len(g):3d}{a('true_pool'):10.3f}{a('true_val'):9.3f}{a('ratio_pool'):11.2f}{a('ratio_val'):10.2f}{a('est_error'):8.3f}{a('est_error_uniform'):10.3f}{a('coverage'):6.2f}{a('stop_probability'):8.2f}{a('stop_probability_uniform'):10.2f}")
    print("\nSTOPPING along each trajectory (first state that passes)")
    for (seed, m), states in sorted(paths.items(), key=lambda x: (x[0][1], x[0][0])):
        states.sort(key=lambda x: x[0]); C = np.array([s[1] for s in states]); any_ = C.any(0); first = C.argmax(0)[any_]
        pcts, okp, okv = (np.array([s[i] for s in states]) for i in (0, 2, 3))
        if any_.any():
            print(f"  seed {seed} {m:9s} stops in {any_.mean():4.0%} of simulations, median at {np.median(pcts[first]):.1f}% labels; "
                  f"wrong stop: {1-okp[first].mean():.1%} (pool truth), {1-okv[first].mean():.1%} (validation truth)")
        else:
            print(f"  seed {seed} {m:9s} never stops before {pcts.max():.1f}%")
    print("\nSaved", out)


if __name__ == "__main__":
    main()
