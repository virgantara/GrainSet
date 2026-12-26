#!/usr/bin/env python3
"""PAL58 report: curves, nAULC and paired seed differences. Reads CSV only, no GPU."""
import argparse, csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
METRICS = {"macro_f1": 1, "impurity_mae_pp_soft": -1, "impurity_mae_pp_hard": -1, "recall_im": 1}   # sign: +1 higher is better
PAIRS = (("PAL58-STR-K3", "PAL58-BADGE-K3"), ("PAL58-STR-K3", "PAL58-FIXED-K3"), ("PAL58-FIXED-K3", "PAL58-BADGE-K3"),
         ("PAL58-STR-K3", "PAL58-BADGE-K1"), ("PAL58-STR-K1", "PAL58-BADGE-K1"), ("PAL58-BADGE-K3", "PAL58-BADGE-K1"))


def read(f):
    with f.open(newline="") as h:
        return list(csv.DictReader(h))


def write(f, rows):
    if rows:
        with f.open("w", newline="") as h:
            w = csv.DictWriter(h, fieldnames=list(dict.fromkeys(k for r in rows for k in r))); w.writeheader(); w.writerows(rows)


def aulc(points, end):
    bs = [b for b in (5, 10, 20, 30, 40) if b <= end]
    if not all(b in points for b in bs):
        return None
    return sum((points[u] + points[v]) / 2 * (v - u) for u, v in zip(bs, bs[1:])) / (end - 5)


def analyse(rows, prefix, out, tag):
    val = defaultdict(dict)     # (method, metric, seed) -> {budget: value}
    for r in rows:
        for m in METRICS:
            val[r["method"], m, int(r["seed"])][int(r["label_pct"])] = float(r[prefix + m])
    cell = lambda m, k, sd, c: val.get((m, k, sd), {}).get(c) if isinstance(c, int) else aulc(val.get((m, k, sd), {}), int(c.split("-")[1]))
    cols = [5, 10, 20, 30, 40, "nAULC_5-10", "nAULC_5-40"]; seeds = sorted({k[2] for k in val}); methods = sorted({k[0] for k in val})
    summary, paired = [], []
    for k, sign in METRICS.items():
        for c in cols:
            for m in methods:
                x = [v for v in (cell(m, k, sd, c) for sd in seeds) if v is not None]
                if x:
                    summary.append(dict(metric=k, at=c, method=m, n=len(x), mean=np.mean(x), sd=np.std(x, ddof=1) if len(x) > 1 else ""))
            for new, ref in PAIRS:
                d = [sign * (u - v) for u, v in ((cell(new, k, sd, c), cell(ref, k, sd, c)) for sd in seeds) if u is not None and v is not None]
                if not d:
                    continue
                row = dict(metric=k, at=c, new=new, ref=ref, n=len(d), improvement=np.mean(d), wins=sum(x > 0 for x in d), ci95_low="", ci95_high="", p_paired_t="")
                if len(d) > 1 and np.std(d) > 0:
                    half = stats.t.ppf(.975, len(d) - 1) * stats.sem(d)
                    row.update(ci95_low=np.mean(d) - half, ci95_high=np.mean(d) + half, p_paired_t=stats.ttest_1samp(d, 0).pvalue)
                paired.append(row)
    write(out / f"{tag}_summary.csv", summary); write(out / f"{tag}_paired.csv", paired)
    print(f"\n== {tag}: seeds {seeds} (improvement > 0 means the first method is better; p not corrected for multiplicity)")
    for r in paired:
        if r["metric"] in ("macro_f1", "impurity_mae_pp_soft"):
            tail = "" if r["p_paired_t"] == "" else f" [{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}] p={r['p_paired_t']:.4f}"
            print(f"{r['metric']:22s} {str(r['at']):11s} {r['new']} vs {r['ref']}: {r['improvement']:+.4f}{tail} wins {r['wins']}/{r['n']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("--run-name", default="pal58_str"); args = ap.parse_args()
    out = ROOT / "runs" / args.run_name
    rows = [r for f in sorted(out.glob("seed_*/PAL58-*/curve.csv")) for r in read(f)]
    if not rows:
        raise SystemExit(f"No finished budgets in {out}")
    write(out / "development_combined.csv", rows)
    write(out / "rounds_combined.csv", [r for f in sorted(out.glob("seed_*/PAL58-*/rounds.csv")) for r in read(f)])
    analyse(rows, "val_", out, "development")
    cost = defaultdict(float)
    for r in rows:
        cost[r["method"], r["seed"]] += (float(r["training_seconds"]) + float(r["total_acquisition_seconds"])) / 3600
    print("\nGPU hours per seed (2% warm-up counted in every method):")
    for m in sorted({k[0] for k in cost}):
        print(f"  {m}: {np.mean([v for k, v in cost.items() if k[0] == m]):.2f}")
    t = out / "test/test_combined.csv"
    if t.exists():
        analyse(read(t), "test_", out, "test")


if __name__ == "__main__":
    main()
