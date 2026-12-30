#!/usr/bin/env python3
"""Ringkasan akhir PAL58 v2, PAL59, PAL60: validasi dan test. Hanya membaca hasil (CPU).

python scripts/report_final.py
Pembanding utama yang ditetapkan sebelum test dibuka: FIXED-K3 vs BADGE-K1 pada nAULC 5-40% Macro-F1.
"""
import csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats
import pal59_pass as c

ROOT = Path(__file__).resolve().parents[1]
B = (5, 10, 20, 30, 40)
STUDIES = (("PAL58 v2", "pal58v2_*", (("FIXED-K3", "BADGE-K1"), ("BADGE-K3", "BADGE-K1"), ("FIXED-K3", "BADGE-K3")), 40),
           ("PAL59 (audit mulai 2%)", "pal59*", (("PASS-K3", "FIXED-K3"), ("CASC-K3", "PASS-K3")), 10),
           ("PAL60 (audit mulai 4%, final)", "pal60*", (("PASS-K3", "FIXED-K3"),), 10))


def read(f):
    with f.open(newline="") as h:
        return list(csv.DictReader(h))


def aulc(d, end):
    b = [x for x in B if x <= end]
    return sum((v - u) * (d[u] + d[v]) / 2 for u, v in zip(b, b[1:])) / (end - 5) if all(x in d for x in b) else None


def load(pattern, split, metric):
    val, rows = defaultdict(dict), []
    where = "seed_*/PAL5*-*/curve.csv" if split == "val" else "test/test_combined.csv"
    for f in sorted((ROOT / "runs").glob(f"{pattern}/{where}")):
        rows += read(f)
    for r in rows:
        if r["label_pct"] != "stop":
            val[r["method"].split("-", 1)[1], int(r["seed"])][int(r["label_pct"])] = float(r[f"{split}_{metric}"])
    return val


def paired(val, pairs, end, sign):
    for new, ref in pairs:
        seeds = sorted({s for m, s in val if m == new} & {s for m, s in val if m == ref})
        for at in [b for b in B if b <= end] + [f"nAULC 5-{e}" for e in (10, 40) if e <= end]:
            get = lambda m, s: val[m, s].get(at) if isinstance(at, int) else aulc(val[m, s], int(at.split("-")[1]))
            d = np.array([sign * (get(new, s) - get(ref, s)) for s in seeds if get(new, s) is not None and get(ref, s) is not None])
            if len(d):
                tail = ""
                if len(d) > 1 and d.std() > 0:
                    w = stats.t.ppf(.975, len(d) - 1) * stats.sem(d); tail = f" CI95 [{d.mean() - w:+.3f}, {d.mean() + w:+.3f}] p={stats.ttest_1samp(d, 0).pvalue:.4f}"
                print(f"    {new:8s} vs {ref:8s} {str(at) + ('%' if isinstance(at, int) else ''):10s} {d.mean():+.3f} menang {(d > 0).sum()}/{len(d)}{tail}")


def main():
    for title, pattern, pairs, end in STUDIES:
        for split in ("val", "test"):
            for metric, name, sign in (("macro_f1", "Macro-F1", 1), ("impurity_mae_pp_soft", "Impurity MAE soft", -1)):
                val = load(pattern, split, metric); print(f"\n== {title} | {split.upper()} | {name}")
                if not val:
                    print("    belum ada"); continue
                for m in sorted({k[0] for k in val}):
                    seeds = sorted(s for x, s in val if x == m); cell = []
                    for b in B:
                        x = [val[m, s][b] for s in seeds if b in val[m, s]]
                        if x: cell.append(f"{b}% {np.mean(x):.3f}" + (f"±{np.std(x, ddof=1):.3f}" if len(x) > 1 else "") + f" (n={len(x)})")
                    print(f"    {m:8s} " + "  ".join(cell))
                print("  Selisih berpasangan (positif = metode pertama lebih baik; p belum dikoreksi)"); paired(val, pairs, end, sign)
    print("\n== Titik berhenti PASS-K3 di TEST (rasio < 1 = error purity di bawah batas)")
    limit = c.limit_curve(500, .5); found = False
    for f in sorted((ROOT / "runs").glob("pal[56][09]*/test/seed_*/PAL59-PASS-K3/predictions_stop.npz")):
        found = True; folder = f.parents[3]; seed = f.parents[1].name
        with np.load(f, allow_pickle=False) as z:
            ratio = c.true_ratio(z["probabilities"][:, c.IM].astype(float), z["y_true"] == c.IM, limit)
        stop = json.loads((folder / seed / "PAL59-PASS-K3/stop.json").read_text())
        row = next(r for r in read(folder / "test/test_combined.csv") if (f"seed_{r['seed']}", r["method"], r["label_pct"]) == (seed, "PAL59-PASS-K3", "stop"))
        print(f"  {folder.name:9s} {seed} label terpakai {stop['labels_spent_pct']:.2f}%  F1 {float(row['test_macro_f1']):.2f}  impurity MAE {float(row['test_impurity_mae_pp_soft']):.4f}  "
              f"rasio test {ratio:.2f}  rasio validasi {stop['val_true_ratio']:.2f}  batas atas {stop['certificate']['worst_ratio']:.2f}")
    if not found:
        print("    belum ada")
    print("\n== Waktu GPU per seed sampai budget tertinggi (jam; run paralel memperbesar angka ini)")
    cost = defaultdict(float)
    for f in sorted((ROOT / "runs").glob("pal58v2_*/seed_*/PAL58-*/curve.csv")):
        for r in read(f):
            cost[r["method"], r["seed"]] += (float(r["training_seconds"]) + float(r["total_acquisition_seconds"])) / 3600
    for m in sorted({k[0] for k in cost}):
        print(f"  {m}: {np.mean([v for k, v in cost.items() if k[0] == m]):.2f}")


if __name__ == "__main__":
    main()
