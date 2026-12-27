#!/usr/bin/env python3
"""Laporan PAL59 dari semua folder runs/pal59*. Hanya membaca hasil; aman saat training berjalan.

python scripts/report_pal59.py              -> validasi
python scripts/report_pal59.py --split test -> test (setelah --test-only)
"""
import argparse, csv, json
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
M = ("BADGE-K1", "FIXED-K3", "PASS-K3", "CASC-K3")
PAIRS = (("PASS-K3", "FIXED-K3"), ("CASC-K3", "PASS-K3"), ("CASC-K3", "FIXED-K3"), ("PASS-K3", "BADGE-K1"), ("FIXED-K3", "BADGE-K1"))


def read(f):
    with f.open(newline="") as h:
        return list(csv.DictReader(h))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pattern", default="pal59*"); ap.add_argument("--split", choices=("val", "test"), default="val"); args = ap.parse_args()
    runs, sp = ROOT / "runs", args.split + "_"; val = {}
    if args.split == "val":
        print("KEMAJUAN")
        for f in sorted(runs.glob(f"{args.pattern}/seed_*/PAL59-*/rounds.csv")):
            x = read(f)[-1]; print(f"  seed {x['seed']} {x['method'][6:]:9s} putaran {x['round']:>2s}  label {float(x['label_pct']):5.2f}%  F1 {float(x['val_macro_f1']):.2f}")
    files = runs.glob(f"{args.pattern}/seed_*/PAL59-*/curve.csv") if args.split == "val" else runs.glob(f"{args.pattern}/test/test_combined.csv")
    for f in sorted(files):
        for x in read(f):
            if x["label_pct"] != "stop":
                val[int(x["seed"]), x["method"][6:], int(x["label_pct"])] = {"f1": float(x[sp + "macro_f1"]), "imp": float(x[sp + "impurity_mae_pp_soft"])}
    seeds = sorted({k[0] for k in val})

    def get(s, m, b, k):
        if b == "5-10":
            u, v = get(s, m, 5, k), get(s, m, 10, k); return None if u is None or v is None else (u + v) / 2
        return val[s, m, b][k] if (s, m, b) in val else None

    for k, name, sign in (("f1", "MACRO-F1 (%)", 1), ("imp", "IMPURITY MAE soft (pp)", -1)):
        print(f"\n{name}\n  {'budget':7s}{'seed':>5s}" + "".join(f"{m:>11s}" for m in M))
        for b in (5, 10, "5-10"):
            for s in seeds:
                x = [get(s, m, b, k) for m in M]
                if any(v is not None for v in x):
                    print(f"  {str(b) + '%':7s}{s:5d}" + "".join(f"{v:11.4f}" if v is not None else f"{'-':>11s}" for v in x))
        print("  Selisih berpasangan (positif = metode pertama lebih baik)")
        for new, ref in PAIRS:
            for b in (5, 10, "5-10"):
                d = [sign * (get(s, new, b, k) - get(s, ref, b, k)) for s in seeds if get(s, new, b, k) is not None and get(s, ref, b, k) is not None]
                if d:
                    tail = ""
                    if len(d) > 1 and np.std(d) > 0:
                        w = stats.t.ppf(.975, len(d) - 1) * stats.sem(d); tail = f" CI95 [{np.mean(d) - w:+.4f}, {np.mean(d) + w:+.4f}] p={stats.ttest_1samp(d, 0).pvalue:.4f}"
                    print(f"    {new:8s} vs {ref:8s} {str(b) + '%':6s} {np.mean(d):+.4f} menang {sum(x > 0 for x in d)}/{len(d)}{tail}")
    print("\nTITIK BERHENTI (rasio validasi < 1 berarti berhentinya benar)")
    for f in sorted(runs.glob(f"{args.pattern}/seed_*/PAL59-PASS-K3/stop.json")):
        x = json.loads(f.read_text())
        print(f"  seed {x['seed']}  komite di {x['committee_label_pct']:.2f}% label, label terpakai {x['labels_spent_pct']:.2f}%, F1 {x['val_macro_f1']:.2f}, "
              f"impurity MAE {x['val_impurity_mae_pp_soft']:.4f}, rasio batas atas {x['certificate']['worst_ratio']:.2f}, rasio validasi {x['val_true_ratio']:.2f}")


if __name__ == "__main__":
    main()
