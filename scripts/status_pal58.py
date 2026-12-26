#!/usr/bin/env python3
"""Hasil sementara PAL58. Hanya membaca CSV; aman saat training berjalan.

python scripts/status_pal58.py             -> folder runs/pal58v2*
python scripts/status_pal58.py pal58_str   -> folder runs/pal58_str* (v1)
"""
import csv, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1] / "runs"
PREFIX = sys.argv[1] if len(sys.argv) > 1 else "pal58v2"
M = ("BADGE-K3", "FIXED-K3", "STR-K3")


def read(f):
    with f.open(newline="") as h:
        return list(csv.DictReader(h))


val = {}
print("KEMAJUAN (putaran terakhir)")
for f in sorted(ROOT.glob(PREFIX + "*/seed_*/PAL58-*/rounds.csv")):
    rows = read(f)
    if rows:
        r = rows[-1]
        print(f"  seed {r['seed']} {r['method'][6:]:9s} putaran {r['round']:>2s}  label {float(r['label_pct']):5.2f}%  F1 {float(r['val_macro_f1']):.2f}")
for f in sorted(ROOT.glob(PREFIX + "*/seed_*/PAL58-*/curve.csv")):
    for r in read(f):
        val[int(r["seed"]), r["method"][6:], int(r["label_pct"])] = (float(r["val_macro_f1"]), float(r["val_impurity_mae_pp_soft"]), int(r["retrainings"]))


def get(s, m, b):
    """b = 5, 10, atau "5-10" (nAULC 5-10% = rata-rata kedua titik)."""
    if b != "5-10":
        return val.get((s, m, b))
    u, v = val.get((s, m, 5)), val.get((s, m, 10))
    return tuple((p + q) / 2 for p, q in zip(u, v)) if u and v else None


seeds = sorted({k[0] for k in val})
for i, name, sign in ((0, "MACRO-F1 (%), makin tinggi makin baik", 1), (1, "IMPURITY MAE soft (pp), makin rendah makin baik", -1)):
    print("\n" + name)
    print(f"  {'budget':7s}{'seed':>5s}" + "".join(f"{m:>11s}" for m in M) + f"{'STR>BADGE':>12s}{'STR>FIXED':>12s}")
    for b in (5, 10, "5-10"):
        gain = {"BADGE-K3": [], "FIXED-K3": []}
        for s in seeds:
            x = [get(s, m, b) for m in M]
            if not any(x):
                continue
            line = f"  {str(b)+'%':7s}{s:5d}" + "".join(f"{v[i]:11.4f}" if v else f"{'-':>11s}" for v in x)
            for k, ref in enumerate(gain):
                if x[k] and x[2]:
                    d = sign * (x[2][i] - x[k][i]); gain[ref].append(d); line += f"{d:+12.4f}"
                else:
                    line += f"{'-':>12s}"
            print(line)
        if any(gain.values()):
            print(f"  {'':7s}{'rata2':>5s}{'':33s}" + "".join(f"{sum(g)/len(g):+12.4f}" if g else f"{'-':>12s}" for g in gain.values()))
print("\nJumlah retraining sampai 10%:", {f"seed {s} {m}": val[s, m, 10][2] for s in seeds for m in M if (s, m, 10) in val})
print("Selisih positif = STR lebih baik.")
