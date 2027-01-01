#!/usr/bin/env python3
"""Laporan PAL61 + PAL58 v2: BADGE melawan Random, Margin, TAILOR dengan pelatihan yang sama. Hanya membaca hasil.

python scripts/report_pal61.py                -> validasi (aman saat training berjalan)
python scripts/report_pal61.py --split test   -> test
"""
import argparse
from collections import defaultdict
from pathlib import Path
import report_final as f

GROUPS = (("Pelatihan standar (1 model, jadwal 5/10/20/30/40%)", "BADGE-K1", ("RANDOM-K1", "MARGIN-K1", "TAILOR-K1")),
          ("Komite 3 model + jadwal rapat", "FIXED-K3", ("MARGIN-FIXED-K3", "TAILOR-FIXED-K3")),
          ("Usulan vs pelatihan standar", "FIXED-K3", ("BADGE-K1", "RANDOM-K1", "MARGIN-K1", "TAILOR-K1")),
          ("Efek pelatihan pada Margin", "MARGIN-FIXED-K3", ("MARGIN-K1",)), ("Efek pelatihan pada TAILOR", "TAILOR-FIXED-K3", ("TAILOR-K1",)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("val", "test"), default="val"); split = ap.parse_args().split; runs = f.ROOT / "runs"
    if split == "val":
        print("KEMAJUAN PAL61")
        for g in sorted(runs.glob("pal61*/seed_*/PAL61-*/rounds.csv")):
            x = f.read(g)[-1]; print(f"  seed {x['seed']} {x['method'][6:]:16s} putaran {x['round']:>2s}  label {float(x['label_pct']):5.2f}%  F1 {float(x['val_macro_f1']):.2f}")
    where = "seed_*/PAL*-*/curve.csv" if split == "val" else "test/test_combined.csv"
    rows = [r for pat in ("pal58v2_*", "pal61*") for g in sorted(runs.glob(f"{pat}/{where}")) for r in f.read(g)]
    for metric, name, sign in (("macro_f1", "Macro-F1 (%)", 1), ("impurity_mae_pp_soft", "Impurity MAE soft (pp)", -1)):
        val = defaultdict(dict)
        for r in rows:
            val[r["method"].split("-", 1)[1], int(r["seed"])][int(r["label_pct"])] = float(r[f"{split}_{metric}"])
        print(f"\n== {split.upper()} | {name}")
        for m in sorted({k[0] for k in val}):
            cells = []
            for b in f.B:
                x = [v[b] for (n, _), v in val.items() if n == m and b in v]
                if x: cells.append(f"{b}% {f.np.mean(x):.3f}" + (f"±{f.np.std(x, ddof=1):.3f}" if len(x) > 1 else "") + f" (n={len(x)})")
            print(f"    {m:16s} " + "  ".join(cells))
        for title, ref, others in GROUPS:
            print(f"  {title}: selisih positif = {ref} lebih baik; p belum dikoreksi"); f.paired(val, [(ref, o) for o in others], 40, sign)


if __name__ == "__main__":
    main()
