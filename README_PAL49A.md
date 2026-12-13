# PAL49-A: Fixed quantification quota ablation

Derived from the exact PAL48-B runner archived in GrainSet_PAL48B_20261213_072627.zip. Existing PAL48-B files are not modified. Original runner SHA-256: `87cd48e22e8e5973e4af4cca97344744ffefdda1f9b5f555ce624350d7919c3b`. The new runner verifies the installed PAL48-B source.

Prerequisites: completed PAL48-A and PAL48-S, local checkpoints, existing PAL48-B dependencies, original RMS runtime, GrainSet environment.

Run (Bash):
```bash
set -o pipefail
python scripts/run_pal49a.py --rho 10 --max-budget 40 --dry-run && \
python scripts/run_pal49a.py --rho 50 --max-budget 40 --dry-run && \
/usr/bin/time -v python -u scripts/run_pal49a.py --rho 10 --max-budget 40 2>&1 | tee pal49a_rho10.log && \
/usr/bin/time -v python -u scripts/run_pal49a.py --rho 50 --max-budget 40 2>&1 | tee pal49a_rho50.log
```

Each quota trains four Lite targets and four Full targets plus three Full auxiliary selectors, for 11 new models. Both reuse the existing 5% RGB and fusion checkpoints. Quota 0% is S05/S06, quota 25% is PAL48-B Lite-Fisher/Full-Fisher. Compare these separately; no old stages are copied or modified.

New output: runs/pal49a/rho_10/seed_42 and runs/pal49a/rho_50/seed_42, with summary.csv, integrated.csv and acquisition_classes.csv. `--cases Lite-Fisher` or `--cases Full-Fisher` is optional. Resume uses inherited validation. No GPU integration test was performed for this patch. Python 3.9 syntax and quota arithmetic were checked offline.
