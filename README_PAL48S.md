# PAL48-S — scheduled switching diagnostic (seed 42)

This runner branches from the two **completed PAL48-A morphology-only 5%** stages, not the historical RGB/fusion 5% sets or any 10% selections. All six new acquisitions are online and all six new 10% classifiers are RGB ResNet50. The transition occurs at a predetermined 5% budget; it is not a learned adaptive policy.

| Case | First query (reused) | Second query (new) |
|---|---|---|
| S01 | Morphology Margin | RGB Margin |
| S02 | Morphology Margin | Fusion Margin |
| S03 | Morphology RMS | RGB RMS |
| S04 | Morphology RMS | Fusion RMS |
| S05 | Morphology Margin | RGB RMS |
| S06 | Morphology Margin | Fusion RMS |

S02/S06 share one newly trained fusion selector at 5%; S04 uses a different 5% labeled set and its own selector. Six 10% target trainings + two 5% fusion trainings = eight new model trainings. The 5% RGB target already trained by PAL48-A is the second-round acquisition model in S01/S03/S05. All models use the same training protocol and initialization seeds as PAL48-A, with fresh ImageNet initialization for new CNN training. RMS calls the original pinned author selector (unified training, no CMaM).

## Run

From the original GrainSet repository with intact PAL48-A results/checkpoints, PAL47 reference configs, pinned OO4AL and morphology cache:

```bash
conda activate grainset-env
unset OUTPUT
export CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
set -o pipefail
python scripts/run_pal48s.py --dry-run && \
/usr/bin/time -v python -u scripts/run_pal48s.py 2>&1 | tee pal48s_full.log
```

Optional single case: `python -u scripts/run_pal48s.py --cases S01`. Rerun the default command to finish all cases. Only seed 42 and the 10% end budget are supported; no `--max-budget` option. Do not run this alongside PAL48-A or another PAL48-S writer. Existing results are skipped only when hashes/configuration/lineage match. If an interrupted training has a `best.pt` but no `last.pt` or `result.json`, the inherited PAL48-A trainer refuses to guess its state: move only that incomplete model directory to a backup location outside the output tree and rerun. Do not remove the source PAL48-A files. Runtime and manifest paths must match the original run.

## Results

`runs/pal48s/seed_42/S0*/single_10pct/{acquisition.json,pool_predictions.npz,target_rgb/}` and `runs/pal48s/seed_42/shared_selectors/{margin,oo4al_upstream_rankedms}/single_5pct/`.

`summary.csv` contains 12 case-stage rows for six complete cases, six referencing reused 5% outputs and six new 10% results. They are not 12 independent new models. `integrated.csv` contains the average of 5% and 10% endpoints (normalized trapezoid AULC), plus timing subtotals. `acquisition_classes.csv` gives query and cumulative label counts. `provenance.json` binds source and schedule. Shared model costs are charged once per trajectory for standalone comparison, not divided by number of experimental cases. Timing excludes cache construction and audit overhead; worker memory is not included in main PyTorch peak memory. The same seed-42 source is used across cases; no independent test evaluation. Selecting the best switch post hoc is exploratory.

## Tests

`python tests/test_pal48s.py /path/to/GrainSet_PAL48A_20261211_203144.zip` verifies source code/available artifact fingerprints and first-round selections from the archive, then runs a synthetic CPU integration fixture using tiny models and the real RMS author selector with CUDA transfer mocked for the test. Production always requires actual CUDA and source checkpoint bytes. Archive mode is used only by the offline test and is not available via the production CLI.
