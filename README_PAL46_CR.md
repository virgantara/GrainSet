# PAL46-CR — revised factorial crossed replay

Prerequisites: installed PAL46-WA/WB/WC patches, native_fixed50 runs (including
local best.pt checkpoints), GrainSet rice dataset and original morphology cache,
unchanged grainset-env. This patch adds a new entry point; it does not replace
run_pal46.py, train_al.py, any native selector, or any historical outputs.

From GrainSet root:

```bash
conda activate grainset-env
export CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
set -o pipefail
python scripts/run_pal46_cr.py --max-budget 5 --dry-run
/usr/bin/time -v python -u scripts/run_pal46_cr.py --max-budget 5 2>&1 | tee pal46_cr_5pct.log
/usr/bin/time -v python -u scripts/run_pal46_cr.py --max-budget 40 2>&1 | tee pal46_cr_full.log
```

F00 and F11 are existing native Fixed-50 trajectories. F01 uses RGB-selected
ordered labeled IDs and morphology classifier. F10 uses morphology-selected IDs
and RGB classifier. Each budget starts from ImageNet initialization and uses the
native target configuration (50 epochs, patience 10, seed 42, workers 0).
No acquisition is executed during replay, and no warmup checkpoint is loaded for
training. Parent checkpoint hashes are verified for native lineage only. Test
set evaluation is disabled. Never run simultaneous replay jobs in the same
output directory. Completed runs skip on exact config and selection match.

Output: runs/pal46/replay_fixed50/{margin,oo4al_upstream_rankedms}/{F01,F10}/
single_{5,10,20,30,40}pct/seed_42. summary.csv contains native and replay results;
factorial_contrasts.csv contains per-budget contrasts for complete four-cell
blocks; factorial_nAULC.csv contains complete 5–10 and 5–40 curves only.
IM Brier and ECE are computed from saved validation predictions. ECE uses 15
fixed equal-width bins; IM ECE uses positive-class probability P(IM).
Representation = ((F01-F00)+(F11-F10))/2; acquisition = ((F10-F00)+(F11-F01))/2;
interaction = F11-F10-F01+F00. Negative effects improve error metrics.
These are fixed-set contrasts at seed 42, not online crossed policies or
multi-seed statistical evidence. If comparing timing, replay has no acquisition
cost; use native measured acquisition time separately.

Offline archive test (optional):

```bash
python tests/test_pal46_cr.py ~/Downloads/GrainSet_PAL46_WC_COMPLETE_20261210_130256.zip
```

This test verifies archived metadata using a selected-row manifest reconstructed
from CSV, not the actual dataset, and skips absent checkpoints. Production
preflight verifies the actual local manifests, source and cache fingerprints,
and parent checkpoint hashes. CUDA training was not executed in the patch
creation environment.
