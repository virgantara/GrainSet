# PAL47 — Fixed-set morphology architecture controls

Requires the existing GrainSet PAL45/46 WA/WB/WC/CR code, the original dataset and the unchanged morphology_v1.npz cache. Adds only scripts/run_pal47.py and tests/test_pal47.py. Source files of PAL46 remain unchanged. Run sequentially in grainset-env; do not launch multiple processes writing to the same output.

## Design

Default source: PAL46-WC revised RGB Margin seed 42. The 2% shared Fixed-50 random set (495 labels) and 5%/10% native ordered sets (1238/2477) are nested. **All training seeds share those exact sets**: 42,43,44 are training seeds, not acquisition or initial-set seeds. This differs from WA/WB where seed-specific initial sets were used. Train 5 architectures x 3 budgets x 3 seeds = 45 fresh runs. No active acquisition; no source model weights are loaded. Source selection/result/parent metadata and code/cache fingerprints are checked; source .pt bytes are not required or verified. Source validation predictions must align with manifest. Test manifest integrity checked, no test inference. Train from ImageNet for all RGB backbones, random initial MLP, same RAdam/CE/cosine protocol; patience 50 at 2%, 10 at 5/10%, max 50 epochs. Model selection best validation macro F1. Original bag metrics remain simulated count-based.

Variants:
- rgb: original ResNet50.
- morph_only: same descriptor MLP (30->128->64->8), 13,128 trainable parameters, no CNN. Original dataset pipeline still loads/augments images, which the MLP ignores; reported timing is pipeline timing, not pure descriptor inference cost.
- true_morph: original fusion.
- shuffled_morph: same fusion, descriptor rows permuted with a fixed random cycle independently within selected training IDs and validation IDs. No label used, no self donor, no cross-split donor, no donor outside selected training subset. Permutation fixed within each budget across epochs and training seeds; validation permutation differs from training. Mapping and SHA256 persisted. This is a deliberately misaligned negative control, not a deployable predictor. A single shuffle per budget is exploratory; multiple permutation seeds/other negative controls may be needed.
- rgb_matched: exactly same fusion parameterization as true_morph. Aux input is first 30 pooled RGB features with parameter-free per-sample layer normalization, then same MLP, concat with original 2048-D features. No handcrafted descriptors. Controls trainable parameter count and branch topology, not all optimization or inductive bias differences. Gradient flows through RGB auxiliary features.

True/shuffled/matched must have identical trainable parameter counts; expected +13,120 versus plain RGB. Paired training seeds use same offset 300003. No independent test, no causal claim beyond controlled comparisons, no online acquisition policy tested.

## Commands

```bash
cd ~/OddyProjects/GrainSet
conda activate grainset-env
unset OUTPUT
export CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
set -o pipefail
python scripts/run_pal47.py --dry-run
/usr/bin/time -v python -u scripts/run_pal47.py --budgets 2 --seeds 42 2>&1 | tee pal47_pilot.log
/usr/bin/time -v python -u scripts/run_pal47.py --budgets 2 5 10 --seeds 42 43 44 2>&1 | tee pal47_full.log
```

Alternative source (separate output, additional 45 trainings if complete): `python scripts/run_pal47.py --source-architecture morphology --source-method oo4al_upstream_rankedms --budgets 2 5 10`. Treat as robustness to selection source; not required in initial experiment. Do not combine summary files as one source. Completed output validated against config/selection then skipped; no silent overwrite. If code or source changes, preserve old output by moving it before rerunning. Run subsets sequentially; summaries retain all completed default seeds/budgets/variants within source directory.

Output: `runs/pal47/rgb_margin/` with `summary.csv`, `seed_summary.csv`, `paired_effects.csv`, and `single_{2,5,10}pct/<variant>/seed_{42,43,44}`. Each run exports original training/prediction artifacts, configuration, optional shuffle mapping, parameter counts. `paired_effects.csv`: first minus second (negative better for MAE/Brier/ECE). `acquired=0` because no acquisition is executed, `source_query_count` records original query count. Summaries are mean, sample SD, and paired contrasts; n<3 may appear during partial runs.

## Offline tests

`python tests/test_pal47.py` runs shuffle, parameter equality/initialization and synthetic CPU training/skip tests. Optional argument: path to exported WC ZIP (checks selected-row manifest and archived metadata; no full dataset/cache or source weights). Actual CUDA/ResNet50 training is not tested offline. `--dry-run` on workstation validates full manifests/cache and plans but does not instantiate pretrained models. 
