# PAL48-B: controlled quantification objective (development, seed 42)

Requires existing PAL47, PAL48-A, PAL48-S and PAL48-S Extension runners and their original source dependencies. Does not alter prior files. The existing PAL48-A morphology-only Margin 5% target and PAL48-S shared fusion selector at 5% are reused after verifying hashes, ordered labels, runtime and lineage. Preserve local best.pt files. Setup uses the same runtime/manifest/cache validation as PAL48-S Extension; in particular, PAL48-A first-round RMS sources must also still exist. The archived ZIPs lack checkpoint bytes, so run the workstation preflight before production.

## Four arms

| Case | 2 to 5% (shared parent) | 5% onward | Classification quota | Quantification quota |
|---|---|---|---|---|
| Lite-Binary | Morph-only Margin | RGB target reused | Original RMS | Binary impurity uncertainty |
| Lite-Fisher | same | RGB target reused | Original RMS | Fisher proxy reduction |
| Full-Binary | same | separate RGB+morph fusion | Original RMS | Binary impurity uncertainty |
| Full-Fisher | same | separate RGB+morph fusion | Original RMS | Fisher proxy reduction |

All arms train the same RGB target at every budget, from ImageNet initialization, preserving PAL48-A protocol. S05 and S06 (from PAL48-SX) are matched pure RMS controls. S01 is a secondary pure Margin control. **This is a scheduled, post-5% objective ablation, not the final adaptive MQAL algorithm.** No quantification acquisition is performed in the shared 2→5% round. The study does not establish the novelty of Fisher variance reduction, or claim superiority on test data. Fixed parameters are development choices, not tuned on confirmatory seeds.

## Selection mathematics

Extract the existing penultimate embedding (2048-D RGB / 2112-D fusion) at the current checkpoint, using evaluation transforms. Fixed Gaussian projection to 32 dimensions (seed 48032), standardization from current labeled set only, clipping ±10, append constant intercept feature. Fit an L2-regularized binary logistic surrogate on revealed IM versus non-IM labels (ridge 1, bias regularized too). q denotes surrogate probability, not the target classifier's multiclass IM probability. Do not use validation/test labels to fit the surrogate. Existing validation checkpoint selection remains unchanged. No hidden unlabeled labels are supplied to either selector.

k_C=floor(0.75*k), k_Q=k-k_C. Run pinned original RMS on whole pool for k_C. From remaining samples, binary control ranks 4*q*(1-q). Fisher arm ranks expected local variance reduction using precision A = I + sum_L q(1-q)zz^T, augmented by expected information from the RMS picks. Label-free proxy bags sampled with replacement from pool with weights q and 1-q at nominal mixture rates 1%,2%,5%,10%, sizes 100,200,500, four replicates each (48 bags). These are pseudo-mixture rates, not actual impurity ground truth. g_B = mean_B q(1-q)z. Score is mean_B [q(1-q)*(g_B^T A^-1 z)^2 / (1+q(1-q)z^T A^-1 z)]. Block greedy selects up to 64 points then updates A, recalculates scores for remaining candidates. This approximates batch Bayesian/local design; no retraining per candidate. Both arms use identical logistic head and proxy-bag design for variance diagnostics; binary does not use bag gradients to rank. Proxy variance is not empirical impurity MAE; q may be biased by selected data, and frozen-embedding surrogate may not predict end-to-end target retraining effects. No guarantee of MAE improvement.

## Commands

```
cd ~/OddyProjects/GrainSet
conda activate grainset-env
unset OUTPUT
export CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
set -o pipefail
python scripts/run_pal48b.py --max-budget 10 --dry-run && \
/usr/bin/time -v python -u scripts/run_pal48b.py --max-budget 10 2>&1 | tee pal48b_10pct.log
```

Four new target trainings at 10%; no new 5% selector training. To extend all four through 40%:
```
/usr/bin/time -v python -u scripts/run_pal48b.py --max-budget 40 2>&1 | tee pal48b_full.log
```
22 new models total (16 RGB targets + 6 auxiliary fusion models at 10/20/30%). 18 additional after the 10% run. --cases accepts Lite-Binary Lite-Fisher Full-Binary Full-Fisher. Only seed 42 is implemented in this diagnostic. Same output paths must not be used after changing code/parameters; provenance mismatches deliberately abort. To rerun a different configuration, preserve/move the old result tree to a different name and use a separately identified experiment. Interrupted training with last.pt may resume per PAL48-A; timing_partial flags retained.

## Outputs

runs/pal48b/seed_42/{summary.csv,integrated.csv,acquisition_classes.csv}, case directories with single_{10,20,30,40}pct/{acquisition.json,pool_predictions.npz,quantification_state.npz,target_rgb/}. Full branches also contain selector_{10,20,30}pct when needed. Pool archive stores logits, multiclass probabilities, surrogate q, initial quantification scores and pool IDs, not hidden labels. Quantification state stores projected standardized embeddings, labeled IDs, q, coefficients, projection, bag positions/offsets, bag gradients, selected scores. Revealed labels are in normal target labeled_samples.csv. Resume verifies parents, artifact hashes, selection quotas and recalculates quantification ranking. RMS provenance from original worker is retained, not recomputed on resume. Count timing includes model load, both pool and labeled embedding inference, surrogate fitting, RMS, pseudo-bags, Fisher/binary selection; total trajectory includes reused parent costs. Cache construction and artifact/audit overhead excluded, worker GPU memory not included. Runtime repeats are needed for controlled speedup.

## Tests

`python tests/test_pal48b.py` uses tiny CPU models, original RMS with test-only mocked CUDA transfer. Tests compare closed form against direct precision inverse, check no duplicate queries, binary head single-class guard, four online trajectories, extension/resume, equal classification selections at shared parent, no hidden pool labels, proxy variance monotonicity, tamper rejection. Production CUDA/real dataset not tested in container. Exact original source hashes verified offline against uploaded PAL48-A/S archives, checkpoint bytes checked locally by preflight.
