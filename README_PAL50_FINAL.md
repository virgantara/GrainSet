# PAL50 final: locked MQAL comparison + ablation

Stop development at PAL48-B/49-A. Full-Fisher rho=.25 is the primary MQAL-Full; Lite-Fisher rho=.25 is the efficient MQAL-Lite. Both use Morphology-only Margin from 2% to 5%, then 75% original OO4AL-RMS + 25% unchanged PAL48-B Fisher, and RGB target ResNet50. No adaptive quota/gate, no late branching. Frozen projection/head/regularizer/proxy bags exactly as PAL48-B. Quota is rounded as in PAL48-B. All five seeds are new (45–49); no seed42 weights or query IDs reused.

## Installation / run

Unzip into the existing GrainSet repository, activate grainset-env. Requires already installed PAL46/47/48A/B/SX code, data/cache and locked author repos and runtimes; no old file is overwritten. The lock is derived from the archived actual PAL48-B run's training/proposed configuration and the previously supplied original upstream adapter patches. Fail closed if source/runtime/manifests change. Absolute data paths are locked, as in archived results. Set TypiClust interpreter to the isolated FAISS GPU environment. Run on the original workstation:

```bash
cd ~/OddyProjects/GrainSet
conda activate grainset-env
unzip -o ~/Downloads/pal50_final_comparison_ablation_patch.zip -d .
unset OUTPUT
export CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export TYPICLUST_PYTHON="$HOME/.venvs/typiclust-env/bin/python"
set -o pipefail
python scripts/run_pal50_final.py --group all --max-budget 40 --dry-run && \
/usr/bin/time -v python -u scripts/run_pal50_final.py --group all --max-budget 40 2>&1 | tee pal50_final.log && \
/usr/bin/time -v python -u scripts/evaluate_pal50_final_test.py 2>&1 | tee pal50_final_test.log && \
python scripts/report_pal50_final.py
```

Alternative: run --group comparison then --group ablation using the same output root, followed by independent test and report. --max-budget 10 permits staging, but do not tune on intermediate results. Rerun the same command on interruption. Existing valid models are reused. A documented TypiClust subprocess failure terminates only that seed's TypiClust trajectory; it does not switch to a local implementation. Check actual failure cause (dependency/hardware vs upstream method). All other failures stop the job. Do not delete checkpoints. Do not run multiple writers in the same output root.

## Design

Comparison: Random, Margin, UHerding, TypiClust, TAILOR, OO4AL-RMS, MQAL-Lite, MQAL-Full. Ablation: Full-RMS (rho=0), Full-Binary (rho=.25, binary score), Full-FusionFirst (fusion Margin instead of morph-only Margin at 2%; all later stages identical in policy); Lite vs Full isolates later acquisition representation. Full-FusionFirst changes the initial acquisition model and removes the switch together, not a pure capacity-only control. 11 trajectories per seed, 5 budgets. Full model and ablations share the 5% parent and the shared fusion selector where identical. Max 345 distinct new training runs for 5 seeds (260 target, 70 auxiliary, 15 warmups). If TypiClust fails, fewer will complete. Random uses random selection without training a separate 2% selector. All target trainings call the identical `run_pal48a.train_model`, fixed 50-epoch cap, 10 patience, 2% warm-up fixed 50 epochs, seed+300003 initialization, fresh ImageNet initialization for each stage. Existing completed-stage checkpoints are hash-checked. All start from ordered 495 IDs per seed. `PAL48-B.acquire` receives the current seed instead of hard-coded 42. Original geometry and TAILOR use existing `train_al.acquire`; RMS uses existing author adapter. TAILOR uses original sequential label reveal within query batch; not one-shot. TypiClust uses round classifier features, not its original SSL feature training. These are author-code selectors in a unified benchmark, not full paper reproductions. Geometry UH radius=0 adaptive, temperature=1. Baselines are RGB; optional strengthened system-level comparison against native fusion not required for this core controlled experiment. No claim of universal current SOTA.

## Endpoints and interpretation

Primary: independent-test nAULC Macro F1 over common interval 5–10%, MQAL-Full vs four original selectors, paired all 5 seeds, exact two-sided sign test with Holm across four if all are complete. Secondary: 5–40% nAULC F1, soft/hard count-based IM MAE, Brier, computational cost; ablation and Lite trade-offs; pointwise paired t intervals descriptive. Five seeds may be underpowered (even 5/5 wins two-sided exact sign p=.0625 before correction). Do not claim formal superiority from a point estimate alone; no post-hoc tuning on seeds 45–49. Full-curve comparisons require same completed interval and all planned seeds, incomplete TypiClust marked NA/incomplete. No imputation. Cost includes recorded warmup, target, auxiliary and acquisition time; excludes cache construction, audit/I/O overhead; resumed timings may be partial. Repeated controlled timing is needed for strong speed claims. MAE is simulated count-based IM vs non-IM, not mass/variety purity. Independent test is separate and reads frozen checkpoints only, no fitting or acquisition. No extra adaptive mechanism is needed for submission if the locked results support the claims.

## Results

`runs/pal50_final/summary.csv`, `integrated.csv`, `test_summary.csv`, `test_integrated.csv`, `paired_summary.csv`, `paired_contrasts.csv`, per-case `curve.csv` and `completion.json`, query/target artifacts. Native UH/Typi/TAILOR store selection + diagnostics, not full pool feature arrays; PAL48A/B paths retain their usual prediction artifacts. Save logs and source/lock JSON. This is a new namespace; old results are preserved.

## Validation here

Python 3.9 grammar checked. Synthetic CPU integration used tiny models, real training and Fisher, mocked external author selection adapters (not actual CUDA/FAISS/Tailor execution). All 11 branches, shared parent, 5-to-40 nested IDs and 69 model runs per fixture seed, training seed, resume and TypiClust failure tested. Actual local CUDA and external dependency execution must be checked by user. Do not interpret the fixture metrics as research results.
