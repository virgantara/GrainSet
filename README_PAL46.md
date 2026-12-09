# PAL46: Warm-up audit and crossed fixed replay

Copy scripts/run_pal46.py into the current GrainSet project. No existing training code or external repository is replaced.

Run in grainset-env with CUDA_VISIBLE_DEVICES=0, OMP_NUM_THREADS=4, OPENBLAS_NUM_THREADS=4, MKL_NUM_THREADS=4. Defaults read existing runs/active_learning and runs/morphology_active_learning, original data_root from RGB warmup, feature_cache/rice/morphology_v1.npz, and write only runs/pal46.

    python scripts/run_pal46.py warmup --dry-run
    python -u scripts/run_pal46.py warmup --seeds 42 43 44
    python -u scripts/run_pal46.py warmup --seeds 42 43 44 --fixed-50  # diagnostic only, if needed
    python scripts/run_pal46.py replay --dry-run
    python -u scripts/run_pal46.py replay --max-budget 5
    python -u scripts/run_pal46.py replay --max-budget 40

Warmup: 6 new paired trainings, original patience=10. Optional diagnostic: 6 additional paired trainings with patience=50, preserving epochs=50 and cosine schedule. Original seeds=42 historical rows are retained for reference. Do not replace historical warmups. Use identical label IDs per paired architecture. No test-set inference.

Replay: F00 and F11 use historical seed42 results; F01 trains morphology on historical RGB-selected IDs, F10 trains RGB on historical morphology-selected IDs. Fixed ordered IDs; fresh ImageNet initialization every budget; no new acquisition. Both Margin and original OO4AL-RMS, 5/10/20/30/40 percent. No new 2% training is needed for crossed replay. A legacy RGB Margin 5% selection stores parent=None; actual ordered IDs must be nested and match the 2% initialization. This is a metadata exception, not evidence of identical historical acquisition checkpoint.

If the warmup audit motivates changing training protocol, do not mix changed-protocol results with historical diagonal cells. Rerun the corresponding diagonal trajectories first under the changed protocol. The supplied replay is intended as a conditional, historical fixed-selection diagnostic (single seed, not a prospective crossed acquisition policy).

Outputs: per-run result/selection JSON, sample CSV, predictions NPZ, confusion and history CSV, best.pt; summary.csv and factorial_contrasts.csv. Rerun identical commands to skip completed runs; source/config changes fail closed. Keep original checkpoints and source artifacts. Runtime acquisition costs are not measured for replay. Use tee to preserve epoch logs. Local tests used archived source files and a reconstructed index/path mapping, and CPU tiny-model training with existing GrainSet functions. Real image manifests, morphology cache, pretrained ResNet50 and CUDA execution remain to be verified on the workstation.
