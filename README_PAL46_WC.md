# PAL46-WC: native trajectory regeneration
Run from GrainSet after PAL46-WB. Keep original warmup checkpoints locally. New entrypoint is derived from the exact PAL45 train_al.py (SHA256 df0c8b378e4c5d5cc52d083e8d13d733a5727420aa108189eb968ae11074992e). Only parent routing, the explicit audited warmup compatibility check, architecture scan, and isolated output CLI guard differ. No selector/training algorithm changes.

`python scripts/run_pal46_wc.py --max-budget 5 --dry-run`

`python -u scripts/run_pal46_wc.py --max-budget 5`

`python -u scripts/run_pal46_wc.py --max-budget 40`

Seed 42; four native trajectories, independent acquisition; warmup 50/50, subsequent fresh ImageNet training 50/10. Source warmups copied byte-for-byte into runs/pal46/native_fixed50/{rgb,morphology}/single_2pct/random/seed_42, with hash provenance. Historical reference remains only for morphology protocol/sample manifest validation. Target output never overwrites historical runs. Resume verifies parent checkpoint, result and selection fingerprints. `native_comparison.csv` compares historical and regenerated selections and metrics. Do not use concurrent runs of the runner or directly invoke the WC entrypoint. Preserve checkpoints for future progressive budgets. A change to code or source warmup requires a new output namespace; never overwrite a prior WC trajectory. Dry run checks source, checkpoint hashes and manifests; CUDA preflight runs on actual execution. CPU synthetic validation used one-epoch fixture warmup with test-only Fixed-50 metadata and mocked CUDA transfer for original RMS; no full GPU validation.
