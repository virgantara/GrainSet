# PAL53 — Supplemental comparison: BADGE + Core-Set

## Design
- PAL53-A: BADGE (ICLR 2020), exact pinned author `init_centers` routine; GrainSet adapter computes last-layer pseudo-label gradient embeddings in full dimensions. This is an acquisition-policy comparison, not a reproduction of the original paper's training pipeline.
- PAL53-B: Core-Set (ICLR 2018), Euclidean greedy k-center using Google active-learning implementation referenced by the paper's author repository. It uses current RGB penultimate features of labeled and unlabeled samples, with the already-labeled items as initial centers.
- PAL53-C: paired PAL52 + PAL53 summary, nAULC 5–10 and 5–40, per-budget mean/SD, paired differences, confidence intervals, wins/ties/losses, four-original-comparator primary Holm correction unchanged. New comparisons are supplemental, not retroactively part of PAL52 primary family.
- Same frozen seeds 45–49 (or 61–65 ONLY if comparing PAL52 fresh cohort), same shared RGB initial 2% (495 labels), same target RGB trainer and locked dataset/protocol. 5/10/20/30/40% targets = 1,238/2,477/4,953/7,430/9,907 labels. Two methods x five seeds x five stages = 50 new training stages. No training of a new 2% warmup.
- No labels from the unlabeled pool are passed into selectors. BADGE gets pseudo-label probabilities; Core-Set gets only embeddings + already-labeled IDs. No PCA, candidate subsampling, alternative heuristic, or silent fallback.
- Existing PAL50/PAL51/PAL52 files are never rewritten. PAL53 reuses exact warmup checkpoint and verifies frozen reference provenance. No FAISS import/check for new selectors.
- Comparison requires PAL52 patch and existing run/provenance, original dataset, cache, and warmups. Run PAL52 first (including old baselines and candidate). PAL53 uses same existing environment; do not upgrade NumPy/torch or install extra FAISS.
- Reused PAL50 internal test is not independent new confirmation. No model choice after seeing test data. A fresh held-out lot/specimen-independent test remains preferable.

## Install from GrainSet root

```bash
cd ~/OddyProjects/GrainSet
conda activate grainset-env
unzip -o ~/Downloads/pal53_badge_coreset_comparison_patch.zip
bash scripts/install_pal53_sources.sh
python -m unittest discover -s tests -p 'test_pal53_offline.py' -v
```

Installer clones official repositories (if absent) and saves scripts/pal53_upstream_lock.json with exact commit and source file hashes. It refuses changed sources or wrong origins, and will not silently re-pin. Keep this lock with experiment archives. It checks relevant selector files against committed versions. No dependencies installed automatically. If source layout or API differs, stop and send preflight log; do NOT replace selection with a surrogate.

## Dry-run (read-only plan and provenance check)
```bash
set -o pipefail
python -u scripts/run_pal53.py --reference reuse --dry-run 2>&1 | tee pal53_dryrun.log
```

## Preflight (no optimizer/training)
```bash
python -u scripts/run_pal53.py --reference reuse --preflight --wandb-mode online 2>&1 | tee pal53_preflight.log
```
Checks actual pinned upstream selector functions on synthetic CPU features and replay, all warmup checkpoints, CUDA, actual 32-image RGB feature extraction, both upstream functions on real features; checks W&B import, not authentication. Synthetic tests do not count as experiment results. Set up W&B separately with `wandb login`. Use offline or disabled when necessary.

## Serial (recommended pilot)
```bash
set -o pipefail
bash scripts/run_pal53_serial.sh --reference reuse --pilot --wandb-mode online 2>&1 | tee pal53_serial.log
```
The dry-run and preflight always precede training. Pilot uses real seed 45 and stages 5%,10%, then resumes existing artifacts for 40%, all seeds. Skip pilot with --skip-pilot. If GPU memory or CPU selector time is high send logs first. Default selector timeout 14,400 seconds *per query stage*. For very slow exact BADGE (up to 16,384-dimensional gradient embedding; thousands of greedy selections), extend with --selector-timeout 86400. No replacement sampler on failure. Time and peak GPU memory are recorded. CPU exact selectors may be substantially slower than GPU training; recommend 40–60 GiB free disk space, monitor RAM. If query fails, failure.json records the error; rerun after fix without changing protocol/locked sources. Training resumes under original PAL50 trainer rules; if an interrupted run left best.pt without last.pt or result.json, follow the error (move only that incomplete new training directory aside).

One method only:
```bash
/usr/bin/time -v python -u scripts/run_pal53.py --reference reuse --methods BADGE --max-budget 40 --wandb-mode online 2>&1 | tee pal53_badge.log
/usr/bin/time -v python -u scripts/run_pal53.py --reference reuse --methods CoreSet --max-budget 40 --wandb-mode online 2>&1 | tee pal53_coreset.log
python scripts/report_pal53.py --reference reuse --split val
```
Do not run both GPU jobs concurrently. All result paths are separate in runs/pal53_extra_reuse. If PAL52 was not reuse mode, choose --reference rerun (runs/pal52_final) instead; fresh cohort uses --reference fresh. Do not combine different cohorts.

## Test only after PAL52 test lock and full PAL53 completion
```bash
python -u scripts/evaluate_pal53.py --reference reuse --acknowledge-reused-pal50-test 2>&1 | tee pal53_test.log
python scripts/report_pal53.py --reference reuse --split test
```
Or append --use-pal52-test to serial command for the originally reused PAL50 test; only if PAL52 test complete. For a genuinely fresh test, use the exact same fresh manifest as used in PAL52:
```bash
python -u scripts/evaluate_pal53.py --reference reuse --fresh-test-manifest /path/to/test.txt --attest-group-independent
python scripts/report_pal53.py --reference reuse --split test
```
The test manifest digest and status must match PAL52. Evaluation locks training outputs; no subsequent training from the same output root.

## Small analysis ZIP
```bash
python scripts/collect_pal53.py --reference reuse
```
Upload PAL53_ANALYSIS_*.zip. Includes CSV/JSON, logs, source receipts and PAL52 summary, no .pt or .npz. The large local features/checkpoint files must remain in place for resume/test verification.

## References
BADGE: https://github.com/JordanAsh/badge
Core-Set: https://github.com/ozansener/active_learning_coreset
Google k-center implementation: https://github.com/google/active-learning/blob/master/sampling_methods/kcenter_greedy.py

## Validation boundary
Python syntax, Bash syntax, offline contract tests on synthetic fixtures were checked in the packaging environment. Original source clones, actual GrainSet CUDA warmups, W&B networking, and real full selection/training were not run there. Run installation and preflight on the training workstation to verify actual upstream compatibility. Source lock is intentionally generated there from the real clones, not fabricated.
