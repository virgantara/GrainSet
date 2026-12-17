# PAL51 — Adaptive Acquisition and Component Interaction Study

**Add-only patch for the supplied mqal.zip / existing GrainSet project.**
No existing PAL50 source or lock is edited. Install into the working repository that already has datasets, morphology cache, PAL47 reference artifacts, dependencies, and the pinned OO4AL/geometry/TAILOR repos. The uploaded source archive alone cannot train; images, feature cache and PAL47 run artifacts are not included. Uses the exact PAL50 locked setup and original workstation/runtime (absolute manifest paths, cache digest, RTX 4090, Python 3.9.23, torch 2.6.0+cu124, sklearn 1.6.1). A dry run checks source, manifests, cache, CUDA and original OO4AL worker. Actual execution additionally checks image files. Use the same environment as PAL50.

## 1. Install, test, preflight

```bash
cd ~/OddyProjects/GrainSet
conda activate grainset-env
unzip -n ~/Downloads/pal51_adaptive_acquisition_patch.zip -d .
python tests/test_pal51_policy.py -v
# Optional CPU fixture in the original environment; tiny synthetic dataset:
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python tests/test_pal51_integration.py -v
bash scripts/run_pal51_serial.sh --through B --dry-run
```

If preflight fails, fix the actual error; do not modify the locked PAL50 files or fake cache hashes. `unzip -n` avoids overwriting existing files; if installing an older PAL51 patch is already present, inspect versions first.

## 2. Suggested serial run

```bash
bash scripts/run_pal51_serial.sh --through B
```

Serial script: preflight A and B, seed 51 pilot all unique A/B cases to 10%, A all 3 seeds to 40%, report, B all 3 seeds to 40%, report. No PAL50 directory is modified. Shared 2%, 5%, and 5% fusion parent checkpoints reuse across identical paths; controls A/B reuse entire already-completed trajectories. Pilot is extended, not an additional independent replication. All errors stop the script with pipefail. Rerun identical command to recover after interruption; existing verified artifacts are reused. If original trainer reports orphan best.pt with no last.pt/result, move only that explicitly indicated incomplete training folder aside after checking its contents. Do not delete successful runs. Do not edit policy constants inside a partially completed run.

For all three development stages in order, including the optional costlier gate:

```bash
bash scripts/run_pal51_serial.sh --through C
```

To run C later, after A/B complete:

```bash
bash scripts/run_pal51_serial.sh --through C --skip-pilot
```

A/B controls are verified and skipped rather than retrained. Or explicitly run just C:

```bash
set -o pipefail
/usr/bin/time -v python -u scripts/run_pal51.py --groups C --max-budget 40 2>&1 | tee pal51c_full.log
python scripts/report_pal51.py
```

## 3. Design, common case names and protocol

- **PAL51-A:** Full-FusionFirst-RMS, Full-FusionFirst-Fisher, Full-RMS, MQAL-Full. 2x2 initial selector representation (fusion vs morphology-only) and later Fisher (0% vs 25%); all later selectors fusion. Initial query Margin; later author RankedMS. Controls on seeds 51–53. The early-representation factor is not a pure switching-vs-always-morphology comparison.
- **Optional PAL51-M** (not automatic): `python scripts/run_pal51.py --groups M --max-budget 40` compares additional Morph-Always-RMS to existing A controls, with same first Margin and later RMS; this isolates fixed switch against always morphology and always fusion with no Fisher.
- **PAL51-B:** Full-RMS, MQAL-Full, MQAL-Decay, MQAL-AdaptiveQ. Adds only two new trajectories per seed on top of A. Decay: 25%,10%,5%,0% for destination budgets 10,20,30,40. Adaptive compares {0,10,25%}. Simulate equal-sized queries using same pool embeddings, binary IM surrogate, projection, bags, original RankedMS ranking and original PAL48B block Fisher. Compute average proxy variance g^T A^-1 g after each candidate. Relative additional variance reduction compared with 100% RMS is (V0-Vrho)/max(V0,1e-15). If maximum <.05 choose zero; otherwise smallest quota retaining >=90% of best reduction. These are **predeclared exploratory thresholds**, not empirically established optimal values. No unlabeled oracle labels, no validation/test labels for quota decision. Real batch rounding matches PAL48B. Candidate overhead recorded; this is an approximate local acquisition objective, not a guaranteed MAE improvement.
- **PAL51-C:** MQAL-Full, MQAL-AdaptiveQ, MQAL-AdaptiveSwitch, AMQAL. Adds two trajectories per seed. Gate compares 2 candidate selectors trained on identical stratified 80% of current labeled IDs, scored on other 20%; if a class has <2 labeled examples defer switch. Switch to fusion once its held-out Macro-F1 exceeds morphology by >1 pp; never switch back. Use selected representation retrained on all currently labeled IDs for pool acquisition. Gate evaluation is an internal readiness heuristic (same inner holdout for early stopping), not an unbiased classifier performance estimate or measure of query quality. Gate training cost counted in auxiliary seconds. At 2→5 query only Margin regardless of gate; from 5% onward use RankedMS/Fisher in whichever representation is chosen. Morph-only projection of 64-D MLP features added for this purpose. This keeps the quota policy independent of representation choice rather than silently disabling Fisher when the gate retains morphology.
- Default A+B: **6 distinct trajectories/seed x 3 seeds = 18**; A+B+C: **8 x 3 = 24**, with checkpoint sharing. No public claims based on this development set. Same original 2% seed-specific initial set, 5/10/20/30/40% cumulative budgets, RGB ResNet50 target, 50-epoch cap, original seeded/bag metrics. Original PAL50 test manifest is read only for integrity/cache alignment, not scored. The gate uses only already annotated training-pool labels. Morphology cache was fit on train descriptors without labels (as in PAL50). Run on one GPU sequentially, not multiple writers.

## 4. Results

runs/pal51_dev/summary.csv (per seed/budget, policy decisions, proxy variance, actual quota, gate F1 and seconds);
integrated.csv (5–10 and 5–40 normalized AULC plus cost);
method_summary.csv; paired_effects.csv; factorial_interactions.csv; paired_seed_effects.csv.
Per trajectory completion.json, curve.csv, selector/target artifacts. Gate diagnostics and candidate allocation evidence are in gate.json/acquisition.json/adaptive_state.npz. Partial seeds marked, no imputed results. Positive favorable contrast means higher F1/lower MAE or lower time. Three seeds are exploratory; no significance claim. Cost excludes shared descriptor cache construction, audit/I/O and separate independent-test scoring; trainer wall time includes its existing validation/checkpoint work, includes adaptive gate/virtual allocation costs in acquisition/auxiliary recorded totals. Timing partial on interrupted training.

```bash
python scripts/report_pal51.py
python scripts/collect_pal51_results.py
```

The collection script creates a small ZIP with CSV/JSON, logs and new sources (no .pt or .npz). Keep original full run directories for future evaluation/resume.

## 5. Optional PAL52 frozen follow-up

**Do not run this automatically after PAL51.** Inspect all paired validation trajectories first, fix candidate, and document why. This benchmark uses fresh seeds 61–65 and a separate output directory. Example only, choose candidate based on development, not this README:

```bash
python scripts/run_pal52.py --candidate MQAL-AdaptiveQ --dry-run
set -o pipefail
mkdir -p logs/pal52
/usr/bin/time -v python -u scripts/run_pal52.py --candidate MQAL-AdaptiveQ --max-budget 40 2>&1 | tee logs/pal52/frozen.log
python scripts/report_pal52.py --split val
```

Requires completed 40% PAL51 candidate/MQAL-Full/Full-RMS for all 3 planned seeds; choice is locked at first actual run. Includes Random, Margin, original UHerding, TypiClust, TAILOR and RMS plus fixed MQAL/Full-RMS and selected candidate (deduplicated). TypiClust has no fallback; original documented subprocess failures may truncate its trajectories. Set TYPICLUST_PYTHON as in PAL50 before PAL52 (isolated FAISS environment) and preserve original runtime. All other errors stop.

Fresh random training seeds on the old test images do NOT create a genuinely new test dataset. Prefer a truly new specimen-disjoint labeled holdout, provided as a text file with path and class integer 0–7 per line (absolute or relative to manifest). Verify specimen/lot/source independence separately; path check alone cannot prove it. After all planned trajectories complete or documented TypiClust failure:

```bash
python scripts/evaluate_pal52.py --fresh-test-manifest /path/to/new_holdout.txt
python scripts/report_pal52.py --split test
```

If no new holdout exists, only if you explicitly accept reused PAL50 test as a follow-up evaluation:

```bash
python scripts/evaluate_pal52.py --acknowledge-reused-pal50-test
python scripts/report_pal52.py --split test
python scripts/collect_pal51_results.py --experiment pal52_frozen
```

Do not describe reused-test results as a new independent confirmation. Test choice locked, no automatic test evaluation or candidate retuning. Five seeds are still small; report effects and uncertainty, not universal superiority.

## 6. Validation of this patch

CPU-only NumPy tests execute the original locked PAL48B Fisher functions and check equal-sized/disjoint candidate IDs, exact variance against direct inverse, quota rule, held-out labeled-only split, Python 3.9 grammar. Original PAL50 lock source hashes checked. Bash syntax checked. Optional PyTorch synthetic integration test supplied for user's environment; actual CUDA / data / external author worker not executable in authoring environment (no torch/data/GPU). Run the dry-run/pilot before committing hours of GPU resources.
