# PAL56 — CCMA-inspired Morphology-guided Quantification-aware Active Learning

## Install
Extract this archive into the **existing GrainSet project root**, the folder containing
src/, scripts/, external/CCMA/, runs/ and feature_cache/. It adds new files only.
Do not remove/update PAL50–PAL55 scripts or their runs.

The uploaded CCMA clone registers the strategy **disagreement** (the README's
conformal_crossmodal alias is not registered). PAL56 pins the exact SHA-256 of
external/CCMA/ALFM/src/query_strategies/disagreement.py.
It executes the upstream numerical scoring methods through a narrowly scoped AST adapter,
without importing the upstream training stack (Lightning/FAISS/CLIP). Only a Python 3.9
compatibility adjustment removes the module-level @staticmethod decorator; numerical
bodies are unchanged. No upstream source file is modified.

The current clone recalculates set-size thresholds on the unlabeled pool. This version is
**not guaranteed split conformal coverage**; do not describe it as such in a paper.
The GrainSet arms are adapted CCMA, NOT an exact reproduction of the original paper's
CLIP/DINOv2 protocol or default FAISS K-means.

## Experiment protocol

Same locked protocol as PAL55:
- Seeds 45, 46, 47, 48, 49.
- 2% initial random warmup and morphology-margin 5% prefix reused exactly from PAL50/PAL52;
  no retraining of the shared prefix.
- 5 → 10 → 20 → 30 → 40% (1,238 → 2,477 → 4,953 → 7,430 → 9,907 labels).
- RGB ResNet50 target (timm; ImageNet pretrained), 50 max epochs, patience 10,
  batch 32, pool batch 128, lr 2e-4, wd 1e-4, image 224.
- At each round, teacher is RGB+Morphology (true_morph), student is RGB. Same
  previously acquired IDs for both. The shared 5% fusion selector is reused;
  new teacher trained at 10%, 20%, 30% if needed for the next round.
- No oracle labels in acquisition, no quotas or pseudolabels, validation only.
- Same impurity definition as PAL55: **IM (class ID 7)**. Do not sum all non-NOR classes:
  that would change the established bag estimation target.
- Teacher training cost (including the logical cost of the shared 5% teacher),
  both pool inference costs, selection, target training are reported. Shared teacher
  is not retrained; each branch is charged its logical cost for method comparison.
- Native original CCMA benchmark is separate (see below).

| Method | Acquisition ranking | Diversity |
|---|---|---|
| PAL56-CCMA-Morph | Upstream CCMA score rank | Teacher feature cosine k-center |
| PAL56-MQAL-CCMA | 0.75 rank(CCMA) + 0.25 rank(abs(pRGB[IM]-pMorph[IM])) | Same teacher cosine k-center |
| PAL56-MQAL-BADGE | Same MQAL rank | Factorized RGB BADGE D² |

The existing RGB and morphology models are used as a supervised cross-view teacher and
student, not pretrained CLIP/DINOv2. The teacher does not see new labels in a batch.
Ranks use tied midranks to [0,1]; constant signal = 0.5. Top 3×query_count candidates
(capped by remaining pool) use the locked candidate multiplier 3, not the original
CCMA factor 20, which would often encompass the entire pool at GrainSet's budgets.
K-center matches upstream's optional cosine objective with explicit seeded first
point, GPU vectorization and a no-duplicate rule. This is different from default FAISS
clustering. The third arm uses PAL54's validated factorized BADGE implementation on
the same candidate policy. It does not add Fisher: evaluate it in a later ablation if
the quantification term helps. All selections use current parent checkpoints and
exact budgets. No silent substituted algorithm.

PAL55 BADGE Control, StaticQ, ConditionalQ are read-only matched-prefix references in
the report if their verified curves exist. A full run is 60 new RGB trainings + at most
45 new fusion teacher trainings, not counting 15 uses of the shared 5% teacher. Runtime
may be substantially longer than PAL55. Acquisition state includes both pool feature
banks for replay. Allow tens of GB; actual checkpoint/state sizes depend on environment.

## Run on RTX 4090

    conda activate grainset-env
    bash scripts/run_pal56_serial.sh --dry-run --wandb-mode disabled
    bash scripts/run_pal56_serial.sh --preflight --wandb-mode disabled

First, 3 methods × seed 45 × next budget; preflight invoked automatically.

    set -o pipefail
    bash scripts/run_pal56_serial.sh --pilot-only --wandb-mode online 2>&1 | tee pal56_pilot.log

Resume pilot and run full five-seed experiment; no duplicate completed training.

    bash scripts/run_pal56_serial.sh --skip-pilot --wandb-mode online 2>&1 | tee pal56_full.log

Run one specific method, or reduce budget if desired:

    python -u scripts/run_pal56.py --methods PAL56-MQAL-CCMA --seeds 45 --max-budget 20 --wandb-mode online
    python scripts/run_pal56.py --audit --methods PAL56-MQAL-CCMA --seeds 45 --max-budget 20
    python scripts/report_pal56.py
    python scripts/collect_pal56.py

No new pip/conda dependencies for adapted GrainSet PAL56. Serial runner checks unit tests,
dry run and GPU preflight before launch. Dry run checks original lock and prefix checkpoints
and fails if frozen environment, manifest, cache, prior hash, or clone source differs. It
expects original locked absolute paths on the workstation. Restore original source/run/cache
if missing, not a reconstructed checkpoint. Same branch is resumed from verified receipts.
A failure.json records exceptions; no implicit fallback. If an orphan acquisition or incomplete
training publication blocks resume, inspect first and move incomplete stage directory aside
(preserve evidence), then rerun same command. Do not delete successful receipt-bearing stages
or alter code mid-run.

## Output/reporting

runs/pal56_ccma_reuse/:
- provenance.json: source and frozen dependency hashes, policy and protocol.
- seed_N/METHOD/single_Bpct: acquisition.json, acquisition_digest.json, ccma_state.npz,
  target_rgb/{best.pt,result.json,selection.json,val_predictions.npz,val_confusion.csv,
  val_metrics.json}, stage_receipt.json.
- seed_N/METHOD/teacher_Bpct: true_morph teacher used for subsequent query.
- curve.csv, completion.json, summary.csv and comparison CSV tables.
- nAULC integrates actual uneven budget spacing; paired favorable differences,
  seed-level results, CI95 and exact sign test, partial runs marked.
- PAL56_ANALYSIS_*.zip at project root; includes validation predictions by default so
  MAE/calibration can be independently recomputed. For full forensic replay:

      python scripts/collect_pal56.py --include-state --include-checkpoints

  This can be very large; default ZIP omits features/weights but includes hashes.
- For deep replay (optional, expensive, same GPU):

      python scripts/run_pal56.py --audit --deep-audit --max-budget 40

  For pilot pass --seeds 45 --max-budget 10.

No test set inference is performed by GrainSet PAL56. Avoid selecting the method using
the reused historical test set. Freeze final method and evaluate independent holdout
where feasible. Bag purity metric is count-based, not mass purity.

## Optional: native original CCMA on CIFAR-100 / ImageNet-100

Not required for GrainSet PAL56; does not reuse its budget schedule, model, seeds or
results. Use separate CCMA-compatible environment (Python >=3.10) with upstream
requirements and feature/model caches. In external/CCMA, configure .env in repo root
(not under ALFM) containing DATASET_DIR, MODEL_CACHE_DIR, FEATURE_CACHE_DIR, LOG_DIR
with absolute paths. Example commands in that separate environment:

    cd external/CCMA
    python -m ALFM.feature_extraction --run dataset=cifar100 model=dino_vit_g14 dataloader.batch_size=8
    python -m ALFM.feature_extraction --run dataset=cifar100 model=openclip_vit_L14 dataloader.batch_size=8
    python -m ALFM.text_feature_extraction --run dataset=cifar100 model=openclip_vit_L14
    cd ../..
    python scripts/run_pal56_ccma_native.py --dataset cifar100 --strategy disagreement --seeds 1
    python scripts/run_pal56_ccma_native.py --dataset cifar100 --strategy disagreement
    python scripts/run_pal56_ccma_native.py --dataset cifar100 --strategy badge

Native wrapper invokes clone's actual ALFM training function, checks teacher/student
HDF5 cache consistency, and does not suppress training exceptions. Same architecture
choice as paper (L14 teacher, g14 student), actual clone default hyperparameters
including temperature 0.03, 20 iterations, 1 initial and step sample per class. This is
native-code run, not necessarily exact paper reproduction (clone differs from text).
Use --student dino_vit_B14 for smaller separate experiment if needed (extract matching
features); compare all strategies using same student. For ImageNet-100 replace all
dataset settings with imagenet100 and ensure identical data split/classes in caches.

## Local validation status
Offline synthetic tests use actual source hash and selection math. Runtime scoring
using PyTorch and complete GPU preflight must pass on your workstation; the dataset,
checkpoints and CUDA were unavailable in the packaging environment.
