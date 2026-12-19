# GrainSet PAL52 — Frozen MQAL-Decay comparison and ablation (v2)

## Purpose

PAL52 is the frozen follow-up to PAL51 development, with **MQAL-Decay** as the predeclared candidate. It uses unchanged PAL50 trainer and original author-code acquisition adapters. The patch contains all PAL52-specific files and depends on your existing GrainSet + PAL50 + completed PAL51 installation. It does not modify PAL50/PAL51 source files, dataset, feature cache, upstream snapshots or runs.

- Comparison: Random, Margin, UHerding, TypiClust, TAILOR, OO4AL-RankedMS (named RMS), MQAL-Lite, MQAL-Full, MQAL-Decay.
- Ablation: Full-RMS, Full-FusionFirst-RMS, Full-FusionFirst-Fisher, MQAL-Full, MQAL-Decay.
- 12 unique methods, 5 seeds, 5 budgets → 300 planned logical stage records. Shared training means fewer unique checkpoints.
- Start 2%, budgets 5, 10, 20, 30, 40%; 495 initial labels, 9,907 final labels.
- Same RGB target classifier, PAL50 protocol and locked runtime, class-aware bag metrics.
- Frozen schedule: morphology-only Margin 2→5%; fusion RMS+Fisher 5→10% (25% Fisher), 10→20% (10%), 20→30% (5%), 30→40% (0%). Use original PAL48-B rounding: Fisher gets batch − floor((1−rho)×batch).
- MQAL-Decay shares **exact** 5% and 10% target checkpoints and the 10% fusion selector with MQAL-Full. Full-FusionFirst-RMS shares the 5% target and fusion selector with Full-FusionFirst-Fisher. Thus first divergent queries isolate the acquisition schedule better than independently retraining nondeterministic selectors. Later branches train independently.
- MQAL-Decay has 682 Fisher queries vs 2,169 for MQAL-Full per complete seed. This is less Fisher allocation, not less total labels and not automatically less total runtime.

## Install on the GrainSet workstation

Activate existing environment. Back up existing PAL52 scripts if desired. Unzip from the GrainSet root (the ZIP includes only PAL52 files and README/test evidence).

```bash
cd ~/OddyProjects/GrainSet
conda activate grainset-env
unzip -o ~/Downloads/pal52_final_comparison_ablation_wandb_patch.zip
python tests/test_pal52_offline.py -v
```

Prerequisites: prior PAL50 source and locked protocol, exact dataset and morphology cache, completed PAL51 dev outputs (`runs/pal51_dev/integrated.csv` and `provenance.json`), existing RTX 4090 environment. PAL50's locked environment and pinned upstream source verification remain mandatory. Do not regenerate locks to bypass an error. TypiClust needs the same working GPU FAISS interpreter previously used by the author adapter. If needed, set the actual existing Python path:

```bash
# EXAMPLE; replace with the correct path from your workstation.
export TYPICLUST_PYTHON="$(conda run -n typiclust-env python -c 'import sys; print(sys.executable)')"
"$TYPICLUST_PYTHON" -c 'import faiss; print(faiss.get_num_gpus())'
```

## Recommended mode: reuse exact PAL50 sources (seeds 45–49)

This reads and audits complete PAL50 trajectories, including the target/checkpoint hashes, acquisition binding, label counts, initial ID set, training and acquisition metrics, and stored state hashes. A receipt is saved to the new directory. Nine complete original methods in the uploaded PAL50 metadata can be reused. Full-FusionFirst is mapped to Full-FusionFirst-Fisher. Original TypiClust is incomplete in all five seeds, so it will be retried from scratch under the same initial seed, with no substitute or hidden fallback. If the original selector fails again, the incomplete method remains incomplete. The other new computational branches are MQAL-Decay post-10% and Full-FusionFirst-RMS post-5%.

All original PAL50 artifacts must be present on disk, including best.pt, stored NPZ acquisition/validation states, and JSON/CSV files. The analysis-only ZIP cannot act as a source of checkpoints. If reuse verification fails, repair the original files or use full-rerun mode; do not disable the audit.

From project root:

```bash
bash scripts/run_pal52_serial.sh --reuse-pal50 --dry-run
```

Train and report validation, W&B online (requires your prior login):

```bash
bash scripts/run_pal52_serial.sh --reuse-pal50 --skip-pilot --wandb-mode online
```

For W&B offline, replace `online` with `offline`; if no monitoring desired, use `disabled`. Local CSV is authoritative, and W&B failure does not alter acquisitions. Tracking records budget-level results, not per-epoch loss. Original TAILOR subprocess still uses its own disabled W&B mode. Set WANDB_PROJECT or provide --wandb-project for a different project. W&B online transmits numeric metrics; no images, IDs, or manifests explicitly uploaded by this patch. Use only after configuring W&B account. 

Runner automatically resumes verified completed stage artifacts; partial training may resume via original PAL50 implementation. Do not delete or edit existing run files. A test evaluation lock prohibits later training in that output directory.

Optional pilot (same output, resume on full run; reused original trajectories are imported whole, even the pilot):

```bash
bash scripts/run_pal52_serial.sh --reuse-pal50 --pilot --wandb-mode offline
```

Optional full replay of saved original RMS/Margin/Fisher ranks during audit (slower):

```bash
bash scripts/run_pal52_serial.sh --reuse-pal50 --deep-reuse-audit --dry-run
```

### Manual separate comparison and ablation

```bash
set -o pipefail
/usr/bin/time -v python -u scripts/run_pal52.py --reuse-pal50 --group comparison --max-budget 40 --wandb-mode online 2>&1 | tee pal52_comparison.log
/usr/bin/time -v python -u scripts/run_pal52.py --reuse-pal50 --group ablation --max-budget 40 --wandb-mode online 2>&1 | tee pal52_ablation.log
python scripts/report_pal52.py --reuse-pal50 --split val
```

Common cases are resumed, not re-trained, although checkpoint verification and summary reporting are repeated. The serial script runs the union only once and is recommended.

## Other independent output modes

To rerun all 12 methods from scratch with the PAL50 seeds (no historical artifact reuse):

```bash
bash scripts/run_pal52_serial.sh --rerun-pal50-seeds --wandb-mode offline
```

For new stochastic seeds 61–65 (training all 12 methods from scratch):

```bash
bash scripts/run_pal52_serial.sh --fresh-seeds --wandb-mode offline
```

Output directories are separate: `runs/pal52_final_reuse`, `runs/pal52_final`, `runs/pal52_final_fresh`. Use the matching `--reuse-pal50` (or `--cohort fresh`) arguments in report/evaluate/collect. New seeds on the same already-viewed test set are NOT a new independent holdout.

## Test evaluation — after all planned 40% trajectories

PAL50's test split has previously been viewed. Reusing it supports a paired retrospective benchmark and enables direct same-protocol comparison; it is not an untouched, new confirmatory test. Prefer a genuinely disjoint fresh holdout if feasible. The runner logs validation only and cannot choose a candidate based on test outputs.

### Reuse existing test split (explicit acknowledgment)

```bash
python -u scripts/evaluate_pal52.py --reuse-pal50 --acknowledge-reused-pal50-test
python scripts/report_pal52.py --reuse-pal50 --split test --wandb-mode online
python scripts/collect_pal52.py --reuse-pal50
```

Or run training + evaluation + report + ZIP serially from the beginning:

```bash
bash scripts/run_pal52_serial.sh --reuse-pal50 --skip-pilot --wandb-mode online --use-pal50-test
```

If TypiClust fails again, the strict evaluator stops. Inspect completion and original failure.json; *only if deciding to publish an incomplete benchmark*, use `--allow-incomplete-typiclust` on the evaluator or serial command. No imputation and no ranking incomplete TypiClust; claims of beating all four SOTA are not justified if a comparator lacks complete coverage.

### Preferred truly fresh holdout (if independently collected and labels available)

Manifest format: one line per image `/absolute/path/to/image.png 7` (class IDs 0–7). Needs all classes and enough normal/impurity samples for the original bag-size/rate protocol. Verify physical specimen/lot/group independence yourself: file path and exact content hash disjointness do not prove that images are independent. The evaluator audits path and exact-content duplication against all original splits.

```bash
python -u scripts/evaluate_pal52.py --reuse-pal50 \
  --fresh-test-manifest /path/to/fresh_test.txt --attest-group-independent
python scripts/report_pal52.py --reuse-pal50 --split test
python scripts/collect_pal52.py --reuse-pal50
```

Only use --attest-group-independent if true. Choose one test before evaluating, not whichever gives the best results. Test artifacts are stored in PAL52 output, never in previously reused PAL50 directories. Once evaluation starts, split/digest/summary are locked.

## Report and analysis

Output includes summary.csv, integrated.csv, val/test_method_summary.csv, paired_effects.csv, paired_seed_effects.csv, factorial_interactions.csv, budget_summary.csv (with split prefixes), val_quota_summary.csv, per-stage acquisition files, provenance, reuse receipts, completion and test evaluation lock. Mean and sample SD are computed on actual complete paired seeds. The primary predeclared family is candidate vs four author selectors on test Macro-F1 nAULC 5–10%; secondary 5–40%, impurity MAE, accuracy, calibration, runtime and ablation. Higher F1/accuracy/recall, lower MAE/Brier/ECE/runtime are favorable. CI is pointwise t-based descriptive. Exact two-sided sign test and Holm adjustment apply to the complete primary family; five seeds are underpowered (minimum unadjusted sign p = 0.0625). Do not use retrospective reused-test outcomes to claim fresh independent confirmation.

Runtime is inherited per trajectory, with logical reuse accounting and possible interrupted timings; it is not a measurement of actual batch-wall-time savings. All prior PAL50 cost caveats still apply.

To create a compact result ZIP at any stage:

```bash
python scripts/collect_pal52.py --reuse-pal50
```

ZIP includes summaries, source-referenced stage JSON/CSV, logs and runner files; excludes checkpoints, NPZ, datasets, and W&B directories. Local paths and sample lists are retained for auditing. Review archive contents before sharing externally.

## Validation and limitations

CPU fixture: Python 3.9 grammar, bash syntax, protocol counts, paired reporting including incomplete method/Holm, branch prefix and scheduled Fisher counts tested. The provided PAL50 archive's 256 available logical stage rows were cross-checked against acquisition and target metadata; no row mismatch detected. Actual GPU training, upstream selector execution, binary checkpoint verification and W&B online login were not runnable in this packaging environment. Full workstation preflight is mandatory. The patch intentionally preserves original upstream TypiClust failures if they recur, rather than silently modifying the SOTA. 
