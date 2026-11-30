# MF-AL-ResNet50-v1 — GrainSet Rice

## What changed

Existing RGB PAL (`scripts/run_one_al.sh`) remains the default, including original config keys and outputs. New optional branch: 2048-D ResNet50 + 30 image-only handcrafted descriptors -> MLP (128,64) -> concatenation (2112) -> eight classes. Extra trainable parameters: 13,120. The existing classifier's initial RGB weights are copied into the fusion head. Training still uses the original RAdam, cosine LR, cross-entropy, early stopping on validation macro F1, and fresh ImageNet initialization each round. The previous best checkpoint is used for *querying*, not warm-start training. No BYOL, QAAL or new acquisition function.

Shape (12): area, perimeter, moment axes, aspect ratio, circularity, eccentricity, solidity, extent, convexity, max/min Feret. Color (12): foreground RGB and Lab means/stds. Texture (6): foreground-pair masked 32-level GLCM (four directions, distance 1). Geometry is in original image pixels; solidity/extent use pixel-footprint approximations. The mask uses border Lab background estimation and Otsu distance threshold. It is a heuristic, not a validated GrainSet segmenter. Cache original, unaugmented views and retain baseline CNN random crop, flip, color jitter: the branches deliberately see original descriptors and augmented RGB views. This is a design choice and should be reported. Scaler fitted on entire training pool only, without labels; no validation/test statistics. `--allow-invalid` explicitly mean-imputes failed descriptor rows after audit. Rebuild cache if underlying images change; cache schema/path matching does not hash each image.

## Install as overlay

From existing GrainSet repo (keep original dataset/manifests and results):

```bash
unzip -o /path/to/grainset-pal-morphology-patch.zip -d .
# keep existing compatible CUDA torch/torchvision/timm; install only missing dependency
python -m pip install 'opencv-python-headless>=4.8'
```

If OpenCV already works (`python -c 'import cv2; print(cv2.__version__)'`), no installation is required. Avoid upgrading a working torch/CUDA environment. The patch adds a standalone CPU smoke test.

## 1. Set paths

```bash
export DATA_ROOT="$PWD/datasets/rice"
export BASELINE_REFERENCE="$PWD/single_active_learning_runs.zip"
# or: export BASELINE_REFERENCE="$PWD/runs/active_learning"
export OUTPUT="$PWD/runs/morphology_active_learning"
export MORPH_CACHE="$PWD/feature_cache/rice/morphology_v1.npz"
export SEED=42
export EPOCHS=50 PATIENCE=10 BATCH_SIZE=32 WORKERS=0
```

Reference must contain existing `single_<pct>pct/<method>/seed_42/{result.json,selection.json,labeled_samples.csv}`. The reference can be a ZIP (including nested directories) or directory. The baseline checkpoint is NOT necessary for morphology training, only its result/config/selection files. Comparison later also requires `val_predictions.npz`. The baseline reference is opened read-only. The code checks reference sample path/index/revealed label, initial IDs, and training hyperparameters (excluding absolute dataset path and single-round metadata). Maintain the same manifest order. Only baseline Random selections are reused by default; other methods select independently using fusion predictions. Hybrid uses the original entropy shortlist plus cosine farthest-first algorithm on the fused embedding (2112 instead of 2048); historical query RNG convention is preserved per round. The original 5% direct runs use round_i=1; entropy 5% progressive uses round_i=5. The 50% entropy baseline has parent 30%, so the new code rejects that comparison until repaired. Main run stops at 40%.

## 2. Extract & inspect descriptors

```bash
bash scripts/extract_morphology.sh
bash scripts/validate_morphology.sh
```

Inspect `feature_cache/rice/morphology_v1_audit/` (foreground previews with darkened background, report.json, failures.csv). Extraction stops if any sample fails the mask checks. If there are failures, investigate them; only after reviewing a small acceptable failure fraction, opt in to imputation via `bash scripts/extract_morphology.sh --allow-invalid`. Never use a stale cache after failed extraction. The current source ZIP does not include real images; no claim about real segmentation accuracy is made.

## 3. Run progressive PAL

```bash
bash scripts/run_one_morphology_al.sh random 2
bash scripts/run_one_morphology_al.sh random 5 2
bash scripts/run_one_morphology_al.sh entropy 5 2
bash scripts/run_one_morphology_al.sh entropy 10 5
```

The 2% random result is shared warmup for all uncertainty methods. To run all five methods at 5,10,20,30,40 (25 rounds + 1 warmup), including already completed stages which safely skip:

```bash
bash scripts/run_all_morphology_al.sh 2>&1 | tee morphology_pal.log
```

The bash launcher stops at first failed stage (`set -euo pipefail` internally); use `set -o pipefail` in your interactive shell when piping to tee. It can be rerun after resolving the error. Keep `best.pt` for all parent rounds. Each stage writes exactly the original PAL format plus morphology configuration/cache SHA. The existing baseline directory is separate. Use a new output path for any changes to cache or config. Warmup uses same 495 initial sample IDs. The full experiment is validation-only by default, matching baseline. `EVAL_TEST=1` enables test evaluation for NEW stages; for a valid test comparison, evaluate BOTH architectures on identical held-out images using their trained checkpoints, not a mix of val/test. Existing completed runs do not automatically generate missing test predictions.

## 4. Analyze

```bash
python analysis/analyze_progressive_al.py "$OUTPUT" --budgets 5 10 20 30 40 --out morphology_pal_analysis
python analysis/compare_morphology_al.py --baseline "$BASELINE_REFERENCE" --proposed "$OUTPUT" --budgets 5 10 20 30 40 --out comparison_resnet50_vs_morphology
```

Comparison verifies shared initial IDs, compatible hyperparameters, progressive lineage, ordered Random IDs, equal evaluation image order and labels. CSVs: paired_metrics, paired_aulc, coverage, label_efficiency, per_class_recall, selection_overlap, training_cost, calibration. Plots: PNG 300 DPI and SVG. Positive gain is always better (error reduction for lower-is-better metrics). nAULC only computed for complete requested budgets, threshold crossings are first observed, not guaranteed sustained performance. Training time excludes cache extraction/acquisition. The audit records extraction wall time. Single-seed results are descriptive; use additional matched baseline references/seeds for statistical inference. Simulated bag-level purity is object-count based, not mass or varietal purity.

## 5. Optional representation-only replay

```bash
REPLAY_SELECTION=1 OUTPUT="$PWD/runs/morphology_replay" bash scripts/run_all_morphology_al.sh
python analysis/compare_morphology_al.py --baseline "$BASELINE_REFERENCE" --proposed runs/morphology_replay --out comparison_replay
```

Replay fixes all labeled sets to baseline IDs to isolate representation. Do not mix replay and independent PAL outputs. Independent PAL measures overall fusion and acquisition effects, not isolated causality. Random is always fixed-selection.

## Tests performed

- CPU synthetic image end-to-end test: descriptor extraction/cache, train-pool scaler, 2112-D embedding, 13,120 extra parameters, unlabeled inference without labels, actual one-epoch ResNet50 (torchvision fallback) warmup, random/entropy/hybrid 5%, checkpoint load and completed-stage skip. Run `python tests/test_morphology_pal.py`.
- 25 reference selections in supplied historical baseline ZIP checked against sample paths reconstructed from its logged CSVs (not an independent check of actual local manifests).
- Comparison tested against an identical-value synthetic mirror of the real baseline archive: 25/25 matched runs, 275 metric rows, 55 nAULC rows, zero differences expected and verified. This fixture is not a morphology experiment and is not shipped.
- Python compilation and shell syntax checks passed.
- No real GrainSet images, ImageNet weights, timm installation, or GPU in this environment; full timm/CUDA training and mask quality are not verified.
