# PAL45 – OO4AL author Ranked Margin Sampling under unified GrainSet PAL

Apply to the uploaded `oddy_pal(2).zip` source version. No changes under external/OO4AL or previous method implementations. `oo4al_upstream_rankedms` is the original RMS selector, **not full OO4AL (CMaM+RMS)**. GrainSet training, warmup, class count, evaluation, budget schedule, pool order and full unlabeled candidate pool remain unchanged. The original author launcher shuffles/subsamples candidates; this is intentionally not reproduced under the unified protocol. The worker takes actual unrounded-to-probability GrainSet logits (FP32 after the existing AMP inference), uses Identity as a logits passthrough, executes author `query_samples(..., 'rankedms', ...)`, which calls `get_RankedMS`, then uses original `main.py` flag=1 selection. Dummy labels=-1; no hidden labels or validation/test examples are sent. No fallback or local RMS formula in production. No CMaM training augmentation is applied; integrating CMaM with morphology needs separate controlled model/augmentation experiments.

## Install

From project root, back up `src/train_al.py`, `src/al/acquisition.py`, `scripts/run_upstream_pal.py`, then unzip patch into root. Install exact uploaded original archive (39 non-cache files, unchanged):

```bash
python scripts/install_oo4al_snapshot.py "$HOME/Downloads/OO4AL-main.zip"
PYTHONPATH="$PWD/src" python -c 'from al.oo4al_upstream import provenance; print(provenance())'
```

Installer refuses mismatched existing files; never replaces an existing clone. Archive comment records e28f8f33749492d30ace689a2d5cf1fe7e75cc97; only a clean matching Git clone independently verifies checkout HEAD/origin. All non-cache files are hashed. If preferred, clone original into external/OO4AL and checkout this commit before invoking installer. Do not run historic requirement.txt in grainset-env.

## Runtime and tests

```bash
export CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python -c 'import torch,numpy,scipy,sklearn,six,tqdm; print(torch.__version__, torch.version.cuda, numpy.__version__)'
python scripts/oo4al_upstream_worker.py --preflight
python tests/test_oo4al_upstream.py
python tests/test_oo4al_upstream_pipeline.py --tiny
python tests/test_al_core.py
```

CPU-only tests deliberately mock CUDA transfer and subprocess dispatch to exercise author code and actual GrainSet control flow on synthetic images. GPU preflight runs actual CUDA author code with 129 synthetic logit rows; production fails closed if CUDA missing. Original implicit softmax dimension warning is expected; do not edit original file. No FAISS or submodlib needed for RMS.

## Run

```bash
export RGB_OUTPUT="$PWD/runs/active_learning"
export MORPH_OUTPUT="$PWD/runs/morphology_active_learning"
export MORPH_CACHE="$PWD/feature_cache/rice/morphology_v1.npz"
set -o pipefail
python scripts/run_upstream_pal.py --method oo4al_upstream_rankedms --architecture rgb --output "$RGB_OUTPUT" --max-budget 5 --device cuda --workers 0 --dry-run
/usr/bin/time -v python -u scripts/run_upstream_pal.py --method oo4al_upstream_rankedms --architecture rgb --output "$RGB_OUTPUT" --max-budget 5 --device cuda --workers 0 2>&1 | tee pal45_upstream_rgb_5pct.log
/usr/bin/time -v python -u scripts/run_upstream_pal.py --method oo4al_upstream_rankedms --architecture morphology --output "$MORPH_OUTPUT" --max-budget 5 --device cuda --workers 0 2>&1 | tee pal45_upstream_morph_5pct.log
```

After both 5% stages pass, repeat with `--max-budget 40` and separate full log names. Run sequentially. Existing completed stages are checked then skipped. The runner reads training settings from the shared warm-up for each architecture. Each round trains using the same GrainSet training routine. The previous stage model provides acquisition logits. New results go to `single_{5,10,20,30,40}pct/oo4al_upstream_rankedms/seed_42` within each output root. `selection.json` and `acquisition_diagnostics.json` include source lock, ordered pool digest, logit digest, selected IDs and timings. Existing previous PAL results are untouched.

## Test scope

Tested locally with CPU PyTorch 2.10, NumPy 2.3.5, Python 3.13; Python 3.9 syntax parsed. Actual GPU/runtime with torch 2.6+cu124, full GrainSet data and 40% trajectories not tested here. RMS uses O(N*C) logit storage, no N*N kernel. Memory risk of concurrent parent/worker CUDA contexts remains; profile with nvidia-smi. Do not treat resource estimates as measured peak.
