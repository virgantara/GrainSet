# PAL48-A — Native morphology-only acquisition

A controlled acquisition-model study, not MQAL itself. Six independent online
progressive trajectories per seed: RGB, 30-D morphology MLP, true RGB+morphology
fusion, each with Margin or the original pinned OO4AL RankedMS selector. Every
reported target classifier at 5% and later is RGB ResNet50. No historical query
IDs or weights are reused. Only the protocol and reference source fingerprints
are loaded from the completed PAL47 seed-42 2% runs.

## Run

From the existing GrainSet root, with PAL45–PAL47 installed and the rice cache:

```bash
conda activate grainset-env
unset OUTPUT
export CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
set -o pipefail
python scripts/run_pal48a.py --max-budget 10 --dry-run && \
/usr/bin/time -v python -u scripts/run_pal48a.py --max-budget 10 --seeds 42 2>&1 | tee pal48a_10pct.log
```

The actual runner requires CUDA even for dry-run, and runs the original RMS
CUDA preflight when RMS is selected. No additional packages beyond the working
PAL47/PAL45 environment. The default seed is 42. A 5% pilot is optional;
`--max-budget 5` trains 3 warmups + 6 targets. Extending to 10% adds 6 targets
and 4 selector models. Total at 10%: 19 training stages per seed. Extending
to 40%: 49 stages per seed. `--methods margin` or `--acquisition-models morph_only`
can restrict the run. Never change code or runtime versions mid-trajectory.

## Protocol

* Seed-specific shared random 2% labeled set, 495 IDs. Fresh warmups: one per
  acquisition architecture, shared across the two methods. 50 epochs and
  patience 50; best validation Macro F1 checkpoint. Later stages use 50 epochs
  maximum and patience 10. Same RAdam, learning rate, schedule, image transform,
  batch size and round seed as PAL47. All target/selector training is fresh from
  its standard initialization, not fine-tuning the previous checkpoint.
* At every round, the previous same-trajectory selector chooses new labels
  from the full unlabeled pool; target RGB is trained on cumulative IDs. RGB
  acquisition reuses its own RGB target as the next selector. Fusion and
  morphology-only train a separate selector on the same revealed labels only
  when a subsequent budget is requested. No future selection is replayed.
* Morphology-only is the same 13,128-parameter PAL47 MLP. Training, validation
  and acquisition read the standardized 30-D cache without images. This
  eliminates image loading and augmentation RNG consumption; its fresh
  training need not reproduce PAL47's image-loading morphology-only run.
* Original RMS gets raw float32 logits and executes the unchanged author
  query_samples/rankedms in the PAL45 isolated worker. No CMaM; unified
  GrainSet training, not reproduction of the whole OO4AL framework.
* No hidden pool labels are provided to either selector. Labels are revealed
  after selection for training and descriptive acquisition class counts.
* Validation-only metrics and 360 simulated bags follow prior experiments.
  The independent test is not evaluated. Seeds >42 change both initial
  labeled set and training seed (unlike PAL47 fixed-set training seed controls).

## Outputs

`runs/pal48a/warmup/seed_42/{rgb,morph_only,true_morph}/` contains shared
warmups. `runs/pal48a/seed_42/<method>/<acquisition_model>/single_5pct/`
(and later budgets) contains acquisition.json, pool_predictions.npz
(pool IDs, logits, probabilities only), target_rgb/ and when needed selector/.
Each training directory contains selection, result, history, revealed label
CSV, best.pt and validation predictions/confusion/metrics. Fingerprints bind
parent checkpoints, configs, source files, cache, manifests and pool arrays.
A Linux file lock prevents parallel writers to the same output root.

CSV reports: summary.csv (RGB target rows), warmup_summary.csv,
acquisition_classes.csv, seed_summary.csv, integrated.csv (complete 5–10% or
5–40% ranges only). Use summary metrics, not selector validation metrics,
for acquisition effectiveness. nAULC is normalized trapezoidal area using
numeric budgets. Timing tracks model load, unlabeled inference, selector wall
time, RGB target training, separate selector training and shared warmup. The
integrated trajectory time includes one warmup per trajectory for accounting;
actual runtime amortizes shared warmups across methods. It excludes cache
construction and file/hash audit overhead. Query time excluding load is closer
to PAL45 timing, but not a controlled historical speed benchmark. GPU allocated/
reserved peaks cover PyTorch pool model in the main process, not the isolated RMS
worker or system-wide VRAM. Resumed training time is partial and flagged.
Morphology-only acquisition avoids CNN pool inference, not RGB target training.

Repeat the same command to resume or extend; completed stages are skipped only
when the saved provenance and artifact hashes match. If training produced
best.pt but no result.json and no last.pt (interruption during final export),
move that training directory aside and rerun; do not delete earlier stages.
If a fingerprint changes, investigate rather than edit the saved hashes.

## Tests and limitations

`python tests/test_pal48a.py` uses tiny synthetic models on CPU and the pinned
original RMS with CUDA tensor transfer / subprocess launch mocked solely for
the test. Optional argument: PAL47 results zip, to validate the source configs
and code fingerprints. The full six-path synthetic 5→10% test verifies online
selection, cache-only inference without image files, progressive nesting,
separate RGB targets, resume and tampered-pool rejection. Actual ResNet50,
full image/cache data and CUDA runtime require execution on the workstation.
No empirical improvement or speedup is claimed until PAL48-A is run.
