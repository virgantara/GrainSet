# PAL51 Weights & Biases (W&B) monitoring add-on

Install on the same existing GrainSet repository with `pal51_adaptive_acquisition_patch.zip`.
This add-on adds the launcher and tests only; no locked PAL50/PAL51 trainer, acquisition code or provenance is edited. W&B is an external monitor, original CSV/JSON/checkpoint files remain authoritative. Applies to **PAL51 development** (A/B/C/M), not the optional PAL52 runner. No test scoring is started.

## Install

```bash
cd ~/OddyProjects/GrainSet
conda activate grainset-env
unzip -n ~/Downloads/pal51_wandb_monitoring_patch.zip -d .
# If already installed in grainset-env, do not unnecessarily upgrade dependencies:
python -c "import wandb; print(wandb.__version__)"
# Only if missing: python -m pip install wandb
wandb login
python tests/test_pal51_wandb.py -v
```

Run from the working repository. In the browser authenticate W&B via the normal login; never put API key in code or logs. The original PAL50 strict Python/torch/sklearn/cache/source lock still applies. Do not upgrade those dependencies.

## All-prerequisite dry-run (no W&B login or GPU training)

```bash
python scripts/run_pal51_wandb.py --through B --dry-run
```

## Serial online tracking

```bash
python -u scripts/run_pal51_wandb.py --through B --mode online --project grainset-mqal-pal51
```

This is the replacement **launcher** for running A+B serially, with seed-51 pilot to 10% and full 3-seed runs to 40%. W&B initializes before each single-case training process. Runs grouped by method and named method-seed; online run ID stable across pilot and full/resume on same project/path/locked code. Original training process still has WANDB_MODE=disabled to prevent duplicate external adapter W&B runs; the monitor initializes its own W&B run with explicit online/offline mode.

- All A/B/C: `python -u scripts/run_pal51_wandb.py --through C --mode online`
- Skip pilot: `python -u scripts/run_pal51_wandb.py --through B --skip-pilot`
- C only: `python -u scripts/run_pal51_wandb.py --groups C --skip-pilot`
- Single seed pilot: `python -u scripts/run_pal51_wandb.py --through B --seeds 51 --max-budget 10`
- Explicit team: add `--entity YOUR_WANDB_ENTITY`
- Existing results only: `python scripts/run_pal51_wandb.py --through C --sync-existing`. Sends available stage metrics for existing case directories, no training. Epoch history from previous non-W&B launches is not reconstructed.

Do NOT start alongside the original serial script on the same project. If already running, either let it finish then use sync-existing, or stop it with Ctrl-C and restart with monitor. Original checkpoints/artifact verification govern resume. The W&B monitor maintains per-case local stdout logs under logs/pal51_wandb/. W&B telemetry failure mid-training is reported, but training continues; rerun sync-existing to recover stage metrics. Initialization errors stop before launching that trajectory. Child nonzero status stops serial processing. Original trainer's resume/orphan-file rules still apply.

## Offline mode

```bash
python -u scripts/run_pal51_wandb.py --through B --mode offline
```

Offline mode stores separate W&B sessions locally (offline SDK resume is not assumed). Prefer `--skip-pilot` if no separate pilot wanted on dashboard. To later sync, after login:
```bash
wandb sync logs/pal51_wandb/wandb/offline-run-*
```
Repeat per folder if the installed CLI does not accept the wildcard list.

## Dashboard

- `stage/val_macro_f1`, `stage/val_top1`, `stage/val_impurity_mae_pp_soft`, `stage/val_im_brier`, etc. plotted against `budget_pct` (5,10,20,30,40).
- `acquisition/selected_quota`, `acquisition/fisher_fraction`, `acquisition/fisher_count`, `acquisition/gain_q0/q10/q25`, variance and representation.
- `gate/morph_f1`, `gate/fusion_f1`, `gate/gate_seconds` only when a readiness gate executes.
- `epoch/target_10pct/train_loss`, `epoch/target_10pct/val_macro_f1`, and equivalent per-budget selector/warmup/gate namespaces. Epoch metrics are parsed from original trainer stdout; shared models log epochs under whichever trajectory actually trained them, not duplicated across other methods. Stage metrics are logged independently for every applicable trajectory and seed. Epoch progress becomes available after each epoch, budget metrics after target result is committed. Cost details from curve.csv at trajectory end.
- N-AULC and total timing in run summary after original integrated.csv is available. No images, checkpoints, pool IDs, manifests or source code uploaded intentionally. SDK may still record normal system telemetry. W&B console capture and git tracking explicitly disabled.
- Partial trajectory failures and W&B telemetry warnings are visible locally. For research interpretation use validated original CSV/JSON, not W&B charts alone. W&B run IDs are monitoring IDs, not statistical replicates.

Validation in authoring environment: 5 unit tests with fake W&B Run, Python 3.9 grammar and original group mapping checks; actual SDK authentication/network and GPU training not executed here.
