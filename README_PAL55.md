# PAL55 — Conditional Task-Fisher Weighted BADGE (CTF-BADGE)

Additive experiment for the **existing GrainSet project with PAL54 installed and
its PAL50/PAL52/PAL53/PAL54 artifacts/checkpoints still available**. This patch
does not replace any existing source, model, checkpoint, protocol, or result.
It uses the existing PAL48-B projected binary impurity surrogate, PAL54
factorized BADGE engine and RGB inference/training pipeline. It is not a fresh
standalone GrainSet installation. No new pip packages are required on the
original grainset-env workstation.

## Frozen question

Does conditional task-information weighting improve BADGE without changing its
gradient space? Three matched arms isolate the effect.

| CLI method | Rule | Lambda | Fisher precision update |
| --- | --- | ---: | --- |
| PAL55-BADGE-Control | Original factorized D² | 0 | none |
| PAL55-BADGE-StaticQ | D² times bounded task-gain weight | 0.20 | frozen |
| PAL55-BADGE-ConditionalQ | D² times bounded task-gain weight | 0.20 | one expected rank-one update per selected point |

The control, static and conditional arms use the **same exact 5% shared prefix**
as PAL54 (initial 2%=495; morphology-margin to 1,238), identical RGB target and
acquisition classifier, and the same seed policy as PAL54. No auxiliary fusion
selector is trained. The use of the shared 5% prefix intentionally isolates the
selection mechanism; it does not test BADGE-first 2→5% acquisition and does
not overwrite the original BADGE baseline. At 5% all results are identical.
At 10% the control logs its selection-order agreement/overlap with the PAL54
Morph-RGB-BADGE historical control, when that artifact exists. Later deviations
may propagate through different labeled sets.

Five seeds 45–49, cumulative budgets 5, 10, 20, 30, 40%; 3 × 5 × 4 = **60 new RGB
target trainings** in the full rerun. One-seed pilot through 10% = 3 trainings.
Historical metrics are retained as exploratory comparators; the primary matched
contrasts are static vs control, conditional vs static, conditional vs control.
No automatic hyperparameter tuning. Lambda 0.20 is a preregistered exploratory
choice, not a tuned optimum. Keep constant across all four new budgets, so the
conditional effect is not confounded by a decay schedule.

## Acquisition mathematics

- BADGE: r_i = softmax(logit_i) - onehot(argmax(logit_i)); g_i = r_i ⊗ h_i.
- D_i²(S) = min over j∈S ||g_i-g_j||². No morphology/Fisher concatenation.
- First center = original BADGE maximum gradient norm, unweighted.
- Projected impurity surrogate: z_i is a standardized projected feature,
  q_i is its binary impurity posterior and w_i = q_i(1-q_i).
- P_L = ridge I + Σ_l w_l z_l z_lᵀ; R has J fixed label-free proxy-bag gradients.
  Target proxy variance V(P) = tr(R P⁻¹ Rᵀ)/J.
- P_S = P_L + Σ_{j∈S} w_j z_j z_jᵀ (expected Fisher, no queried true labels).
  Σ_S = P_S⁻¹.
- Marginal task gain:
  Δ_i(S) = w_i ||R Σ_S z_i||² / [J (1+w_i z_iᵀ Σ_S z_i)].
- Normalize by round-initial maximum Δ_0,max; clip Δ_i/Δ_0,max to [0,1].
  If all initial gain is zero, set normalized gain to zero.
- Q_i(S) = D_i²(S) [1 + λ normalized_gain_i(S)].
  Sample from remaining points proportional to Q_i.
  Fisher factor lies in [1,1.20]; no fixed Fisher quota, no separate sampling.
- Static arm uses the same Δ_i(∅) at every step. Conditional recomputes marginal
  gain after every selected point. Sherman–Morrison rank-one updates maintain
  ZΣ, leverage and ZΣRᵀ on CPU/CUDA. Recompute exact small precision every 128
  selections to limit numerical drift. Sum of conditional marginal gains must
  match direct total proxy variance reduction within numerical tolerance.
- Lambda 0 delegates to PAL54 factorized BADGE exactly, including its stable
  first center and degenerate D² zero-mass uniform selection. In weighted arms,
  the same explicit uniform rule applies when D² mass is zero; no hidden
  fallback to another acquisition algorithm.

The reduction is exact **for the frozen, projected, linearized surrogate
objective**. It does not guarantee lower actual impurity MAE or better RGB
classifier accuracy; PAL54 demonstrated that the proxy may be misaligned.
Predicted q and bag gradients are fixed within a round, but P is updated.
Neither test labels nor oracle labels of the current batch enter selection.
Fisher is binary impurity-specific in PAL55; multiclass CIFAR/ImageNet
generalization is not implemented by this patch.

## Install (run from original GrainSet root)

Commands are one physical line each for RDP:

    unzip -t pal55_conditional_task_fisher_patch.zip
    unzip -n pal55_conditional_task_fisher_patch.zip -d .
    conda activate grainset-env
    python -m unittest discover -s tests -p test_pal55_offline.py -v
    python -u scripts/run_pal55.py --dry-run
    python -u scripts/run_pal55.py --preflight --seeds 45

The dry-run calls the original provenance/checkpoint validation and does not
train or write experiment results. Preflight runs inference over the real pool
and fits the original surrogate (then selects 8 candidates per arm); it does
not train target models or publish outputs. Run it to confirm original GPU
and dependencies. Check free space for saved feature states and checkpoints.

### Recommended pilot

    set -o pipefail
    bash scripts/run_pal55_serial.sh --pilot-only --wandb-mode online 2>&1 | tee pal55_pilot.log

The pilot trains only seed 45 through 10%. It audits the completed branches,
reports validation metrics and creates a shared-proxy comparison across all
three selection sets. Inspect learning metrics AND proxy variance before
committing the full plan. Pilot output is descriptive (n=1), not a ranking.

### Optional development extension through 20%

    bash scripts/run_pal55_serial.sh --max-budget 20 --wandb-mode online 2>&1 | tee pal55_20pct.log

### Full serial experiment (validation only, reuse completed pilot stages)

    bash scripts/run_pal55_serial.sh --skip-pilot --wandb-mode online 2>&1 | tee pal55_full.log

Alternative direct run for a selected arm (resume safely using the same command):

    python -u scripts/run_pal55.py --methods PAL55-BADGE-ConditionalQ --seeds 45 --max-budget 10 --wandb-mode online

Direct selected-arm runs may be reported independently with report_pal55.py.
The serial wrapper assumes all three arms for its shared-proxy audit. Existing
stage receipts are authority: verified completed target stages are not retrained;
the same hashes and configuration are required. Partial training resumes via
the original trainer. An orphan acquisition without its checksum receipt fails
closed and needs operator review of exact artifacts; do not delete checkpoints
or rewrite provenance to bypass a failure. Do not run two PAL55 processes on the
same output. Use the same machine/runtime. Code/dependency hashes are frozen.

### Audit and report

    python scripts/run_pal55.py --audit
    python scripts/run_pal55.py --audit --deep-audit
    python scripts/report_pal55.py --split val
    python scripts/audit_proxy_pal55.py
    python scripts/collect_pal55.py

Prior PAL52/53/54 files are read-only. Output:
runs/pal55_conditional_reuse/seed_<seed>/<method>/single_<budget>pct/
Each executed stage retains acquisition JSON + digest, state NPZ (for exact
replay), target RGB checkpoint, result JSON and stage receipt. Curve and
completion JSON are derived from stage receipts. For the 5→10 shared-prefix
audit, the static arm's saved proxy defines a common reference, including
the control which otherwise does not fit a proxy (fair timing). If states
differ between the two weighted arms the audit stops instead of falsely
treating them as identical.

Report includes full budget table, nAULC for 5–10/20/30/40 and 10–20/30/40,
paired contrasts with exact sign p and descriptive pointwise t CI, trajectory
costs, and historical comparators. Incomplete cohorts are flagged, never
ranked. Five seeds cannot give p<.05 with a two-sided exact sign test.
Analysis collector excludes the large replay NPZ/checkpoints; keep those
on the workstation. It collects PAL55 logs, scripts and prior summaries.

### Optional reused test (NOT independent confirmation)

Do not run during pilot/tuning. After all five seeds × three arms through 40%:

    /usr/bin/time -v python -u scripts/evaluate_pal55.py --acknowledge-reused-pal50-test 2>&1 | tee pal55_test.log
    python scripts/report_pal55.py --split test
    python scripts/collect_pal55.py

Or append --use-reused-test to the full serial wrapper. This explicitly
reuses the previously inspected PAL50/52/53/54 test distribution and locks
further training. It is exploratory, not confirmatory. A fresh held-out set
with frozen decisions is needed before a confirmatory superiority claim.
No automatic test evaluation by default.

## Checks and limitations

Offline tests: dense-vs-factorized weighted selection, exact original baseline
at λ=0, PAL54 Fisher identity, rank-one vs direct solve, telescoping variance
gain, bounds, degenerate case, invalid inputs, determinism, no duplicates,
budget-aware nAULC, incomplete pilot reporting, and optional CUDA test.
The local construction environment has NumPy/SciPy but no PyTorch or CUDA;
CPU math and report tests were run against the exact pal54_joint.py from the
uploaded PAL54 analysis. GPU performance, real-feature preflight and actual
training cannot be validated here. No accuracy, impurity gain, timing win or
global novelty claim is made. Compare with BAIT/Fast Fishing and relevant
goal-oriented AL literature before publication.
