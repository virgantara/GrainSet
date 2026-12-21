# PAL54 — Joint Morphology–Quantification Gradient Embeddings (MQAL++)

Additive patch for the existing GrainSet project **as in mqal_new.zip**. No existing
PAL50/51/52/53 source file, protocol lock, checkpoint, dataset, or result is replaced.
Run on the original training workstation from the GrainSet root in grainset-env.
Only the PAL52 reuse cohort is supported in v1 (45–49), by design.

## Frozen experiment

| ID | --methods argument | Definition |
|---|---|---|
| A | Morph-RGB-BADGE | shared morphology-margin 5% -> RGB BADGE |
| B/E | Morph-Fusion-BADGE | shared 5% -> fusion BADGE, no quantification |
| C | Morph-Fusion-BADGE-Fisher | shared 5% -> fusion BADGE, separate Fisher quota |
| D | MQAL++ | shared 5% -> joint morphology/classification–quantification gradient geometry |

B and E are the same ablation, so train once. A/B/C/D use exactly the same
factorized D² seeding engine to control the RNG and numerical implementation.
The PAL53 author BADGE baseline remains untouched and is merged into the report.
The A-vs-original-BADGE comparison also differs in implementation (float64 and
NumPy Generator vs author RNG); do **not** attribute any difference solely to early
morphology. A-vs-B isolates the acquisition representation (and selector training);
B-vs-D isolates the joint quantification component, C-vs-D compares separate quota
with joint weighting; C-vs-MQAL-Decay compares the new BADGE engine against RankedMS.

The same exact initial 495 samples, morphology-margin prefix to 1,238 samples and
existing shared fusion selector at 5% are audited using original checkpoint bindings.
The target classifier is always RGB. Later fusion selectors are trained independently
on their current labeled sets. Query budgets are cumulative 5,10,20,30,40%.
No method can improve over a different arm at 5%, because that point is identical.
There are 4 methods x 5 seeds x 4 new budgets = 80 new RGB target trainings and
3 fusion arms x 5 seeds x 3 new auxiliary stages = 45 new fusion selector trainings
(the 5% selector is reused). The old timing is counted in each trajectory for fair comparison.

For C (separate quota) and D (joint weight), the frozen decay is 0.25,0.10,0.05,0
at targets 10,20,30,40. For C the quota is a count fraction, for D it is a
relative squared norm weight, **not a count fraction**. For D,
quantification_count=0 means there is no dedicated quota, not no Fisher benefit.
All four methods use D² seeding after 5%. At 40% all are pure BADGE on their
own current states (different earlier selections).

## Mathematical implementation

r = softmax(logits) - onehot(argmax(logits)); g_C = r outer h.
Using the existing PAL48-B projected binary logistic impurity head and label-free
proxy bags, P = ridge I + sum_l q_l(1-q_l) z_l z_l^T; R rows are proxy-bag gradients.
g_Q(i) = sqrt(q_i(1-q_i)/(J*(1+q_i(1-q_i)*z_i^T P^-1 z_i))) R P^-1 z_i.
The code asserts ||g_Q(i)||² = the original PAL48-B Fisher score (float64).
P and proxy bags are frozen within the joint acquisition round.
Scale each whole block by pool RMS norm; do not normalize each row.
g_joint = [sqrt(1-alpha)*g_C/s_C; sqrt(alpha)*g_Q/s_Q].
K-means++ seeding: first max norm, then sample proportional to nearest squared
distance to selected centers. The classification kernel is factorized:
<g_C(i),g_C(j)> = <r_i,r_j><h_i,h_j>. No dense class-times-feature allocation.
GPU float64 is used for the distance engine; the offline version uses NumPy.
If all remaining D² values are zero, uniformly sample an unselected point and log
the degenerate rule. This is not a substitute AL algorithm.
C applies the original blockwise Fisher selector conditioned on BADGE-selected
classification IDs. Joint D does not claim to optimize exact batch Fisher variance.
Neither labels of unlabeled candidates nor test metrics enter acquisition.

## Requirements

Original environment, dataset mounts and source/checkpoint paths must remain
identical to PAL50/PAL52. Required existing results include runs/pal47, pal50_final,
pal51_dev, pal52_final_reuse, pal53_extra_reuse, original model weights and cached
morphology. PAL53 does not have to be retrained. No new dependency installation.
The old p.setup and PAL52 provenance checks are intentionally strict; do not edit
the existing locks to bypass an error. Dry-run and real-feature preflight require
the original GPU machine. Offline tests need only NumPy and the existing PAL48B
source file; reporting uses the existing SciPy dependency.
Plan adequate disk space for the new checkpoints and NPZ feature states (80 new
target runs and 45 auxiliary runs); 100 GiB free is a conservative starting
recommendation, not a measured bound. Check df -h before committing full training.

## Install and run

Copy this zip into the GrainSet root and extract it there. All commands below are
single physical lines for RDP.

    unzip -t pal54_mqalpp_joint_gradient_patch.zip
    unzip -n pal54_mqalpp_joint_gradient_patch.zip -d .
    python -m unittest discover -s tests -p test_pal54_offline.py -v
    python -u scripts/run_pal54.py --dry-run
    python -u scripts/run_pal54.py --preflight

Pilot: one seed, each arm, new 10% stages only:

    set -o pipefail
    /usr/bin/time -v python -u scripts/run_pal54.py --seeds 45 --max-budget 10 --wandb-mode online 2>&1 | tee pal54_pilot.log

Serial: all methods, seeds, and budgets, validation only by default:

    set -o pipefail
    bash scripts/run_pal54_serial.sh --skip-pilot --wandb-mode online 2>&1 | tee pal54_full.log

Optional one-shot testing on the EXISTING reused PAL52/PAL53 test (not independent confirmation):

    bash scripts/run_pal54_serial.sh --skip-pilot --wandb-mode online --use-pal53-test 2>&1 | tee pal54_full.log

Recommend validation-only first. Then once complete, evaluate with an explicit
acknowledgement. This is a post-test exploratory comparison, not a new independent
confirmatory experiment:

    /usr/bin/time -v python -u scripts/evaluate_pal54.py --acknowledge-reused-pal50-test 2>&1 | tee pal54_test.log
    python scripts/report_pal54.py --split test
    python scripts/collect_pal54.py

Budget-limited serial run to 10 or 20% is also supported, without test evaluation:

    bash scripts/run_pal54_serial.sh --max-budget 10 --wandb-mode online 2>&1 | tee pal54_10pct.log

Use the exact same command to resume after an interruption; completed acquisition
and training artifacts are skipped. Partial stage completion is committed at each
successful budget. If interrupted between publishing acquisition.json and its digest
receipt, audit and repair from exact evidence before continuing; do not delete
checkpoints or silently rewrite provenance. The original trainer handles its own
last.pt recovery. A failure manifest is saved and the runner exits rather than
silently substituting a different acquisition. Existing PAL52/PAL53 are read-only.
Once test evaluation is locked, further PAL54 training is intentionally prohibited.

    python scripts/run_pal54.py --audit
    python scripts/run_pal54.py --audit --deep-audit

Deep audit replays expensive acquisition from saved NPZ states and may take time.
Use audit after the run (not concurrently). The analysis ZIP excludes weights, large
NPZ files, and W&B internals; retained training files support deep audit on the
workstation. Default online W&B logs common metrics, time, alpha and rho; offline/
disabled modes also supported. Local CSV is authoritative.

## Results

runs/pal54_joint_reuse/{summary.csv,integrated.csv,comparison/}
and, after explicit test evaluation, test_summary.csv and test_integrated.csv.

Merged reports cover all PAL52, PAL53 and PAL54 methods with mean/SD per budget,
nAULC 5–10 and 5–40, paired effects, per-seed contrasts and timing. TypiClust remains
incomplete at higher budgets; missing points are not fabricated or ranked as complete.
Paired comparisons are descriptive with pointwise confidence intervals and sign
tests; the pre-existing PAL52 primary family is NOT altered. With five seeds the
two-sided exact sign test cannot yield p<.05. Reusing the already inspected test
set must be disclosed. No proof of global novelty or superiority is supplied.

## Verification performed when assembling patch

Offline mathematical and branch tests, py_compile and shell syntax checks.
The original GPU/checkpoint/data environment was not available here. Run the
real-feature preflight on the original machine before committing training time.
