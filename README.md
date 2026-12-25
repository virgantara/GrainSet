# PAL57 — Meta-MQAL development package

Extract at the existing GrainSet root (alongside `src`, `scripts`, `runs`). Only new files are supplied; PAL50–56 locked scripts are unchanged. Requires the same environment, CCMA clone and PAL52–56 provenance/checkpoints as PAL56. No extra pip packages required beyond that environment.

```bash
conda activate grainset-env
python tests/test_pal57_meta.py
python scripts/run_pal57.py --dry-run
bash scripts/run_pal57_serial.sh --seeds 45 --methods PAL57-A PAL57-B PAL57-E --max-budget 10 2>&1 | tee pal57_pilot.log
bash scripts/run_pal57_serial.sh 2>&1 | tee pal57_full.log
python scripts/report_pal57.py
# Only after freezing all development decisions:
python scripts/run_pal57.py --test-only
python scripts/report_pal57.py
```

Defaults: seeds 45–49; 5,10,15,20,25,30,40%; 10 meta steps, 1024 candidates, Adam 0.001, virtual SGD 0.001, confidence threshold 0.8. CLI overrides must remain identical across resume and test; changing hyperparameters requires a new output directory (rename the old one first). Output `runs/pal57_meta_mqal`. Pilot reuses the same provenance and resumes automatically. Do not use test-only on a pilot unless intentionally freezing the entire development run. No W&B integration in this version; CSV and logs are local.

## Methods
A: full pool factorized BADGE (PAL54 implementation). B: original PAL56 MQAL-BADGE selector (CCMA score + impurity disagreement, shortlist, BADGE). C: budget scheduled four-signal rank weights. D: EMA softmax state weighting. E: four global logits. F: context MLP (7-32-16-4). G: sample MLP (state + four per-sample scores). H: F without quantification meta-loss. I: F without morphology score or teacher, RGB self pseudo-labels and binary impurity uncertainty instead of cross-modal impurity disagreement. J: F without classification meta-loss. All methods share the original morphology-margin 5% prefix, so I is a post-prefix ablation, not a completely morphology-free pipeline.

C–J use rank-normalized entropy, nearest-labeled cosine distance, RGB/fusion JSD, and absolute IM probability disagreement (I uses RGB IM Bernoulli variance). Final shortlist is 3*k then factorized BADGE. B uses the unchanged PAL56 selector, not the four-component fixed uniform score. Different intermediate budgets mean B is a rerun, not identical to the old PAL56 trajectory. A–J all train RGB target models as in PAL56; fusion teacher is fully trained on the same revealed labels when needed, reused at 5% and on resume. This keeps target architecture comparable. Meta virtual updates use the actual RGB linear classifier and, when available, the fusion classifier on cached fused features; no separate trainable fusion head exists in this repository. Morphology MLP/backbones frozen in virtual updates. No full-model virtual pilot implemented. Teacher pseudo-label confidence filtering is implemented, temperature calibration is not. Teacher is refreshed after each acquisition, not reused across different label sets. Meta objective CE + 100*MSE of bag impurity fractions, minus 0.001 entropy; constants are design choices, not tuned optima. Candidate sampling is seeded uniform. Meta optimizer persists across rounds. No hidden train pool labels used in selection; only revealed train labels and validation labels. Soft weighting is a surrogate, not exact differentiation through BADGE.

## Evaluation and fairness
The fixed stratified half of original validation is used for meta-objective and state signals; original full validation remains used for early stopping and development metrics to preserve PAL56 training protocol. Consequently **all validation results are development-only**, including the unused half because early stopping sees it. Independent original test is untouched until explicit `--test-only`, which locks requested checkpoint plan and blocks further training. Test predictions stored separately from historical prefix. Test metrics use the same IM class (7) and bag protocol as PAL56; this is object-count impurity, not mass/varietal purity. Meta bags use feasible sizes/rates only (4 repetitions per feasible combination). All methods have access to same validation labels; report the 3,095 validation labels separately from the training acquisition budget. Historical PAL56 seeds only; new independent seeds need new matched prefix protocol. Five seeds are exploratory, not confirmatory. Test lock is local, not a substitute for preregistration.

## Outputs
Per stage acquisition JSON/digest, score/weight arrays, meta loss and gradient history, optimizer state, training checkpoint and validation predictions. Resume checks acquisition and parent hashes; incomplete writes fail closed (move incomplete stage aside if needed). `report_pal57.py` collects curves and per-seed normalized AULC for complete 5–40% trajectories. No automatic significance claims.

## Verification
Synthetic CPU test verifies nonzero meta-gradient, updates in all three weight networks, normalized weights, masked morphology, and no gradients on actual classifier parameters. Python syntax checks. Full CUDA training and integration require the original local data and checkpoints; not verified here. No claim of successful end-to-end run.
