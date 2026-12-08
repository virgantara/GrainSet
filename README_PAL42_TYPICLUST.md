# PAL42 — TypiClust (GrainSet adaptation)

Reference: Hacohen, Dekel, Weinshall, ICML 2022, https://proceedings.mlr.press/v162/hacohen22a.html ; official MIT-licensed repository https://github.com/avihu111/TypiClust . This independent implementation preserves capped clustering, static cyclic priority, squared L2 typicality and re-computation on remaining points; uses CPU sklearn, fixed random state, n_init=3, and exhaustion/singleton/small-cluster guards. Classifier representations are L2 normalized; cached descriptors use training-pool standardized values without extra L2. This is not the original SSL-feature experimental setup. No hidden labels or validation/test data used by the selector.

Apply over PAL41 patch (not over unpatched GrainSet). Review git diff first. Requires existing sklearn and threadpoolctl, no FAISS needed. Reuses all existing training hyperparameters. Does not overwrite old method result directories. Do not change max-clusters or threads mid trajectory. The baseline Margin reference only validates protocol and initial IDs, not acquisition selection. Existing warm-up metadata and classifier checkpoints must be retained. Raw morphology selection does not need a checkpoint, but training and output must use the morphology architecture. Audit invalid feature rows before raw morphology selection. The CPU clustering stage may take longer on high-dimensional embeddings. Selection prints progress every 250 picks after clustering.

```bash
python tests/test_typiclust_pal.py
export MORPH_OUTPUT="$PWD/runs/morphology_active_learning"
export RGB_OUTPUT="$PWD/runs/active_learning"
export MORPH_CACHE="$PWD/feature_cache/rice/morphology_v1.npz"
python scripts/run_pal42_typiclust.py --output "$MORPH_OUTPUT" --max-budget 5 --dry-run
python scripts/run_pal42_typiclust.py --output "$MORPH_OUTPUT" --max-budget 10
python scripts/run_pal42_typiclust.py --output "$RGB_OUTPUT" --max-budget 10
python scripts/run_pal42_typiclust.py --output "$MORPH_OUTPUT" --feature-space morphology --max-budget 10
# Repeat with --max-budget 40 to finish all rounds.
python analysis/analyze_morphology_pal_csv.py "$MORPH_OUTPUT" --baseline "$RGB_OUTPUT" --budgets 5 10 20 30 40 --out results/pal42_comparison
```

The runner dry-run prints planned subprocess calls; training and manifest checks are not executed. PAL42-A/B write `typiclust_classifier`; PAL42-C writes `typiclust_morphology`. Analysis includes `typiclust_comparison.csv` and `typiclust_acquisition_cost.csv`. Raw morphology is an exploratory variant, not the official paper baseline. For a closer paper reproduction, use frozen self-supervised embeddings in a later experiment. Results remain validation/seed 42 unless independently tested. Synthetic CPU tests do not establish GPU performance.
