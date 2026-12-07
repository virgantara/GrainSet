# PAL41 — UHerding-Margin (classifier-feature adaptation)

Reference: Bae, Sutherland, Oliveira. Uncertainty Herding: One Active Learning Method for All Label Budgets. ICLR 2025.
Official code: https://github.com/BorealisAI/uherding (core: deep-al/pycls/al/uherding.py; upstream license: CC BY-NC-SA 4.0).
This independently written implementation follows the upstream greedy uncertainty-weighted coverage objective, with a dense FP32 kernel and lazy marginal-gain updates. It is not a reproduction of all paper settings: it uses current classifier features, all candidates, 2% shared warmup, and T=1 by default (not fitted temperature scaling). Default bandwidth is the smallest positive distance between normalized labeled embeddings, approximated in FP32; duplicates/numerical zeros are ignored. The upstream default uses SimCLR features and its README example enables adaptive radius and temperature scaling. Do not claim exact reproduction or method novelty for this adaptation.

## Files
- src/al/uherding.py: objective and selection
- src/al/acquisition.py: method registration
- src/train_al.py: acquisition, lineage and config integration, diagnostics
- scripts/run_pal41_uherding.py: progressive runner reusing warmup config
- analysis/analyze_morphology_pal_csv.py: extended comparison with earlier PAL outputs
- tests/test_uherding_pal.py: synthetic CPU objective and pipeline tests

The ZIP is based on grainset_proj.zip. Back up local changes; apply the ZIP only to compatible source. A unified diff is provided separately for existing files. The five previous methods and training architecture remain unchanged. For morphology, the old Margin baseline metadata is used only to verify initial IDs, manifest indices and hyperparameters/parent budget, not to replay its selection.

## Run
Activate your existing working GrainSet environment; no new dependencies beyond existing PyTorch, NumPy, pandas/matplotlib for analysis. From project root:

```bash
python tests/test_uherding_pal.py
find runs -path '*/single_2pct/random/seed_42/best.pt'
export OUTPUT="$PWD/runs/morphology_active_learning" # change to actual output containing warmup
export MORPH_CACHE="$PWD/feature_cache/rice/morphology_v1.npz"
python scripts/run_pal41_uherding.py --dry-run --max-budget 10
python scripts/run_pal41_uherding.py --max-budget 10
python scripts/run_pal41_uherding.py --max-budget 40
```

For RGB set OUTPUT to existing RGB PAL directory. If no shared Random 2% checkpoint is present, run `bash scripts/run_one_al.sh random 2` with the original baseline environment/hyperparameters and OUTPUT set. Do not copy morphology checkpoints into RGB. The runner reads the warmup result configuration and for morphology uses the exact baseline reference path recorded there. Keep all parent checkpoints. Completed rounds are skipped by existing config guards. Changing radius/temperature/device requires a separate output variant with a matching warmup (do not mix variants).

The `--dry-run` option prints the planned commands and checks warmup/cache paths, but does not run dataset or CUDA verification. Start with 5% or 10% to monitor time. Full kernel for 24,272 unlabeled candidates is ~2.20 GiB, plus features and temporary allocations; use `--uherding-device cpu` if GPU memory is insufficient (may be slow). The lazy algorithm remains worst-case expensive; log radius, inference, kernel/greedy and total acquisition time. GPU results/time have not been tested here. Keep default radius and T for the screening run; compare fixed radius or fitted temperature only in separate, predeclared experiments, not by selecting on test performance.

## Analysis
If both live output directories contain the original methods as well as new ones:

```bash
python analysis/analyze_morphology_pal_csv.py "$MORPH_OUTPUT" --baseline "$RGB_OUTPUT" --budgets 5 10 --out results/pal41_screen
python analysis/analyze_morphology_pal_csv.py "$MORPH_OUTPUT" --baseline "$RGB_OUTPUT" --budgets 5 10 20 30 40 --out results/pal41_full
```

Use full grids only for nAULC ranking. `uherding_vs_margin.csv` has positive gain when UHerding wins; `uherding_acquisition_cost.csv` records measured query runtime; `paired_metrics.csv`, `paired_aulc.csv`, `selection_overlap.csv`, `class_distribution.csv`, and figures compare existing methods. No actual GrainSet training results are bundled; CPU tests use synthetic images and torchvision fallback. No statistical claims can be made with one seed.
