# GrainSet PAL — author-source benchmark integration

Base: the uploaded `oddy_pal.zip` (PAL43-era). Install on that source tree after backing up local edits. Do not replace `external/` or delete previous results. This patch contains only GrainSet adapters, tests, runners, lock manifests, and restored missing PAL42 adaptation files.

## What is actually executed

| Method name (new) | Original selector | Inputs supplied by GrainSet |
|---|---|---|
| `tailor_upstream_div` | `external/TAILOR/strategy/strategies.py:get_strategies('thompson_div', ['galaxy','confidence','badge'])`, which calls `ThompsonMetaProcedure.sample` | full training-pool probability and embedding matrices, one-hot oracle labels, labeled IDs and prior stats |
| `uherding_upstream_margin` | `external/uherding/deep-al/pycls/al/uherding.py:UHerding` | previous classifier's actual logits and feature arrays through a dataset/model I/O adapter |
| `typiclust_upstream_classifier` | `external/TypiClust/deep-al/pycls/al/typiclust.py:TypiClust.select_samples` | previous classifier embeddings registered through the original feature loader |
| `typiclust_upstream_morphology` | same TypiClust class | standardized 30-D handcrafted descriptors; original feature loader also L2-normalizes them |

The original selection code, arm implementations, and original feature normalization (where applicable) are not rewritten. The Python worker is isolated so conflicting `pycls` / `strategy` module names cannot accidentally resolve from another repository. The TAILOR logging hook records actions and calls the original logger with W&B disabled. The original TAILOR portfolio in the final active launcher configuration is `galaxy`, `confidence`, `badge`, i.e. 10 arms with GrainSet's 8 classes. The original Dirichlet prior and signed class-diversity reward are retained. `stats_after` contains both positive and negative counts, and the actual upstream object updates them. The local validation formula checks the results, never chooses samples. The original GALAXY subprocedure uses the newly queried label within the acquisition batch, so this is **sequential annotation inside a batch**, not strict simultaneous blind-batch annotation. Only training-pool labels are supplied. No test/validation labels enter acquisition. This protocol distinction must be stated in the paper.

This is **author-code acquisition on the GrainSet PAL protocol**, not a reproduction of each paper's entire training experiment. The backbone, data, training budget, label schedules, and per-round RNG protocol intentionally remain GrainSet's. Original SSL features are not supplied in the project; the new geometry selectors use the explicitly identified GrainSet feature space. The original upstream implementations do not automatically become SOTA for GrainSet. Do not present adapted scores as official author-code scores.

## Source provenance

Run `python scripts/audit_upstream_sources.py`. The SHA-256 locks were generated from the actual uploaded `external/` source snapshots. If the real checkout has `.git`, the audit compares commit IDs, origin URLs, and tracked working-tree status. Each new selector also checks locked source hashes and, when available, the Git HEAD and tracked selector tree. No automatic git update or fallback. A snapshot with no `.git` can establish consistency with the supplied bytes, not prove the Git commit against GitHub. Pin rather than silently pull new versions. If you deliberately want a different revision, review it and generate a new benchmark/provenance lock; do not mix trajectories.

`external/versions.txt` records: UHerding 75299cd2acaba2a47d5f5218f2b55c28f308aaf7; TypiClust 4097a71c348f60492ab22be0c4c9da224e637af6; TAILOR 8a23e1407ea077cb4b4049ab0146d7ae15c370c0; SSAL dca8fb43f4e51b39fe1c99bbb18918a5efe890f3.

## Start with PAL43 upstream

The original TAILOR imports `wandb` and `submodlib` even when the active portfolio does not use the SMI arm. Install actual dependencies in the existing environment (prefer a cloned environment if compatibility is uncertain):

```
python -m pip install wandb 'git+https://github.com/decile-team/submodlib.git'
python -c 'import wandb, submodlib, scipy, sklearn, tqdm; print("upstream dependencies OK")'
python tests/test_tailor_upstream.py
```

Run from project root:

```
unset OUTPUT
export RGB_OUTPUT="$PWD/runs/active_learning"
export MORPH_OUTPUT="$PWD/runs/morphology_active_learning"
export MORPH_CACHE="$PWD/feature_cache/rice/morphology_v1.npz"
set -o pipefail
python scripts/run_upstream_pal.py --method tailor_upstream_div --architecture rgb --output "$RGB_OUTPUT" --max-budget 5 --dry-run
python -u scripts/run_upstream_pal.py --method tailor_upstream_div --architecture rgb --output "$RGB_OUTPUT" --max-budget 5 --device cuda 2>&1 | tee pal43_upstream_rgb_5pct.log
python -u scripts/run_upstream_pal.py --method tailor_upstream_div --architecture morphology --output "$MORPH_OUTPUT" --max-budget 5 --device cuda 2>&1 | tee pal43_upstream_morph_5pct.log
```

Once smoke runs pass, change `--max-budget 5` to `--max-budget 40` in each command. The runner continues from existing shared 2% warmups. The new method folder is `single_5pct/tailor_upstream_div/seed_42`, etc. Previously adapted `tailor_div` and `tailor_random_meta` remain separate; the previous random-meta is not a matched control for the original portfolio. `run_pal43_tailor.py` now defaults to the upstream method; explicitly select `--method tailor_div` only to continue an adaptation.

## Original UHerding and TypiClust

The original UHerding uses CUDA:0 and repeatedly operates on dense matrices. Original runtime and memory may be very different from the optimized local selector. Its selector is called unchanged and uses adaptive radius by default, temperature 1, RBF, the original candidate-size rule and original permutation. It receives no true labels. Test on the training machine:

```
python tests/test_upstream_geometry_gpu.py --method uherding
python -u scripts/run_upstream_pal.py --method uherding_upstream_margin --architecture morphology --output "$MORPH_OUTPUT" --max-budget 5 --device cuda 2>&1 | tee pal41_upstream_morph_5pct.log
```

TypiClust needs GPU-enabled FAISS, not `faiss-cpu`. Use an environment compatible with the existing PyTorch/CUDA version, do not indiscriminately reinstall all upstream requirements. Check:

```
python -c 'import faiss; print(faiss.__version__, faiss.get_num_gpus()); assert hasattr(faiss,"index_cpu_to_all_gpus") and faiss.get_num_gpus()>0'
python tests/test_upstream_geometry_gpu.py --method typiclust
python -u scripts/run_upstream_pal.py --method typiclust_upstream_classifier --architecture morphology --output "$MORPH_OUTPUT" --max-budget 5 --device cuda 2>&1 | tee pal42_upstream_morph_5pct.log
```

The original TypiClust has a fixed maximum of 500 clusters and its selector does not guard against exhausted clusters or gaps in cluster IDs. The previous RGB log had 498/500 clusters at 5%, and the batch size exceeds 500. The original may fail on GrainSet's schedule. We deliberately do **not** replace this logic, silently use sklearn/CPU kNN, or shrink/alter the acquisition budget. Capture the exception and treat the strict run as failed. A separately labeled compatibility patch or a matched smaller-batch schedule can be studied if this occurs. Do not count a failed run as a complete baseline. Optional raw morphology method `typiclust_upstream_morphology` uses original L2 normalization, so it is not numerically identical to the old raw-morphology adaptation.

For RGB repeat with `--architecture rgb --output "$RGB_OUTPUT"`. For raw morphology use `--method typiclust_upstream_morphology --architecture morphology --output "$MORPH_OUTPUT"`. Keep fixed configs per trajectory.

## SSAL blocker

No `ssal.py` in the supplied author repository. README explicitly says the acquisition source is not released and lists the authors' contact emails. Do not reconstruct and claim original SSAL. Obtain that file before an author-code benchmark.

## Test evidence / limitations

- Uploaded source hashes passed for the three selectors. No .git metadata in uploaded archive.
- Actual upstream TAILOR core ran two synthetic rounds twice, validating selected IDs, deterministic round seeds, signed reward, exact statistics and corrupted-state rejection. W&B and unused SMI imports were stubbed only in isolated test execution due missing libraries here; the production worker has no stubs/fallback.
- Existing AL core: 6/6 pass. A full CPU torchvision ResNet50 synthetic pipeline reached RGB 10% and morphology 5%; the tool timeout interrupted the morphology 10% test after selection. A full two-architecture lightweight classifier integration test passed through 10%, including resume and corruption checks. This is not a full GPU training certification.
- Original UHerding/TypiClust CUDA/FAISS runtime not executed here; the supplied GPU smoke test runs the actual selector. No new GrainSet metrics have been measured in this environment.
- The uploaded ZIP lacked `src/al/typiclust.py`, its runner and test. These are restored from the prior PAL42 patch as legacy adaptation files, not author source.
