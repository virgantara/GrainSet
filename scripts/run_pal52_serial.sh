#!/usr/bin/env bash
# One GPU at a time. Log every command, stop on any nonzero exit.
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
PYTHON="${PYTHON:-python}"
mode=(--cohort pal50 --reuse-pal50)
wandb_mode="${PAL52_WANDB_MODE:-offline}"
wandb_project="${WANDB_PROJECT:-GrainSet-PAL52}"
pilot=no; dry=no; evaluate=no; eval_args=(); audit=(); test_choice=none; attest=no
usage() { cat <<'EOF'
bash scripts/run_pal52_serial.sh [--reuse-pal50|--rerun-pal50-seeds|--fresh-seeds]
  [--pilot|--skip-pilot] [--dry-run] [--deep-reuse-audit]
  [--wandb-mode disabled|offline|online] [--wandb-project PROJECT]
  [--use-pal50-test | --fresh-test-manifest FILE --attest-group-independent]
  [--allow-incomplete-typiclust]
Default: audited PAL50 reuse (45–49), no pilot, validation only, W&B offline.
EOF
}
while (($#)); do
  case "$1" in
    --reuse-pal50) mode=(--cohort pal50 --reuse-pal50);shift;;
    --rerun-pal50-seeds) mode=(--cohort pal50);shift;;
    --fresh-seeds) mode=(--cohort fresh);shift;;
    --pilot) pilot=yes;shift;;
    --skip-pilot) pilot=no;shift;;
    --dry-run) dry=yes;shift;;
    --deep-reuse-audit) audit=(--deep-reuse-audit);shift;;
    --wandb-mode) wandb_mode="$2";shift 2;;
    --wandb-project) wandb_project="$2";shift 2;;
    --use-pal50-test) [[ "$test_choice" == none ]] || { echo "Select only one test split" >&2;exit 2; };test_choice=old;evaluate=yes;eval_args+=(--acknowledge-reused-pal50-test);shift;;
    --fresh-test-manifest) [[ "$test_choice" == none ]] || { echo "Select only one test split" >&2;exit 2; };test_choice=fresh;evaluate=yes;eval_args+=(--fresh-test-manifest "$2");shift 2;;
    --attest-group-independent) attest=yes;eval_args+=("$1");shift;;
    --allow-incomplete-typiclust) eval_args+=("$1");shift;;
    -h|--help) usage;exit 0;;
    *) usage >&2;exit 2;;
  esac
done
[[ "$test_choice" != fresh || "$attest" == yes ]] || { echo "Fresh test requires --attest-group-independent" >&2;exit 2; }
[[ "$wandb_mode" =~ ^(disabled|offline|online)$ ]] || { echo "Invalid W&B mode" >&2;exit 2; }
if [[ "${mode[1]}" == fresh ]]; then first_seed=61; logdir=logs/pal52_fresh
elif [[ "${#mode[@]}" == 3 ]]; then first_seed=45;logdir=logs/pal52_reuse
else first_seed=45;logdir=logs/pal52;fi
mkdir -p "$logdir"
stamp=$(date +%Y%m%d_%H%M%S)
wb=(--wandb-mode "$wandb_mode" --wandb-project "$wandb_project")
"$PYTHON" -u scripts/run_pal52.py "${mode[@]}" "${audit[@]}" --group all --max-budget 40 --dry-run 2>&1 | tee "$logdir/${stamp}_preflight.log"
[[ "$dry" == yes ]] && exit 0
if [[ "$pilot" == yes ]]; then
  /usr/bin/time -v "$PYTHON" -u scripts/run_pal52.py "${mode[@]}" "${audit[@]}" "${wb[@]}" --group all --seeds "$first_seed" --max-budget 10 2>&1 | tee "$logdir/${stamp}_pilot.log"
fi
/usr/bin/time -v "$PYTHON" -u scripts/run_pal52.py "${mode[@]}" "${audit[@]}" "${wb[@]}" --group all --max-budget 40 2>&1 | tee "$logdir/${stamp}_full.log"
"$PYTHON" scripts/report_pal52.py "${mode[@]}" --split val "${wb[@]}" 2>&1 | tee "$logdir/${stamp}_val_report.log"
if [[ "$evaluate" == yes ]]; then
  /usr/bin/time -v "$PYTHON" -u scripts/evaluate_pal52.py "${mode[@]}" "${eval_args[@]}" 2>&1 | tee "$logdir/${stamp}_test.log"
  "$PYTHON" scripts/report_pal52.py "${mode[@]}" --split test "${wb[@]}" 2>&1 | tee "$logdir/${stamp}_test_report.log"
fi
"$PYTHON" scripts/collect_pal52.py "${mode[@]}" 2>&1 | tee "$logdir/${stamp}_collect.log"
echo "[DONE] PAL52. Inspect completion, paired reports, test evaluation status, and ZIP."
