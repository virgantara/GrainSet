#!/usr/bin/env bash
# Run from any directory; stops on failed command even if tee succeeds.
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" WANDB_MODE=disabled
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
unset OUTPUT
through=B; pilot=yes; dry=no
while (($#)); do
  case "$1" in
    --through) through="$2";shift 2;;
    --skip-pilot) pilot=no;shift;;
    --dry-run) dry=yes;shift;;
    *) echo "Usage: bash scripts/run_pal51_serial.sh [--through A|B|C] [--skip-pilot] [--dry-run]" >&2;exit 2;;
  esac
done
case "$through" in A) groups=(A);; B) groups=(A B);; C) groups=(A B C);; *) exit 2;; esac
mkdir -p logs/pal51
for group in "${groups[@]}";do
  python -u scripts/run_pal51.py --groups "$group" --max-budget 40 --dry-run 2>&1 | tee "logs/pal51/${group}_preflight.log"
done
[[ "$dry" == yes ]] && exit 0
if [[ "$pilot" == yes ]]; then
  /usr/bin/time -v python -u scripts/run_pal51.py --groups "${groups[@]}" --seeds 51 --max-budget 10 2>&1 | tee logs/pal51/pilot_seed51_10pct.log
fi
for group in "${groups[@]}"; do
  /usr/bin/time -v python -u scripts/run_pal51.py --groups "$group" --seeds 51 52 53 --max-budget 40 2>&1 | tee "logs/pal51/${group}_full.log"
  python scripts/report_pal51.py 2>&1 | tee "logs/pal51/${group}_report.log"
done
echo "[DONE] Development only. Review reports before freezing a PAL52 candidate."
