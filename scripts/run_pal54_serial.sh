#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=online; pilot=no; action=full; test=no; max=40
while (($#)); do
 case "$1" in
 --wandb-mode) mode="$2"; shift 2;;
 --pilot) pilot=yes; shift;;
 --skip-pilot) pilot=no; shift;;
 --dry-run) action=dry; shift;;
 --preflight|--preflight-only) action=preflight; shift;;
 --use-pal52-test|--use-pal53-test) test=yes; shift;;
 --max-budget) max="$2"; shift 2;;
 *) echo "Unknown argument $1" >&2; exit 2;;
 esac
done
case "$max" in 10|20|30|40) ;; *) echo "Invalid budget" >&2;exit 2;; esac
if [[ "$test" == yes && "$max" != 40 ]];then echo "Test requires full 40%" >&2;exit 2;fi
python -m unittest discover -s tests -p test_pal54_offline.py -v
cmd=(python -u scripts/run_pal54.py --wandb-mode "$mode")
"${cmd[@]}" --max-budget "$max" --dry-run
[[ "$action" == dry ]] && exit 0
"${cmd[@]}" --max-budget "$max" --preflight
[[ "$action" == preflight ]] && exit 0
if [[ "$pilot" == yes ]];then /usr/bin/time -v "${cmd[@]}" --seeds 45 --max-budget 10;fi
/usr/bin/time -v "${cmd[@]}" --max-budget "$max"
"${cmd[@]}" --audit
python scripts/report_pal54.py --split val
if [[ "$test" == yes ]];then
 /usr/bin/time -v python -u scripts/evaluate_pal54.py --acknowledge-reused-pal50-test
 python scripts/report_pal54.py --split test
fi
python scripts/collect_pal54.py
