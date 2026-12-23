#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=online; action=full; max=40; pilot=no
while (($#)); do
 case "$1" in
 --wandb-mode) mode="$2";shift 2;;
 --max-budget) max="$2";shift 2;;
 --pilot) pilot=yes;shift;;
 --skip-pilot) pilot=no;shift;;
 --pilot-only) action=pilot;shift;;
 --dry-run) action=dry;shift;;
 --preflight|--preflight-only) action=preflight;shift;;
 *) echo "Unknown argument: $1" >&2;exit 2;;
 esac
done
case "$max" in 10|20|30|40) ;; *) echo "Invalid maximum budget" >&2;exit 2;; esac
python -m unittest discover -s tests -p test_pal56_offline.py -v
cmd=(python -u scripts/run_pal56.py --wandb-mode "$mode")
"${cmd[@]}" --dry-run --max-budget "$max"
[[ "$action" == dry ]] && exit 0
"${cmd[@]}" --preflight --seeds 45
[[ "$action" == preflight ]] && exit 0
if [[ "$pilot" == yes || "$action" == pilot ]];then
 /usr/bin/time -v "${cmd[@]}" --seeds 45 --max-budget 10
 "${cmd[@]}" --seeds 45 --max-budget 10 --audit
 python scripts/report_pal56.py
 if [[ "$action" == pilot ]];then python scripts/collect_pal56.py;exit 0;fi
fi
/usr/bin/time -v "${cmd[@]}" --max-budget "$max"
"${cmd[@]}" --audit --max-budget "$max"
python scripts/report_pal56.py
python scripts/collect_pal56.py
