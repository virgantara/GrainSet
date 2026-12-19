#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
reference=reuse; mode=online; pilot=no; action=full; evaltest=no; timeout=14400
while (($#)); do
 case "$1" in
 --reference) reference="$2"; shift 2;;
 --wandb-mode) mode="$2"; shift 2;;
 --pilot) pilot=yes; shift;;
 --skip-pilot) pilot=no; shift;;
 --dry-run) action=dry; shift;;
 --preflight-only|--preflight) action=preflight; shift;;
 --use-pal52-test) evaltest=yes; shift;;
 --selector-timeout) timeout="$2"; shift 2;;
 *) echo "Unknown argument $1"; exit 2;;
 esac
done
cmd=(python -u scripts/run_pal53.py --reference "$reference" --wandb-mode "$mode" --selector-timeout "$timeout")
if [[ "$action" == dry ]]; then "${cmd[@]}" --dry-run; exit; fi
"${cmd[@]}" --dry-run
"${cmd[@]}" --preflight
if [[ "$action" == preflight ]]; then exit; fi
if [[ "$pilot" == yes ]]; then
 seed=45; [[ "$reference" == fresh ]] && seed=61
 /usr/bin/time -v "${cmd[@]}" --seeds "$seed" --max-budget 10
fi
/usr/bin/time -v "${cmd[@]}" --max-budget 40
python scripts/report_pal53.py --reference "$reference" --split val
if [[ "$evaltest" == yes ]]; then
 python -u scripts/evaluate_pal53.py --reference "$reference" --acknowledge-reused-pal50-test
 python scripts/report_pal53.py --reference "$reference" --split test
fi
