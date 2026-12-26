#!/usr/bin/env bash
# PAL58 v2. Usage: bash scripts/run_pal58v2_serial.sh {check|pilot|full|test|report} [extra run_pal58v2.py options]
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
action="${1:-}"; [[ $# -gt 0 ]] && shift
name=pal58v2; args=("$@")
for ((i=0; i<${#args[@]}; i++)); do
  case "${args[i]}" in
    --run-name) name="${args[i+1]:-}" ;;
    --run-name=*) name="${args[i]#*=}" ;;
  esac
done
report() { python scripts/report_pal58.py --run-name "$name"; }
check() { python -m unittest discover -s tests -p test_pal58v2_offline.py; python scripts/run_pal58v2.py --dry-run "$@"; }
case "$action" in
  check)  check "$@" ;;
  pilot)  check --max-budget 10 "$@"; python scripts/run_pal58v2.py --max-budget 10 "$@"; report ;;
  full)   check "$@"; python scripts/run_pal58v2.py "$@"; report ;;
  test)   python scripts/run_pal58v2.py --test-only "$@"; report ;;
  report) report ;;
  *) echo "Usage: bash scripts/run_pal58v2_serial.sh {check|pilot|full|test|report} [options]" >&2; exit 2 ;;
esac
