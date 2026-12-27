#!/usr/bin/env bash
# PAL59 / PASS-AL. Usage: bash scripts/run_pal59_serial.sh {check|pilot|test|report} [run_pal59.py options]
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
action="${1:-}"; [[ $# -gt 0 ]] && shift
check() { python -m unittest discover -s tests -p test_pal59_offline.py; python scripts/run_pal59.py --dry-run "$@"; }
case "$action" in
  check)  check "$@" ;;
  pilot)  check "$@"; python scripts/run_pal59.py "$@"; python scripts/report_pal59.py ;;
  test)   python scripts/run_pal59.py --test-only "$@"; python scripts/report_pal59.py --split test ;;
  report) python scripts/report_pal59.py "$@" ;;
  *) echo "Usage: bash scripts/run_pal59_serial.sh {check|pilot|test|report} [options]" >&2; exit 2 ;;
esac
