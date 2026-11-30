#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# Main comparison is 5–40% (baseline entropy 50% skips 40%).
bash scripts/run_one_morphology_al.sh random 2
for method in random entropy least_confidence margin hybrid; do
  previous=2
  for budget in 5 10 20 30 40; do
    bash scripts/run_one_morphology_al.sh "$method" "$budget" "$previous"
    previous="$budget"
  done
done
