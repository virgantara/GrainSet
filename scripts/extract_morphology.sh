#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec python src/extract_morphology.py --data-root "${DATA_ROOT:-datasets/rice}" --output "${MORPH_CACHE:-feature_cache/rice/morphology_v1.npz}" "$@"
