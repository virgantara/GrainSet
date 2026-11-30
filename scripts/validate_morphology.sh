#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec python src/validate_morphology.py --data-root "${DATA_ROOT:-datasets/rice}" --cache "${MORPH_CACHE:-feature_cache/rice/morphology_v1.npz}"
