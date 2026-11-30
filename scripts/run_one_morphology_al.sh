#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if (( $# < 2 || $# > 3 )); then
  echo "Usage: $0 METHOD TARGET_PCT [PREVIOUS_PCT]" >&2; exit 2
fi
: "${BASELINE_REFERENCE:?Set BASELINE_REFERENCE to your ResNet50 run directory or ZIP}"
METHOD="$1"; TARGET="$2"; PREVIOUS="${3:-}"
if [[ "$TARGET" != 2 && -z "$PREVIOUS" ]]; then
  echo 'For progressive PAL, specify the previous budget (2, 5, 10, 20, 30, 40).' >&2; exit 2
fi
ARGS=(--data-root "${DATA_ROOT:-datasets/rice}" --output "${OUTPUT:-runs/morphology_active_learning}"
  --morphology-cache "${MORPH_CACHE:-feature_cache/rice/morphology_v1.npz}"
  --baseline-reference "$BASELINE_REFERENCE" --single-pct "$TARGET" --method "$METHOD" --seed "${SEED:-42}"
  --epochs "${EPOCHS:-50}" --patience "${PATIENCE:-10}" --batch-size "${BATCH_SIZE:-32}"
  --workers "${WORKERS:-0}" --backend timm --pretrained)
[[ -z "$PREVIOUS" ]] || ARGS+=(--continue-from-pct "$PREVIOUS")
[[ "${REPLAY_SELECTION:-0}" != 1 ]] || ARGS+=(--replay-selection)
[[ "${EVAL_TEST:-0}" != 1 ]] || ARGS+=(--single-eval-test)
exec python src/train_al.py "${ARGS[@]}"
