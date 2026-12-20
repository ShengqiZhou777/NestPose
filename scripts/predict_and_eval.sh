#!/usr/bin/env bash
# Run NestPose inference (with Pre-Euler Containment Gate) and native-grid evaluation.
#
# Usage:
#   GPU_ID=0 RUN_DIR=runs/diatom bash scripts/predict_and_eval.sh
#   DRY_RUN=1 RUN_DIR=runs/diatom bash scripts/predict_and_eval.sh

set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

CONFIG="${CONFIG:-$REPO_ROOT/configs/diatom_hier.yaml}"
RUN_DIR="${RUN_DIR:-$REPO_ROOT/runs/diatom}"
MANIFEST="${MANIFEST:-$RUN_DIR/diatom.manifest.json}"
SPLIT="${SPLIT:-test}"
BASE_DIR="${BASE_DIR:-$RUN_DIR/base}"
DECODER_DIR="${DECODER_DIR:-$RUN_DIR/nfr}"
REF_DECODER_DIR="${REF_DECODER_DIR:-$RUN_DIR/weighted_fusion}"
MODE="${MODE:-nfr_containment}"
PRED_DIR="${PRED_DIR:-$RUN_DIR/pred_${MODE}}"
REF_PRED_DIR="${REF_PRED_DIR:-$RUN_DIR/pred_weighted_fusion}"
EVAL_DIR="${EVAL_DIR:-$RUN_DIR/evaluation}"
FORMAT="${FORMAT:-tif}"

# 1. Predict target split with phenotypes
nestpose_cli predict \
  --manifest "$MANIFEST" \
  --split "$SPLIT" \
  --config "$CONFIG" \
  --device "$DEVICE" \
  --base "$BASE_DIR" \
  --decoder "$DECODER_DIR" \
  --mode "$MODE" \
  --format "$FORMAT" \
  --phenotypes \
  --output "$PRED_DIR"

# 2. Evaluate predictions (optionally paired against weighted_fusion reference)
EVAL_ARGS=(
  evaluate
  --manifest "$MANIFEST"
  --split "$SPLIT"
  --predictions "$PRED_DIR"
  --output "$EVAL_DIR"
)

if [[ -d "$REF_PRED_DIR" ]]; then
  EVAL_ARGS+=(--reference "$REF_PRED_DIR")
elif [[ -d "$REF_DECODER_DIR" && "${RUN_REF:-0}" == "1" ]]; then
  nestpose_cli predict \
    --manifest "$MANIFEST" \
    --split "$SPLIT" \
    --config "$CONFIG" \
    --device "$DEVICE" \
    --base "$BASE_DIR" \
    --decoder "$REF_DECODER_DIR" \
    --mode weighted_fusion \
    --format "$FORMAT" \
    --output "$REF_PRED_DIR"
  EVAL_ARGS+=(--reference "$REF_PRED_DIR")
fi

nestpose_cli "${EVAL_ARGS[@]}"

echo "[nestpose] Prediction & evaluation complete -> $EVAL_DIR"
