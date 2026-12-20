#!/usr/bin/env bash
# End-to-end training script for NestPose (base backbones + Pre-Euler fusion / Containment Gate).
#
# Usage:
#   GPU_ID=0 bash scripts/train_diatom.sh
#   DRY_RUN=1 bash scripts/train_diatom.sh
#
# Overridable environment variables:
#   CONFIG           Path to YAML recipe (default: configs/diatom_hier.yaml)
#   DATA_ROOT        Dataset root with train/val/test splits (default: data/diatom)
#   METADATA         Optional metadata JSON (default: $DATA_ROOT/metadata.json)
#   RUN_DIR          Output run directory (default: runs/diatom)
#   MANIFEST         Existing manifest JSON (skips `prepare` if file exists)
#   CPDINO_CKPT      Local Cellpose CPDINO checkpoint (default: outputs/checkpoints/cpdino)
#   CPSAM_CKPT       Local Cellpose-SAM v2 checkpoint (default: outputs/checkpoints/cpsam_v2)
#   NFR_MODE         Refiner mode: full | safe | gate_only (default: safe)
#   TRAIN_DIV        Set to 1 to also fit CanonDiv (requires DINOV3_WEIGHTS)
#   DINOV3_WEIGHTS   Local DINOv3 ViT-L checkpoint for CanonDiv
#   GPU_ID           Physical GPU index (exported as CUDA_VISIBLE_DEVICES)
#   DRY_RUN          Set to 1 to print commands without executing

set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

CONFIG="${CONFIG:-$REPO_ROOT/configs/diatom_hier.yaml}"
DATA_ROOT="${DATA_ROOT:-$REPO_ROOT/data/diatom}"
METADATA="${METADATA:-$DATA_ROOT/metadata.json}"
RUN_DIR="${RUN_DIR:-$REPO_ROOT/runs/diatom}"
MANIFEST="${MANIFEST:-$RUN_DIR/diatom.manifest.json}"
CPDINO_CKPT="${CPDINO_CKPT:-$REPO_ROOT/outputs/checkpoints/cpdino}"
CPSAM_CKPT="${CPSAM_CKPT:-$REPO_ROOT/outputs/checkpoints/cpsam_v2}"
NFR_MODE="${NFR_MODE:-safe}"
TRAIN_DIV="${TRAIN_DIV:-0}"

BASE_DIR="$RUN_DIR/base"
FLOW_CACHE="$RUN_DIR/flows"
NFR_DIR="$RUN_DIR/nfr"
STATIC_DIR="$RUN_DIR/weighted_fusion"

mkdir -p "$RUN_DIR"

# 1. Prepare manifest (skip if user supplied an existing manifest)
if [[ ! -f "$MANIFEST" ]]; then
  PREP_ARGS=(prepare --layout paired --config "$CONFIG" --root "$DATA_ROOT" --output "$MANIFEST")
  if [[ -f "$METADATA" ]]; then
    PREP_ARGS+=(--metadata "$METADATA")
  fi
  nestpose_cli "${PREP_ARGS[@]}"
else
  echo "[nestpose] Reusing existing manifest: $MANIFEST"
fi

# 2. Fine-tune foundation backbones (CPDINO + Cellpose-SAM v2)
nestpose_cli train-base \
  --manifest "$MANIFEST" \
  --config "$CONFIG" \
  --device "$DEVICE" \
  --backbone cpdino \
  --initial "$CPDINO_CKPT" \
  --output "$BASE_DIR"

nestpose_cli train-base \
  --manifest "$MANIFEST" \
  --config "$CONFIG" \
  --device "$DEVICE" \
  --backbone cpsam_v2 \
  --initial "$CPSAM_CKPT" \
  --output "$BASE_DIR"

# 3. Train Pre-Euler fusion & calibrate Containment Gate on validation fields
nestpose_cli train-nfr \
  --manifest "$MANIFEST" \
  --config "$CONFIG" \
  --device "$DEVICE" \
  --base "$BASE_DIR" \
  --flow-cache "$FLOW_CACHE" \
  --mode "$NFR_MODE" \
  --output "$NFR_DIR"

# 4. Calibrate zero-parameter weighted_fusion reference decoder
nestpose_cli train-nfr \
  --manifest "$MANIFEST" \
  --config "$CONFIG" \
  --device "$DEVICE" \
  --flow-cache "$FLOW_CACHE" \
  --fusion weighted_fusion \
  --output "$STATIC_DIR"

# 5. Optional: train CanonDiv mother-level division head
if [[ "$TRAIN_DIV" == "1" ]]; then
  : "${DINOV3_WEIGHTS:?Set DINOV3_WEIGHTS when TRAIN_DIV=1}"
  nestpose_cli train-div \
    --manifest "$MANIFEST" \
    --config "$CONFIG" \
    --device "$DEVICE" \
    --encoder-weights "$DINOV3_WEIGHTS" \
    --output "$RUN_DIR/division"
fi

echo "[nestpose] Training pipeline complete -> $RUN_DIR"
