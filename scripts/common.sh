#!/usr/bin/env bash
# Shared environment and helper utilities for NestPose training/evaluation scripts.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export REPO_ROOT

# Interpreter resolution (override via NESTPOSE_PYTHON if needed)
if [[ -z "${NESTPOSE_PYTHON:-}" ]]; then
  if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
    NESTPOSE_PYTHON="$REPO_ROOT/.venv/bin/python"
  elif [[ -x "/mnt/ssd0/sqzhou/envs/nestpose-s8-sota/bin/python" ]]; then
    NESTPOSE_PYTHON="/mnt/ssd0/sqzhou/envs/nestpose-s8-sota/bin/python"
  else
    NESTPOSE_PYTHON="$(command -v python3)"
  fi
fi
export NESTPOSE_PYTHON
export PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}"

# Reproducible threading and offline HuggingFace defaults
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export PYTHONDONTWRITEBYTECODE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

if [[ -n "${GPU_ID:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="$GPU_ID"
fi

DEVICE="${DEVICE:-cuda:0}"
DRY_RUN="${DRY_RUN:-0}"

run_cmd() {
  echo "[nestpose] $*"
  if [[ "$DRY_RUN" != "1" ]]; then
    "$@"
  fi
}

nestpose_cli() {
  run_cmd "$NESTPOSE_PYTHON" -m nestpose.cli "$@"
}
