#!/usr/bin/env bash
# Train and evaluate Cross-Scale Flow Router (FlowRouter) across folds.
#
# Usage:
#   GPU_ID=0 FOLDS="1 2 3 4" bash scripts/train_flow_router.sh
#   GPU_ID=0 FOLDS="1" ARMS="gate_only" bash scripts/train_flow_router.sh
#   DRY_RUN=1 bash scripts/train_flow_router.sh

set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

GPU_ID="${GPU_ID:-0}"
FOLDS="${FOLDS:-1 2 3 4}"
RUN_SUMMARY="${RUN_SUMMARY:-1}"

RUNNER="$REPO_ROOT/benchmarks/flow_router_ablation/run_fold.sh"
SUMMARY_SCRIPT="$REPO_ROOT/benchmarks/flow_router_ablation/summarize_43oof.py"

for fold in $FOLDS; do
  run_cmd bash "$RUNNER" "$fold" "$GPU_ID"
done

if [[ "$RUN_SUMMARY" == "1" && "$FOLDS" == "1 2 3 4" ]]; then
  run_cmd "$NESTPOSE_PYTHON" -u "$SUMMARY_SCRIPT"
fi

echo "[nestpose] FlowRouter run complete for folds: $FOLDS"
