#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ $# == 2 && "$1" =~ ^[1-4]$ && "$2" =~ ^[0-7]$ ]]
out="$PWD/outputs/flow_router"
export TMPDIR="$PWD/.cache/flow_router/tmp" XDG_CACHE_HOME="$PWD/.cache/flow_router"
export UV_CACHE_DIR="$XDG_CACHE_HOME/uv" PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export HF_HOME="$XDG_CACHE_HOME/huggingface" TORCH_HOME="$XDG_CACHE_HOME/torch"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib" NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
export CELLPOSE_LOCAL_MODELS_PATH="$XDG_CACHE_HOME/cellpose"
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$2"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PWD/outputs/runtime/pydeps${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$out/logs" "$out/folds" "$TMPDIR" "$MPLCONFIGDIR"
exec 8>"$TMPDIR/gpu-$CUDA_VISIBLE_DEVICES.lock"
flock -n -E 75 8
exec 9>"$TMPDIR/fold-$1.lock"
flock -n -E 75 9
"${BENCHMARK_PYTHON:-python3}" -u \
    benchmarks/flow_router_ablation/run_fold.py --fold "$1" >> "$out/logs/fold-$1.log" 2>&1
