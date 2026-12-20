# Source from the NestPose repository root.
external_sota_root="$PWD/outputs/external_sota"
export XDG_CACHE_HOME="$PWD/.cache/external_sota"
export TMPDIR="$XDG_CACHE_HOME/tmp"
export UV_CACHE_DIR="$XDG_CACHE_HOME/uv" PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export HF_HOME="$XDG_CACHE_HOME/huggingface" TORCH_HOME="$XDG_CACHE_HOME/torch"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib" NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
export INSTANSEG_BIOIMAGEIO_PATH="$external_sota_root/upstream/instanseg"
export CELLPOSE_LOCAL_MODELS_PATH="$XDG_CACHE_HOME/cellpose"
export PYTHONPYCACHEPREFIX="$XDG_CACHE_HOME/pycache" PYTHONDONTWRITEBYTECODE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$external_sota_root/logs"
export BENCHMARK_PYTHON="${BENCHMARK_PYTHON:-python3}"
