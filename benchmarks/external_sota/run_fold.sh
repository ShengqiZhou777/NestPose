#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

if (( $# < 4 )); then
    echo "Usage: $0 {omnipose|instanseg} {smoke|fit|predict} FOLD GPU [--scale 0.25|0.5] [--val-only] [--compare-quarter]" >&2
    exit 2
fi
method=$1
stage=$2
fold=$3
export CUDA_VISIBLE_DEVICES=$4
shift 4
run_name=$method
scale=
options=()
while (( $# )); do
    case "$method:$1" in
        omnipose:--scale)
            [[ -z "$scale" ]] || { echo "Specify --scale once" >&2; exit 2; }
            [[ ${2:-} == 0.25 || ${2:-} == 0.5 ]] || { echo "Invalid scale" >&2; exit 2; }
            scale=$2
            if [[ $scale == 0.5 ]]; then run_name=omnipose_halfscale; fi
            options+=("$1" "$2")
            shift 2 ;;
        omnipose:--val-only|omnipose:--compare-quarter)
            options+=("$1")
            shift ;;
        *) echo "Unknown $method option $1" >&2; exit 2 ;;
    esac
done

source benchmarks/external_sota/environment.sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

case "$method" in
    omnipose)
        weights="$external_sota_root/upstream/bact_phase_omnitorch_0"
        bench_python="${OMNIPOSE_PYTHON:-$PWD/../../envs/bench-omnipose/bin/python}" ;;
    instanseg)
        weights="$INSTANSEG_BIOIMAGEIO_PATH/brightfield_nuclei/0.1.1/instanseg.pt"
        bench_python="${INSTANSEG_PYTHON:-$PWD/../../envs/bench-instanseg/bin/python}" ;;
    *) echo "Unknown method $method" >&2; exit 2 ;;
esac

case "$stage" in
    smoke|fit|predict) ;;
    *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac

[[ "$fold" =~ ^[1-4]$ && "$CUDA_VISIBLE_DEVICES" =~ ^[0-9]+$ ]]
log="$external_sota_root/logs/$run_name-$stage-fold-$fold.log"
if [[ "$stage" != smoke ]]; then
    test -f "$external_sota_root/smoke/$run_name/fold-1/selection.json"
fi

exec 7>"$TMPDIR/$run_name-$stage-fold-$fold.lock"
flock -n -E 75 7
exec 8>"$TMPDIR/gpu-$CUDA_VISIBLE_DEVICES.lock"
flock -n -E 75 8
"$bench_python" - <<'PY' >> "$log" 2>&1
import torch

free, total = torch.cuda.mem_get_info(0)
print(f"Pre-launch free memory {free / 2**30:.2f} / {total / 2**30:.2f} GiB", flush=True)
if free <= 14 * 2**30 or total - free > 2 * 2**30:
    print("GPU admission failed: at least 14 GiB free and no active training allocation required", flush=True)
    raise SystemExit(75)
PY
"$bench_python" -u "benchmarks/external_sota/${method}_benchmark.py" \
    "$stage" --fold "$fold" --weights "$weights" "${options[@]}" >> "$log" 2>&1
