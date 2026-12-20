# Single-view FlowRouter mechanism experiment

The [four-arm comparison](../../docs/BENCHMARKS.md) holds the native CPDINO and promoted NFR Full cell inputs fixed in every fold. The production [router](../../src/nestpose/flow_router.py) uses separate spatial gates for vectors and logits. Static keeps the initial blend. Residual-Only freezes both gates. Full enables both gates and residuals.

## Local artifacts

- `outputs/flow_router/folds/fold-{1..4}/gate_only_best.pt` contains the four selected production states. Each `validation_selection.json` records the bound checkpoint hash and the original training hashes. The original residual and Full ablation weights were retired after mask verification.
- Each fold's `results.json` binds its validation selection and four sets of uint16 `predictions/<arm>/*.cell.png`. All arms reuse a fixed set of chloroplast masks. The aggregate files are `outputs/flow_router/summary_43oof.json` and `MECHANISM_ABLATION.md`.
- `outputs/flow_router/historical_full/` contains the earlier Full single-view and D4 predictions, a representative original Fold 1 state and the separate `oof43_summary.json` and `oof43_report.md`. These source checkpoints used a different precision path and fold-selected NFR. The earlier Fold 1 file retains its original training format.

## Reproduce the checks

Run from the repository root. Set `BENCHMARK_PYTHON` to the NestPose interpreter (default `python3`). [Grid inference](grid_eval.py) and [cell scoring](../cell_metrics.py) are part of the benchmark source. The local study requires the frozen manifests, backbone definitions, training and validation cache, weights and predictions under `outputs/clean_benchmark/`, plus the images referenced by the manifests. The matching native and half-scale recipes are `outputs/runtime/configs/ds1.yaml` and `ds2.yaml`. Their digests are part of each fold receipt. The optional `outputs/runtime/pydeps/` overlay supplies Cellpose, fastremap, fill_voids and DINOv3.

```bash
source benchmarks/external_sota/environment.sh
export PYTHONPATH="$PWD/outputs/runtime/pydeps:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
CUDA_VISIBLE_DEVICES= "$BENCHMARK_PYTHON" benchmarks/flow_router_ablation/summarize_43oof.py
```

For the private regression test, use a Python environment with pytest and the benchmark dependencies. Set `GPU_ID` to an idle physical device. The test loads the selected Fold 1 checkpoint, saves and reloads it, regenerates both source fields for `40T-2-11`, and compares every decoded ID against the archived PNG. All temporary fields go to pytest's temporary directory.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${GPU_ID:?set an idle physical GPU ID}"
export NESTPOSE_REPLAY_FOLD1="$PWD/outputs/flow_router/folds/fold-1"
"$BENCHMARK_PYTHON" -m pytest -q tests/test_flow_router.py::test_fold1_archived_mask_parity
NESTPOSE_GPU_TEST=1 "$BENCHMARK_PYTHON" -m pytest -q tests/
```

## Training protocol

In a fresh workspace, `benchmarks/flow_router_ablation/run_fold.sh 1 "$GPU_ID"` launches one fold. Completed folds are protected against replacement. The runner checks single-device memory and locks the fold. It shares fields, crop draws, transforms, initialization, and validation checkpoints among the trainable arms. It writes the validation selection before extracting test fields. Temporary dense training arrays are disposable once scores and masks have been verified.
