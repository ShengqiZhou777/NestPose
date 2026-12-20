# External cell instance segmentation benchmark

The benchmark uses the four frozen JSON files in `outputs/clean_benchmark/folds/`. Training uses only fold-train RGB and cell masks. Selection evaluates each checkpoint on the six fold-val fields and maximizes mean field PQ + 0.5 AP75 + 0.25 AP90. A second fold-val pass selects the decoder settings for the chosen checkpoint. Prediction uses the locked settings and reads only fold-test RGB. The evaluator reads fold-test cell masks after the predictions have been written.

## Upstream initialization

- Omnipose 1.1.4 starts from official `bact_phase_omni` weights. It uses grayscale plus an empty second channel, quarter-scale inputs in the published comparison, the upstream distance/flow target builder and loss, whole-field inference at the model grid, and the upstream Omnipose decoder. The adapter handles the v1.1.4 boundary BCE call with a logits criterion and passes an empty optional loss list. [Omnipose paper](https://doi.org/10.1038/s41592-022-01639-4) · [Official weights](https://github.com/kevinjohncutler/omnipose-models)
- InstanSeg 0.1.2 transfers the official `brightfield_nuclei` v0.1.1 RGB backbone and pixel classifier to whole-cell masks. The adapter restores the original U-Net in eager mode, checks its output against the export, and updates batch normalization during fitting. It uses quarter-scale RGB inputs, the upstream Lovász hinge and L1 seed-distance losses, and the upstream embedding decoder. [InstanSeg paper](https://doi.org/10.48550/arXiv.2408.15954) · [Official weights](https://github.com/instanseg/instanseg/releases/tag/instanseg_models_v0.1.1)

The initial Omnipose file SHA-256 is `a34cf4b379f207b5f450377833ed8d95927a45ddcd436aabcb7189f2ef25d07c`. The extracted InstanSeg `instanseg.pt` SHA-256 is `0c724da169d507d8dd2e206ad3675a0b1566824eee6e20ad9a0ba916311d9dd0`.

## Running from the NestPose root

Use separate Python environments for Omnipose and InstanSeg. Set `OMNIPOSE_PYTHON` and `INSTANSEG_PYTHON` to their interpreter paths. The local defaults are `../../envs/bench-omnipose/bin/python` and `../../envs/bench-instanseg/bin/python` relative to the repository root. Set `BENCHMARK_PYTHON` to a NestPose interpreter for scoring (default `python3`). The archived runs used Python 3.11 with PyTorch 2.14.0+cu130 on RTX 5090 GPUs. The extra packages are listed in `outputs/external_sota/{omnipose,instanseg}_environment.txt`.

The launcher sources `environment.sh` and keeps scratch files in `.cache/external_sota/`. The two initial checkpoints live in `outputs/external_sota/upstream/` at `bact_phase_omnitorch_0` and `instanseg/brightfield_nuclei/0.1.1/instanseg.pt`. It uses the explicit physical GPU ID, checks free memory with Torch immediately before launch, and writes the fold log under `outputs/external_sota/logs/`. The example uses GPU 6. Use an idle GPU on the current host.

```bash
benchmarks/external_sota/run_fold.sh omnipose smoke 1 6
benchmarks/external_sota/run_fold.sh instanseg smoke 1 6

for method in omnipose instanseg; do
  for fold in 1 2 3 4; do
    benchmarks/external_sota/run_fold.sh "$method" fit "$fold" 6 || exit
  done
done

for method in omnipose instanseg; do
  for fold in 1 2 3 4; do
    benchmarks/external_sota/run_fold.sh "$method" predict "$fold" 6 || exit
  done
done

source benchmarks/external_sota/environment.sh
CUDA_VISIBLE_DEVICES= "$BENCHMARK_PYTHON" benchmarks/external_sota/evaluate_sota_table.py
```

Best fold weights and validation metrics are stored under `outputs/external_sota/weights/`. Predicted labels are restored with nearest-neighbor sampling to 1824 × 2720 and saved as uint16 PNGs. The evaluator verifies fold rosters, prediction and checkpoint digests, native PNG format, and archived per-field metrics before writing `BENCHMARKS.md`, `summary_43oof.json`, and `summary_43oof.csv`.

## Reading the released table

The evaluator checks the two historical Full router arms in `outputs/flow_router/historical_full/` and recomputes their scores from 86 saved masks. It shares [the cell scorer](../cell_metrics.py) with the mechanism benchmark. All nine rows retain their original numerical results. The two Full rows use fold-selected coarse refiners and include residuals. The [matched experiment](../../docs/BENCHMARKS.md) reports Gate-Only separately.

The historical Full views are exported as `flow_router_single` and `flow_router_d4`. The reader maps the original summary and per-field keys in memory. The archived JSON files keep their original bytes.

## Omnipose input scale

[One adapter](omnipose_benchmark.py) handles both resolutions. It normalizes native grayscale before resizing, supplies a zero second channel, and restores labels to the native grid with nearest-exact sampling. Pass the same scale to smoke, fit and predict. Omitting `--scale` selects the published quarter-scale setting.

| Flag | Model grid (height × width) | Directory name for weights, smoke and predictions |
|---|---|---|
| `--scale 0.25` | 456 × 680 | `omnipose` |
| `--scale 0.5` | 912 × 1360 | `omnipose_halfscale` |

For the Fold 1 scale comparison, first complete the quarter-scale fit. Run the half-scale smoke check once in a fresh workspace. Set `GPU_ID` to an idle physical device.

```bash
benchmarks/external_sota/run_fold.sh omnipose smoke 1 "$GPU_ID" --scale 0.5
benchmarks/external_sota/run_fold.sh omnipose fit 1 "$GPU_ID" \
  --scale 0.5 --val-only --compare-quarter
```

`fit --val-only` fits on training fields or reuses a completed pilot. It validates the selection and replays the six validation fields without loading test images or masks. The pilot directory is `outputs/external_sota/pilots/omnipose-corrected-{quarter,half}scale-fold-N/`. The input hook checks the padded network input for intensity changes, displacement and nonzero auxiliary pixels.

`--compare-quarter` requires `fit --scale 0.5 --val-only`. It checks the reference split, initial weights, training settings and checkpoint digests, then compares both validation scores and split/merge counts at 10% mutual support. Fold 1 retains the original `outputs/external_sota/omnipose_halfscale_pilot.json` receipt path. Other folds write `comparison.json` in the pilot directory. Without comparison the report is `validation.json`. Pilot outputs stay separate from the four-fold table.
