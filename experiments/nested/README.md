# Child split proposals for review

Automatic selection produced too many false splits on eight manual validation fields. The standard NestPose decoder never invokes this experiment. The useful standalone operation is a **proposal for a selected cell**. A person still needs to check the result.

## Generate a proposal

Start from the repository root with NestPose dependencies installed. Use one checked, free CUDA GPU with BF16 support. Supply an RGB field and aligned, nonnegative integer cell and chloroplast masks in the same work grid. Use predicted parent IDs. A fit folder must contain the experiment recipe and the three final partition checkpoints with their JSON receipts. These weights are local experiment outputs.

```bash
PYTHONPATH=src CUDA_VISIBLE_DEVICES="$GPU" python experiments/nested/propose.py \
  --image "$IMAGE" --cell "$CELL_MASK" --child "$CHILD_MASK" \
  --fit outputs/archive/nested_review/fit_v1 --parents 188 195 --output "$NEW_DIRECTORY"
```

The example IDs belong to the archived Cross-Scale + D4 prediction for field `40T-3-9`. Use IDs from your own prediction for other images. The command creates a new directory with `axis.tif`, `partition.tif` and `proposals.json`. Both TIFFs contain the entire child mask, with one additional ID per accepted split. The receipt maps each edit to its parent and original child. No automatic classification or ground truth is required. Input masks are left intact. An empty or implausibly small partition is rejected.

## What the experiment changes

- The optional classifier uses a PCA-aligned 64 × 192 RGB crop, parent mask, distance transform and log area. Its target is the presence of multiple assigned children. A separate control reuses the CanonDiv pooling and classifier on frozen DINOv3 ViT-B features. Neither model estimates biological division.
- The independent partition network sees the same six channels plus local coordinates. On mothers with two annotated children it minimizes the smaller per-example BCE over both possible child label orders, ignoring pixels outside those children. Three seed predictions are sign-aligned before averaging.
- Proposals conserve both foreground masks. Each eligible parent has exactly one predicted child, with at least 80% of the child inside. The new piece must be at least 50 pixels and at least 15% of the child's area. The original child retains any exterior pixels and a majority of its remaining area inside the same parent. The operator cannot recover missing foreground or fix an incorrect parent.
- The network factory and the two registered models are in `src/nestpose/splitting.py`. The edit rules are in `src/nestpose/child_edits.py`. The experiment uses `configs/child_split.yaml`. Existing checkpoint formats, decoder locks and prediction modes are unchanged.

## Reproduction on the research checkout

The comparison needs the local manual-v1 manifest, the historical exclusion roster in `outputs/archive/audit`, the archived four folds and predictions under `outputs/clean_benchmark`, and the original labels. Set `NESTPOSE_MANUAL_MANIFEST` if the master dataset resides elsewhere. The archive contains paths for the original workspace. Transfer verification additionally requires the archived full119 flow caches, refiner weights and decoder locks. Only the frozen-encoder comparison needs timm, safetensors and a local DINOv3-B checkpoint matching the recorded digest. The package has no new mandatory dependency.

Use a fresh run directory for fitting. On the original machine, the process-local environment, GPU checks and exact invocations are in `outputs/archive/nested_review/env.sh`, `gpu.sh` and `launch/`. Check the physical device immediately before each launch. Those launch records refer to the original directory layout. This example reuses the 29-field training crops with fresh output paths and an idle GPU.

```bash
export PYTHONPATH="$PWD/src:$PWD/experiments/nested"
export CUDA_VISIBLE_DEVICES="${GPU:?choose an idle GPU}"
python experiments/nested/fit.py "$NEW_FIT"
python experiments/nested/apply.py val d4 \
  --fit "$NEW_FIT" --dest "$NEW_VAL"
python experiments/nested/score.py "$NEW_VAL"
```

For a fresh study, `fields.py` intersects the archived field roster with the manual training and validation splits. Run `diagnose.py` and `crops.py` before fitting. The latter refuses to replace an existing cache. Fold 0 fits all 29 training fields. Folds 1–4 exclude the corresponding development fields. The classifier cutoffs come from training-side cross-fitted scores. `frozen_gate.py` reuses the partition weights from `fit_v1`. The transfer reader in `full119.py` loads the archived scale recipes and signed decoder locks. It verifies the base digests against the stored flow-cache records. `oracle.py` deliberately reads labels to supply eligible cell identities. Its results describe conditional split quality only.

The CUDA-specific unit test is opt-in through `NESTPOSE_GPU_TEST=1` on an explicitly selected free device. The remaining package tests retain their normal defaults.
