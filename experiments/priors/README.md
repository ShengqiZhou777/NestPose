# Shape priors in NestPose

This is a development experiment. The package CLI and the production decoder do not import this directory. It compares nested cues, parent-relative geometry and shape conditioning for two separate tasks. The first task keeps the cell and child foreground fixed while changing the child partition. The second keeps all child IDs fixed and refines the outer cell contour within a three-pixel band. The two outputs were evaluated separately.

## Review proposed splits

Use one checked, idle CUDA device with BF16 support. Run from the NestPose root in the study environment. The following command reads an RGB image, two predicted instance masks and predicted parent IDs. It has no ground-truth argument. Use a new destination. The example IDs refer to field 40T-3-30 in the D4 prediction archive.

```bash
export PYTHONPATH="$PWD/src:$PWD/experiments/nested:$PWD/experiments/priors"
CUDA_VISIBLE_DEVICES="$GPU" python experiments/priors/suggest.py \
  --image "$IMAGE" --cell "$CELL" --child "$CHILD" \
  --study outputs/shape_priors --parents 134 166 243 --output "$NEW_OUTPUT"
```

The command proposes three separate child masks. Each has the same foreground as the original. The `adaptive.tif` output is the learned two-way partition. The `conditioned.tif` output uses a linear candidate score based on geometry, optics and morphology interactions. The `balanced.tif` output gives rare directions more weight. Its tendency to cut across the long-axis solution makes it useful as a second option. The user must decide whether to accept an edit. Keep the original if none is convincing. No masks are replaced in place.

The receipt identifies proposed child IDs and skipped parents. A high orientation score only ranks the cuts for one parent. It cannot establish how many organelles the cell contains. The requested cells must have one eligible predicted child. The example input is selected from prior development observations. It is not an independent accuracy test.

## Reproducing the experiment

Use the archive for inputs. Historical shell scripts and receipts retain their original paths. For new work set `PYTHONPATH` as above and select a single idle GPU. Use fresh destinations because some analysis tables are regenerated in place. The repository does not ship the image database, full119 caches or trained weights.

| Stage | Entry points | Purpose |
|---|---|---|
| Inputs | inputs.py, survey.py, replay.py | Intersect the manual split and archived quality roster, inspect alternative masks, recover the 29 training inputs from full119 cached fields |
| Local coordinates | geometry.py, prepare.py | Extract one PCA-aligned view per predicted parent, measure relative position and save training labels separately |
| Inner model | priors.yaml, network.py, fit_priors.py | Four input modes, four folds and final fits, three seeds, confidence calibration on training-side out-of-fold scores |
| Decisions | decisions.py, evaluate.py, compare.py | Keep, split or join child IDs under containment checks, then evaluate automatic and label-selected cases separately |
| Outer model | parent_probe.py, edges.yaml, edge_data.py, edge_model.py, edge_fit.py, edge_score.py | Test the same priors on native cell boundaries, preserving identities and limiting contour displacement |
| Direction ranking | direction.py, rank_features.py, rank_lines.py, rank_replay.py, suggest.py | Estimate possible coverage with alternative directions, fit scores on training fields, and replay the same automatic proposal sites |
| Checks | test_priors.py, test_geometry.py, verify_priors.py | Synthetic invariants and full-grid verification against the original library evaluator |

The pre-existing `experiments/nested` package supplies the roster, base-mask access, image loading and GPU checks. The shared `experiments/nested/full119.py` reader uses `outputs/archive/full119/` for frozen flow caches and selection records. Analysis requires pandas and Matplotlib in addition to the package dependencies. The experiment reads only manual development fields. The four-fold historical teachers had a different split history.

The training run fits 60 small inner models and 12 edge models. The full-training inner checkpoints have fold code 0. Rankers likewise use fold 0 for inference on validation data. Each fit with a positive fold code excludes that development fold. The full119 backbone itself was fitted on the 29 training fields and used the 8 validation fields during historical calibration. Therefore the downstream development scores cannot establish external generalization.

Run `python -m pytest -q experiments/priors` in the above environment to check geometry and containment. Enable the CUDA-specific test explicitly with `NESTPOSE_GPU_TEST=1` on a checked, single visible card. The previous result directory and pre-existing configuration changes are not part of this experiment's edits.
