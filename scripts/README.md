# Training & Evaluation Scripts

Standard shell entry points wrapping the `nestpose` CLI and four-fold `FlowRouter` pipeline. All scripts support `DRY_RUN=1` to preview exact commands before execution and `GPU_ID=<idx>` for explicit GPU isolation.

| Script | Purpose | Example |
| --- | --- | --- |
| `common.sh` | Shared Python resolution, threading, and offline cache defaults | Sourced automatically |
| `train_diatom.sh` | Full training pipeline (`prepare` → `train-base` → `train-nfr` / Containment Gate → optional `train-div`) | `GPU_ID=0 bash scripts/train_diatom.sh` |
| `train_flow_router.sh` | Train and summarize four-fold `FlowRouter` (`gate_only` default) | `GPU_ID=0 FOLDS="1 2 3 4" bash scripts/train_flow_router.sh` |
| `predict_and_eval.sh` | Run `nfr_containment` inference with phenotypes and native-grid evaluation | `GPU_ID=0 RUN_DIR=runs/diatom bash scripts/predict_and_eval.sh` |

## Preview commands without running

```bash
DRY_RUN=1 GPU_ID=0 bash scripts/train_diatom.sh
DRY_RUN=1 GPU_ID=0 bash scripts/train_flow_router.sh
DRY_RUN=1 GPU_ID=0 bash scripts/predict_and_eval.sh
```
