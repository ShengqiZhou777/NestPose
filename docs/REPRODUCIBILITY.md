# NestPose Reproducibility & Artifact Guide

This document defines the exact software environments, dataset boundaries, hardware/runtime footprints, retained vs. pruned artifacts, and replay commands required to verify every table (`docs/paper/TABLES.tex`, Tables 1–6) and publication figure (`assets/fig1_architecture_vector.*`, `assets/qualitative_comparison.png`, `assets/fig4_downstream_fidelity.png`, `assets/fig5_bbbc010_generalization.png`). Every retained checksum is indexed with repository-relative paths in [`docs/paper/ARTIFACT_MANIFEST.json`](paper/ARTIFACT_MANIFEST.json).

---

## 1. Repository Scope vs. Research Artifacts

- **Git-tracked repository (`MIT` license):** Installable `nestpose` CLI/metrics package (`src/nestpose/`), benchmark documentation (`README.md`, `docs/BENCHMARKS.md`, `docs/REPRODUCIBILITY.md`), manuscript outline & LaTeX tables (`docs/paper/`), deterministic figure plotting scripts (`docs/paper/scripts/`), portable figure source metadata (`docs/paper/fig*_*.json`), and final publication figures (`assets/`).
- **Untracked local research outputs (`outputs/`):** Fold weights (`*.pt`), per-image integer prediction masks (`*.png` / `*.npz`), lock receipts (`all_locked.json`, `lock_timestamps.json`, `protocol_lock.json`), and raw benchmark CSV/JSON tables are excluded from Git tracking to keep the repository lightweight. Their exact relative paths, byte sizes, and SHA-256 digests are locked in [`docs/paper/ARTIFACT_MANIFEST.json`](paper/ARTIFACT_MANIFEST.json).
- **Pruned intermediate files (storage hygiene):** Intermediate `epoch_*.pt` weights, dense float probability/flow caches (except compact BBBC010 `C0` FP16 replay caches), and BBBC010 `Cellpose-SAM v2 3k` checkpoints (`4.88 GB`) were deleted after locked OOF scoring and independent verification. All final tables, 95% bootstrap CIs, Wilcoxon tests, and figures remain 100% reproducible from the retained per-image integer masks and sufficient-statistic CSV/JSON files.

---

## 2. Software Environments

### Primary Training & Evaluation Environment (`5090` Research Host)
- **Python:** `3.11.15` (dedicated project-isolated environment; never shared across repositories)
- **Core stack:** `torch 2.14.0+cu130`, `numpy 2.4.6`, `scipy 1.17.1`, `scikit-image 0.26.0`, `opencv 5.0.0`, `pandas`, `matplotlib`, `tifffile`, `Pillow`
- **Upstream foundation-model packages:** `cellpose 4.2.1.1` (pinned `cpdino` checkpoint from [MouseLand/cellpose-sam](https://huggingface.co/mouseland/cellpose-sam)), `dinov3 0.0.1` ([facebookresearch/dinov3](https://github.com/facebookresearch/dinov3))

### Cross-Machine External Validation & Vector-Figure Environment (`4090` Workstation)
- **Python:** `3.12.13` (dedicated isolated environment)
- **Core stack:** `torch 2.15.0+cu132`, `numpy 2.5.5`, `scipy 1.18.1`, `scikit-image 0.26.0`, `opencv-python-headless 5.1.0.95`, `pandas 3.1.2`, `tifffile 2026.12.12`, `fastremap 1.21.0`, `fill-voids 2.1.2`, `python-pptx 1.0.2`
- **Cross-machine parity verification:** Pure-Python `cellpose` + `dinov3` sources verified identical across 194 files by SHA-256; pre-evaluation parity check on Batch-1 held-out field `40T-3-17` confirmed `|ΔPQ| ≤ 0.0132 pp` across all 5 arms (`C0.cell`, `PCA.cell`, `Full.cell`, `C0.chl`, `Rim.chl`) and identical instance counts (`outputs/external_batch2_70fields/parity_check.json`).

### Installing the Figure-Replay Extras
The base CLI installs via `pip install -e ".[test]"`. To run the figure-rendering scripts under `docs/paper/scripts/`, additionally install:
```bash
pip install pandas matplotlib scikit-image scipy tifffile Pillow python-pptx
```
Exporting `assets/fig1_architecture_editable.pptx` to vector PDF/SVG and 300-dpi PNG additionally requires `libreoffice` (`soffice`), `inkscape` (or `pdftocairo`), and `poppler-utils` (`pdftoppm`).

---

## 3. Dataset Provenance, Splits, and Access Terms

| Cohort | Source & License | Resolution & Channel | Counts & Inclusion Rule | Split & Exposure Disclosure |
| :--- | :--- | :--- | :--- | :--- |
| ***P. tricornutum* Batch 1** | Private lab dataset (`AUTHOR_INPUT_NEEDED` for Zenodo/Figshare release terms upon submission) | Native `1824×2720` RGB brightfield | **43 fields** from 2 Day-4 bioreactors (`40T-2`: 19, `40T-3`: 24), selected from 58 manual fields by GT chloroplast containment leakage `≤ 3.0%` (`15` excluded); `8,962` cells, `9,049` chloroplasts, `1,162` crossing cells (`≥2` 8-CC) | 4-fold stratified CV (`26/6/11` × 3, `27/6/10` × 1); Fold-1 6-field pilot-exclusion sensitivity (`37` fields) reported in Table 3; prior OOF development disclosed |
| ***P. tricornutum* Batch 2 (External)** | Private lab dataset (7 unseen bioreactors, Days 0–2, vessel scales `200L/4T/10T/40T`) | Original `5440×3648` downsampled `2×` to `1824×2720` RGB | **70 fields** (`17,438` cells, `17,683` chloroplasts); primary clean-GT cohort = **59 fields** (`≤ 3.0%` leakage, 6 reactors, `11,623` cells); `40T-6` (`5,686` cells, `7.94%` leakage, median cell area `2,084 px`) kept in 70-field unfiltered table | `0/70` overlap with Batch-1 43-field folds; frozen zero-retuning evaluation (`protocol_lock.json` UTC `06:28:23 < 06:28:34`); tagged `prior_pilot_used=true` from an archived `2026-11-13` provisional run whose checkpoints were never reused |
| **BBBC010 *C. elegans*** | Public Broad Bioimage Benchmark Collection ([BBBC010](https://bbbc.broadinstitute.org/BBBC010)) | `520×696` 12-bit brightfield (`W2` transmitted-light channel verified on 99/100 wells + registration; repeated to 3-ch) | **100 wells** from 1 plate (`52` mostly-live, `48` mostly-dead controls); `1,407` individual amodal `eachworm` masks (`367` [`26.08%`] sharing `≥10 px` across `87` wells; `453` [`32.20%`] sharing `≥1 px`; `954` isolated) | 4-fold stratified CV (`60/15/25`); pretrained Omnipose worm weights excluded due to documented BBBC010 training exposure; upstream `CPDINO`/`Cellpose-SAM` pretraining exposure on public BBBC010 cannot be independently excluded |

---

## 4. Measured Compute, Runtime, and Memory Footprint

| Workload | Hardware | Added Params | Measured Peak VRAM | Measured Wall-Clock |
| :--- | :--- |---:|---:|---:|
| `CanonInst + CanonVerify` training (BBBC010, 4 folds × 25 epochs) | 2× RTX 5090 (2 folds/GPU) | `2.84M` (`0.94%` of 1× `303.4M` backbone) | `~5–6 GiB` / fold | `~12 min` total (all 4 folds) |
| `CanonInst + CanonVerify` training (*P. tricornutum*, 4 folds × 25 epochs) | 2× RTX 5090 (2 folds/GPU) | `2.84M` | `~5.4–6.5 GiB` / fold | `~82 min` total (all 4 folds); `~68 s/epoch` on single RTX 4090 (`5.43 GiB`) |
| `ChromaRim` training (*P. tricornutum*, 4 folds × 2,000 steps) | RTX 5090 | `242.6K` (`3.08M` / `1.02%` combined) | `< 4 GiB` | `~10 min` total |
| Frozen end-to-end inference (*P. tricornutum* `1824×2720`, 70 tiles/branch @ 50% overlap) | Single RTX 4090 | `3.08M` over 2× `303.4M` branches | `7.40 GiB` | `~10–14 s` / field (`~14 min` for 70-field external cohort per fold) |

---

## 5. Reproducing Figures & Tables from Retained Artifacts

All statistical contrasts use **10,000 paired stratified image bootstrap resamples** (`seed=20261214`; stratified by `fold × reactor` on Batch 1, `fold × control` on BBBC010, and `reactor` on Batch 2) and two-sided paired Wilcoxon signed-rank tests (differences rounded to 12 decimals before omitting zeros).

```bash
# Figure 1 (Author-controlled native editable vector architecture PPTX -> PDF/SVG/PNG)
python docs/paper/scripts/fig1_architecture_vector.py
soffice --headless --convert-to pdf assets/fig1_architecture_editable.pptx --outdir assets/
pdftoppm -png -r 300 -singlefile assets/fig1_architecture_vector.pdf assets/fig1_architecture_vector

# Figure 2 (P. tricornutum OOF qualitative comparison from saved Full + ChromaRim masks)
python docs/paper/scripts/fig2_qualitative.py

# Figure 4 (P. tricornutum 43-OOF length error structure, P1-A ablations, & chloroplast OD proxy)
python docs/paper/scripts/fig4_data.py
python docs/paper/scripts/fig4_downstream.py

# Figure 5 (BBBC010 100-OOF 7-arm ablations including P1-B DirectUnwarp + post hoc rescues)
python docs/paper/scripts/fig5_data.py
python docs/paper/scripts/fig5_bbbc010.py
```

### Independent Audit Trail
- All 12 validation-before-test fold locks (Batch-1 4-fold, BBBC010 4-fold, P1-B 4-fold) plus Batch-2 `protocol_lock.json` and `v2.1` 4-fold locks passed UTC chronological lock-order and SHA-256 verification.
- Every figure script produces deterministic outputs verified against the portable JSON source files (`docs/paper/fig2_qualitative_meta.json`, `docs/paper/fig4_downstream_metrics.json`, `docs/paper/fig5_bbbc010_roi_meta.json`) with zero machine-specific absolute paths.
