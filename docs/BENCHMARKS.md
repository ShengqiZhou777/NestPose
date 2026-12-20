# NestPose Benchmarks (Within-Dataset Supervised 4-Fold Out-of-Fold)

NestPose combines a two-module canonical refinement core (**`CanonInst`** `2.77M` + **`CanonVerify`** `64.9K`; `2.84M` total, `0.94%` of one `303.4M` `CPDINO` backbone) with an optional `1×` subcellular rim refiner (**`ChromaRim`**, `242.6K`; `3.08M` / `1.02%` of one backbone, or `0.51%` of two dedicated backbones). Each dataset is evaluated under **separate within-dataset supervised 4-fold out-of-fold (OOF) cross-validation** with recorded UTC validation-before-test locking within each two-module campaign; note that both cohorts underwent prior exploratory OOF error analysis before final two-module locking, and upstream pretraining exposure of `CPDINO` / `Cellpose-SAM` to public `BBBC010` cannot be independently ruled out.

> **Metric conventions & rounding:** `PQ = 2S/(G+P)`, `RQ = 2T/(G+P)`, `SQ = S/T` are pooled over all images at IoU ≥ 0.50 with one-to-one Hungarian matching (`src/nestpose/metrics/instances.py`). `AP50/75/90` are unweighted per-image means of `TP/(TP+FP+FN)` at a single operating point per threshold (not COCO PR-integral AP). All deltas ($\Delta$) and relative reductions are computed from full-precision values prior to two-decimal display rounding. Bootstrap 95% CIs use 10,000 paired stratified image resamples (`seed=20261214`); $p$-values are two-sided paired Wilcoxon signed-rank tests across images (unadjusted unless explicitly tagged with the Holm family size).

---

## 1. *Phaeodactylum tricornutum* (43 OOF fields from 2 reactors: 40T-2 [19] & 40T-3 [24])

- **Dataset scope:** 43 dual-annotated fields (`1824×2720` native grid, selected from 58 manual fields by reference chloroplast containment leakage ≤ 3%), containing `8,962` cells, `9,049` chloroplasts (`9,023` positive-overlap GT parent-child edges; 26 chloroplasts without positive cell overlap), and `1,162` operationally defined crossing cells (`12.97%`, defined as exclusive GT cell IDs with $\ge 2$ 8-connected components).
- **Backbone training budgets:** `"3k"` denotes the maximum fine-tuning budget; validation-selected `CPDINO` cell steps across Folds 1–4 are `3000 / 1200 / 2400 / 3000`, chloroplast steps `3000` each, `ChromaRim` `2000 / 1600 / 2000 / 2000`, plus `16.4k–16.8k` canonical refinement updates per fold.

### External baselines & NestPose (native `1824×2720` evaluation grid)

| Method | Inference Protocol | Cell PQ (%) | Cell AP50 (%) | Cell AP75 (%) | Cell AP90 (%) | Cross R75 (%) | Chl PQ (%) | Chl AP90 (%) | Pair F1 (own chl, %) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Omnipose | 1/4-scale adapter | 33.33 | 36.75 | 2.09 | 0.01 | 1.81 | — | — | — |
| µSAM AIS | native adapter | 34.97 | 31.73 | 11.38 | 2.78 | 20.57 | — | — | — |
| ConvNeXt-Tiny U-Net | native adapter | 66.53 | 76.63 | 37.04 | 6.45 | 22.20 | — | — | — |
| InstanSeg | 1/4-scale adapter | 71.01 | 86.89 | 44.62 | 1.02 | 22.72 | — | — | — |
| Cellpose3 `cyto3` | native adapter | 71.25 | 82.99 | 48.10 | 8.89 | 24.87 | — | — | — |
| Cellpose-SAM v2 | 1/2-scale, 50% tile | 81.49 | 93.59 | 67.92 | 26.98 | 43.12 | 78.89 | 14.74 | 93.12 |
| CPDINO 1.2k | 1×, 50% tile | 84.98 | 94.13 | 71.28 | 47.83 | 44.23 | 81.60 | 41.02 | 93.00 |
| CPDINO 3k (C0) | 1×, 50% tile | 85.34 | 94.51 | 71.70 | 47.90 | 45.27 | 82.92 | 45.61 | 93.68 |
| NestPose (1-to-1 `CanonInst` + `ChromaRim`) | 1×, 50% tile | 86.02 | 95.09 | 74.13 | 47.08 | **54.30** | **83.98** | **51.41** | 93.59 |
| **NestPose (Two-Module Full + `ChromaRim`)** | **1×, 50% tile** | **86.19** | **95.49** | **74.24** | **48.08** | 51.12 | **83.98** | **51.41** | **93.76** |

> **Pair F1 comparator clarity:** Complete-system Pair F1 compares `Two-Module Full + ChromaRim` (`93.76%`, `8,368` correct / `8,826` predicted edges) against complete `C0 cell + C0 chl` (`93.68%`, `8,384` correct / `8,876` predicted edges): **`+0.083 pp`**, 95% CI `[−0.169, +0.345]`, `20/18/5` fields, nominal $p=0.500$ (no system-level Pair F1 gain; exact 2-chloroplast parent recovery is `20/189` for both complete systems). Holding `ChromaRim` chloroplasts fixed on both sides isolates the cell-branch effect (`93.34% → 93.76%`, `+0.421 pp`, 95% CI `[+0.223, +0.627]`, `27/9/7`, nominal $p=7.64\times 10^{-4}$). Note that dashes (`—`) denote external cell-only adapter rows in the unified comparison (legacy single-branch chloroplast PQ scores from `outputs/clean_benchmark/` are `43.23%` µSAM, `62.57%` ConvNeXt, `41.75%` cyto3).

### Two-module component ablation (43 OOF & 37-field pilot-exclusion sensitivity)

| Configuration (43 OOF) | Preds | FP ↓ | FN ↓ | Cell PQ (%) | Cell RQ (%) | Cell SQ (%) | AP75 (%) | AP90 (%) | Cross R75 (hits/1,162) | Merge ↓ (%) | Split ↓ (%) | Pair F1 (fixed Rim, %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C0 (`CPDINO 3k`, `flow=0.4`) | 8,968 | 258 | 252 | 85.34 | 97.16 | 87.84 | 71.70 | 47.90 | 45.27 (526) | 2.00 | 1.64 | 93.34 |
| Raw `Flow0` (`flow=0.0`) | 9,364 | 633 | 231 | 83.64 | 95.29 | 87.78 | 69.34 | 46.53 | 45.27 (526) | 1.95 | 2.08 | 93.31 |
| + Module 1 only (1-to-1 `CanonInst`) | 8,968 | 231 | 225 | 86.02 | 97.46 | **88.26** | 74.13 | 47.08 | **54.30 (631)** | **1.15** | **0.84** | 93.59 |
| + Module 1 + Heuristic NMS (Full-locked thresholds) | 9,091 | 333 | **204** | 85.45 | 97.03 | 88.07 | 72.80 | 46.91 | 51.20 (595) | 1.27 | 1.23 | 93.74 |
| **+ Module 1 + 2 (`CanonVerify` Full)** | 8,821 | **136** | 277 | **86.19** | **97.68** | 88.24 | **74.24** | **48.08** | 51.12 (594) | 1.28 | 1.00 | **93.76** |

- **Two-Module Full vs C0 (43 OOF; Holm family = 6 primary contrasts):** Cell PQ **`+0.86 pp`** (95% CI `[+0.65, +1.08]`, `39/4/0`, $p_{\text{Holm}}=5.08\times 10^{-10}$; consistent across both reactors `40T-2 +0.73 pp`, `40T-3 +0.92 pp` and all 4 folds `+0.61` to `+1.02 pp`), RQ **`+0.52 pp`** (`27/13/3`, $p_{\text{Holm}}=0.00288$), SQ **`+0.41 pp`** (`39/4/0`, nominal $p=1.72\times 10^{-9}$), Cross R75 **`+5.85 pp`** (`526 → 594/1,162`, `24/2/17`, $p_{\text{Holm}}=4.21\times 10^{-5}$), AP90 `+0.18 pp` (95% CI `[−0.28, +0.65]`, nominal $p=0.544$), FP `258 → 136` (`−47.3%`), FN `252 → 277` (`+25` misses).
- **Learned `CanonVerify` Full vs Heuristic NMS (identical completions & Full-selected suppression thresholds):** Cell PQ **`+0.74 pp`** (`40/3/0`, $p_{\text{Holm}}=9.55\times 10^{-11}$), RQ `+0.65 pp` (`32/11/0`, $p_{\text{Holm}}=4.67\times 10^{-6}$), FP `333 → 136` (`−59.2%`), FN `204 → 277` (`+73` misses). *(Independent validation-tuned heuristic selector controls are reported in `outputs/p1_ablations/p1a_selector_control/`.)*
- **Precision vs. crossing-recall operating trade-off (`Full` vs 1-to-1 `CanonInst`):** `Two-Module Full` improves global PQ (`+0.17 pp`, 95% CI `[−0.01, +0.36]`, nominal $p=0.073$) and cuts FPs (`231 → 136`), whereas 1-to-1 `CanonInst` detects more true cells (`FN 225` vs `277`) and achieves higher crossing R75 (`54.30% [631]` vs `51.12% [594]`, `−3.18 pp`, nominal $p=0.055$).
- **37-field pilot-exclusion sensitivity (excluding Fold 1's 6 pilot validation fields `40T-2-{14,15,25}`, `40T-3-{4,13,14}`):** Cell PQ `85.41% → 86.30%` (`+0.89 pp`, `35/2/0`, $p_{\text{Holm}}=2.88\times 10^{-9}$), AP75 `72.27% → 74.81%`, AP90 `48.33% → 48.54%`, Cross R75 `45.51% → 51.16%`, fixed-Rim Pair F1 `+0.48 pp` (nominal $p=1.95\times 10^{-4}$).
- **Subcellular `ChromaRim` (43 OOF; Holm family = 12 in `nestpose_v2_4fold`):** Chl PQ **`82.92% → 83.98%`** (`+1.05 pp`, `42/1/0`, $p_{\text{Holm}}=1.13\times 10^{-10}$), Chl SQ **`87.30% → 88.70%`** (`+1.40 pp`, `43/0/0`), Chl AP90 **`45.61% → 51.41%`** (`+5.80 pp`, `43/0/0`, $p_{\text{Holm}}=2.73\times 10^{-12}$), with a slight RQ trade-off (`94.98% → 94.67%`, `−0.31 pp`, `9/23/11`, nominal $p=0.0083$; `8,541 → 8,508` matched chloroplasts).
- **Verified negative ablations:** (i) `PCA (128×384)` vs `Axis-aligned (320×320)` canonical framing yielded a small, imprecise difference (`ΔPQ = +0.032 pp`, nominal $p=0.663$; crossing R75 `+2.07 pp`, nominal $p=0.256$, adjusted $p=1.0$); (ii) `TwinGate` heuristic twin-chloroplast splitter triggered only 3 edits (all in Fold 1; Folds 2 & 4 abstained under the 80% train-CV selection threshold), yielding zero net gain in exact 2-chloroplast parent recovery (`22/189` vs 1-to-1 `v2`) and +2 false splits (`99 → 101`), so it is excluded.

### Downstream morphological & mask-derived photometric agreement (43 OOF)

- **Cell major-axis length (8,616 common cells matched at IoU ≥ 0.50 across all five arms, including 1,409 border cells and 1,072 crossing cells; 346 GT cells excluded):**
  - **Overall:** Pooled signed length bias shifts from **`−5.31 → −0.59 px`** (`−88.8%` in bias magnitude; upward field-mean shift in `42/1` fields, nominal $p=6.82\times 10^{-13}$; smaller absolute field-mean bias in `34/9` fields, nominal $p=6.75\times 10^{-5}$), while **overall MAE drops `6.84%`** (`13.45 → 12.53 px`, `Δ = −0.92 px`, 95% CI `[−1.49, −0.42]`, `26/17/0`).
  - **Directional tails & subgroup trade-off:** Severe underestimation (`ΔL < −20 px`) drops **`13.90% → 10.04%`** (`1,198 → 865` cells, `−27.8%`), while comparable overestimation (`ΔL > +20 px`) rises **`6.33% → 9.78%`** (`545 → 843` cells). On the **`1,072` crossing cells**, MAE drops strongly (`42.27 → 30.54 px`, median `|ΔL|` `36.76 → 21.41 px`, `−41.8%`, `39/4/0`); on the **`7,544` non-crossing cells**, signed mean shifts from `−0.44 → +3.02 px` and MAE increases modestly (`9.35 → 9.97 px`, `Δ = +0.62 px`, `14/29/0`).
- **Chloroplast mask-derived photometry & area (7,462 common matched non-border chloroplasts; unweighted mean of 43 field medians, comparing predictions vs human-mask readouts on the same brightfield images):**
  - Mask-derived integrated blue-channel OD proxy (`Σ −log₁₀(clip(B/P90, 1e−3, 1.5))`) relative error drops **`3.06% → 2.39%` (−21.7%, `42/1` fields, nominal $p=1.59\times 10^{-11}$)**; mean HSV color saturation relative error drops **`2.05% → 1.64%` (−20.0%, `39/4`, nominal $p=3.57\times 10^{-8}$)**; pixel area relative error drops **`4.72% → 3.87%` (−18.1%, `37/6`, nominal $p=1.98\times 10^{-9}$)**. See [Fig. 4](../assets/fig4_downstream_fidelity.png) and [fig4_downstream_metrics.json](paper/fig4_downstream_metrics.json).

---

## 2. Second Organism Benchmark: BBBC010 *C. elegans* (100 OOF Wells, 1 Plate)

- **Dataset scope:** 4 stratified folds (60 train / 15 val / 25 OOF test per fold; 52 mostly-live and 48 mostly-dead control wells; `1,407` individual amodal `eachworm` masks; `367` [`26.08%`] crossing worms with $\ge 10$ shared pixels across `87` wells; `453` [`32.20%`] with $\ge 1$ shared pixel across `92` wells; `954` isolated worms with 0 shared pixels). Local transmitted-light brightfield inputs correspond to channel `W2` (verified via TIFF tags on 99/100 wells and image-to-mask registration). Pretrained Omnipose worm weights are excluded due to documented BBBC010 training exposure.
- **Supervision & framing note:** Backbone baselines (`Cellpose-SAM v2`, `CPDINO 3k`) are fine-tuned up to 3,000 steps on exclusive instance masks (`selected steps: CPDINO 3000/1800/2400/1800, CPSAM 2400/3000/2400/2400`), whereas `CanonInst + CanonVerify` trains on original overlapping amodal `eachworm` masks (`1,900–1,925` updates/fold) using train-selected canonical frames (`128×256` on Folds 1 & 4; `160×288` on Folds 2 & 3; `184/184` partial prompts and `3,328/3,332` all positive prompts covered).

| Method (100 OOF, amodal `eachworm` GT) | PQ (%) | RQ (%) | SQ (%) | AP75 (%) | AP90 (%) | Cross (≥10 px) R75 (%) | Cross SQ (%) | Iso. SQ (%) | Cross Length MAE (px) ↓ | Cross Area MAE (px²) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cellpose-SAM v2 (zero-shot) | 68.80 | 84.30 | 81.61 | 50.99 | 9.38 | 39.51 | 77.39 | 82.71 | 9.89 | 165.3 |
| CPDINO (zero-shot) | 75.64 | 91.55 | 82.63 | 62.50 | 16.37 | 52.86 | 77.51 | 84.19 | 9.22 | 171.6 |
| Cellpose-SAM v2 (3k) | 85.33 | 96.43 | 88.49 | 80.25 | 40.95 | 64.31 | 81.61 | 90.58 | 8.86 | 124.9 |
| CPDINO 3k (C0, `flow=0.4`) | 85.44 | 96.25 | 88.77 | 81.86 | 41.24 | 66.76 | 81.92 | 90.86 | 7.78 | 120.8 |
| CPDINO 3k (raw `flow=0.0`) | 84.46 | 95.60 | 88.34 | 79.42 | 40.07 | 67.57 | 80.78 | 90.78 | 9.08 | 132.6 |
| + Module 1 only (1-to-1 `CanonInst`) | 86.18 | 96.25 | 89.54 | 84.75 | 44.41 | 71.66 | 84.83 | 91.00 | 5.80 | 81.9 |
| + Module 1 + 2 (Exclusive `argmax` output) | 87.52 | **97.97** | 89.33 | 87.57 | 43.38 | 80.65 | 84.03 | **91.15** | 5.22 | 85.7 |
| **+ Module 1 + 2 (Amodal output)** | **87.72** | 97.75 | **89.73** | **88.77** | **45.94** | **83.38** | **85.63** | 91.14 | **4.78** | **72.0** |

- **Two-Module Amodal vs C0 (100 OOF; Holm family = 3 for PQ/RQ/SQ):** PQ **`+2.28 pp`** (95% CI `[+1.77, +2.83]`, `79/21/0`, $p_{\text{Holm}}=6.29\times 10^{-12}$; fold-wise `+1.78` to `+2.72 pp`), RQ **`+1.51 pp`** (`35/6/59`, $p_{\text{Holm}}=2.37\times 10^{-6}$), SQ **`+0.96 pp`** (`72/28/0`, $p_{\text{Holm}}=6.97\times 10^{-8}$), AP75 **`+6.91 pp`** (`50/4/46`, nominal $p=5.41\times 10^{-10}$), AP90 **`+4.69 pp`** (`48/20/32`, nominal $p=1.54\times 10^{-5}$), Cross (≥10 px, 87 wells) R75 **`+16.62 pp`** (`245 → 306/367`, `41/2/44`, nominal $p=1.52\times 10^{-7}$), Isolated SQ `90.86% → 91.14%` (`+0.28 pp`, `52/48/0`, nominal $p=0.366$).
- **Inference-path stage decomposition (amodal GT):** `C0 (85.44% PQ, 30 FP, 245/367 cross hits)` → `Flow0 (84.46%, 77 FP, 248 hits)` → `All CanonInst completions (86.69%, 62 FP, 306 hits)` → `Quality cutoff (86.83%, 56 FP, 306 hits)` → `Quality-ranked suppression (87.72%, 27 FP, 306 hits)`. Thus **completion recovers all +61 net crossing hits**, while **quality-ranked suppression removes 29 duplicate FPs at unchanged crossing hits**.
- **Common-matched crossing morphology sensitivity (302 crossing worms matched by both C0 and Amodal across 85 wells):** Length MAE drops **`7.69 → 4.53 px`** (`−41.1%`, `Δ = −3.16 px`, 95% CI `[−4.14, −2.23]`, `67/18/0`) and Area MAE drops **`110.6 → 71.1 px²`** (`−35.8%`, `Δ = −39.6 px²`, 95% CI `[−52.6, −28.0]`, `67/18/0`).
- **Exclusive-GT sensitivity (100 OOF, exclusive predictions vs exclusive GT):** PQ **`85.03% → 87.31%`** (`+2.28 pp`, `75/25/0`, nominal $p=1.04\times 10^{-11}$), merge rate `5.09% → 2.13%` (`−58.2%`), split rate `2.69% → 1.53%` (`−43.0%`). *(On amodal GT, overlap-based merge/split counts are `6.37% → 5.76%` merge and `3.92% → 4.83%` split, as valid crossing masks share pixels.)* See [Fig. 5](../assets/fig5_bbbc010_generalization.png).

---

## 3. Controlled Mechanism Ablations (`outputs/p1_ablations/`, val-locked `03:15:40 UTC < 03:15:53 UTC`)

### P1-B · Native-Grid SDF Residual Anchor vs. Direct Canonical Mask Unwarp (BBBC010 100 OOF)

Under identical 4-fold splits, crop sizes (`128×256` F1/4, `160×288` F2/3), 9-plane inputs, `2.84M` architecture, 25 epochs, and validation locking, removing the native-grid SDF residual anchor (`DirectUnwarp`) degrades spatial precision across every fidelity metric:

| Configuration (100 OOF, amodal GT) | PQ (%) | RQ (%) | SQ (%) | AP75 (%) | AP90 (%) | Cross R75 (%) | Cross SQ (%) | Iso. SQ (%) | Common Cross Len. MAE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `DirectUnwarp` (no native SDF anchor) | 87.38 | **97.82** | 89.33 | 87.62 | 43.75 | 79.56 | 84.60 | 90.93 | 5.49 px |
| **`NativeAnchor Full` (ours)** | **87.72** | 97.75 | **89.73** | **88.77** | **45.94** | **83.38** | **85.63** | **91.14** | **4.64 px** |
| **$\Delta$ (`Anchor − Direct`)** | **`+0.34`** | `−0.07` | **`+0.41`** | **`+1.15`** | **`+2.18`** | **`+3.81`** | **`+1.02`** | **`+0.21`** | **`−0.86 px`** |

- **Statistical support (amodal GT; Holm family $H_3$ on PQ/RQ/SQ; common crossing morphology on $n=334$ worms matched by both arms):** PQ `82/18/0` ($p_{\text{Holm}}=2.81\times 10^{-6}$), SQ **`85/15/0`** ($p_{\text{Holm}}=7.96\times 10^{-9}$), AP90 `37/16/47` ($p=2.39\times 10^{-4}$), Cross R75 `14/3/70` ($p=0.0345$), Cross SQ `64/23/0` ($p=1.49\times 10^{-5}$), Isolated SQ **`87/13/0`** ($p=2.27\times 10^{-11}$; common isolated **`88/12/0`**, $p=2.55\times 10^{-12}$), common crossing length MAE `57/30/0` ($p=4.95\times 10^{-4}$), common crossing area MAE `77.52 → 71.13 px²` (`−6.40 px²`, `56/30/1`, $p=4.61\times 10^{-3}$). On exclusive GT, `NativeAnchor Full` similarly leads `87.31%` vs `86.99%` PQ (`+0.32 pp`, `77/23/0`, $p=7.83\times 10^{-6}$) and Isolated SQ `88/12/0` ($p=3.26\times 10^{-12}$).

### P1-A · Independently Validation-Tuned Heuristic Selectors & Stage Decomposition (Identical Completions)

Evaluating every selector on the **exact same locked `CanonInst` completed candidates** with independent per-fold validation grid tuning (`tau_score × tau_iou × tau_cov`):

| Selector (identical completions) | Diatom PQ (%) | Diatom FP / FN | Diatom $\Delta$PQ vs Full | BBBC010 PQ (%) | BBBC010 FP / FN | BBBC010 $\Delta$PQ vs Full |
|---|---:|---:|---:|---:|---:|---:|
| `CanonVerify-RankOnly` (no cutoff) | 85.73 | 280 / **203** | `−0.46 pp` ($p_{\text{Holm}}=1.44\times 10^{-7}$) | 87.64 | 31 / **33** | `−0.08 pp` ($p=0.461$) |
| `CanonVerify-ThreshOnly` (no suppression) | 86.04 | 163 / 275 | `−0.15 pp` ($p_{\text{Holm}}=6.59\times 10^{-4}$) | 86.86 | 49 / 43 | `−0.86 pp` ($p_{\text{Holm}}=0.017$) |
| `Tuned-Heur-FlowErr` (`-flow_err`) | 85.92 | 191 / 280 | `−0.28 pp` ($p_{\text{Holm}}=0.0012$) | 87.53 | 32 / 35 | `−0.19 pp` ($p=0.104$) |
| `Tuned-Heur-CProb` (`mean_cprob`) | 86.05 | 178 / 256 | `−0.14 pp` ($p_{\text{Holm}}=0.0046$) | 87.54 | 26 / 43 | `−0.18 pp` ($p=0.284$) |
| `Tuned-Heur-Logit` (`mean_logit`) | 86.07 | 158 / 277 | `−0.12 pp` ($p_{\text{Holm}}=0.0117$) | 87.57 | **25** / 43 | `−0.15 pp` ($p=0.265$) |
| `Tuned-Heur-AreaCProb` (`cprob·log1p(area)`) | 86.18 | **110** / 315 | `−0.02 pp` ($p=0.510$) | 87.66 | **25** / 40 | `−0.06 pp` ($p=0.953$) |
| **`CanonVerify-Full` (learned)** | **86.19** | 136 / 277 | ref. | **87.72** | 27 / 36 | ref. |

- **Key scientific takeaway (Holm family $H_7$ across the 7 pairwise PQ contrasts per dataset):** (1) The two halves of Module 2 play distinct dominant roles across regimes—quality cutoff drives **`+0.46 pp`** on debris-rich *P. tricornutum* (`37/6/0`), whereas native-space duplicate suppression drives **`+0.86 pp`** on high-crossing BBBC010 (`23/5/72`). (2) `CanonVerify-Full` beats all three single-cue validation-tuned heuristics on *P. tricornutum* (`+0.12` to `+0.28 pp`, all $p_{\text{Holm}} \le 0.012$) and sets the highest PQ on both benchmarks; transparently, a validation-tuned composite heuristic (`Area×CProb`) nearly matches pooled PQ on both organisms (`Δ = +0.02` / `+0.06 pp`, n.s., with more diatom misses `315` vs `277`), precluding a broad claim of learned-selector superiority.

---

## 4. Pre-Registered Frozen External Cross-Reactor Validation (Batch 2: 70 Fields, 7 Unseen Bioreactors)

To satisfy independent external test validation without retraining or threshold retuning, all four frozen Batch-1 fold models (`outputs/nestpose_v2_4fold/`) were locked prior to inference (`protocol_lock.json`, `2026-12-16 06:28:23 UTC`, cross-machine 4090-vs-5090 parity `< 0.014 pp` across all 5 branches) and evaluated once on `batch2_prod_return_20261126` (`70` fields, `17,438` cells, `17,683` chloroplasts across **7 unseen bioreactors** spanning Days 0–2 and 4 vessel scales `200L`/`4T`/`10T`/`40T`; `0/70` overlap with Batch-1 43-field splits; historical `2026-11-13` provisional pilot tag `prior_pilot_used=true` disclosed transparently). **Fold 3** (`88.47%` highest Batch-1 inner validation PQ) was pre-registered as the primary single-model deployment rule alongside the **4-fold mean ± SD**. Full report in `outputs/external_batch2_70fields/REPORT.md`.

### Primary Clean-GT External Cohort (`59` fields with GT chloroplast leakage ≤ 3.0%, 6 reactors, `11,623` cells, `1,005` crossing cells)

| Model | Method | Cell PQ (%) | Cell AP75 (%) | Cell AP90 (%) | Cross R75 (%) | Cross Len. MAE (px) ↓ | Chl PQ (%) | Chl AP90 (%) | Own Pair F1 (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fold 3 (primary) | `C0` (`CPDINO 3k`) | 87.25 | 78.15 | **63.03** | 31.44 | 47.32 | **85.90** | **48.18** | 92.93 |
| Fold 3 (primary) | `1-to-1 CanonInst + Rim` | 86.27 | 78.75 | 57.16 | **42.59** | **23.91** | 84.04 | 33.89 | 92.51 |
| Fold 3 (primary) | **`Two-Module Full + Rim`** | **87.71** | **80.54** | 60.98 | 41.09 | 30.48 | 84.04 | 33.89 | **93.25** |
| 4-fold mean ± SD | `C0` (`CPDINO 3k`) | 87.57 ± 0.32 | 78.64 ± 0.34 | **63.90 ± 0.94** | 31.72 ± 0.58 | 47.90 ± 0.44 | **85.47 ± 0.41** | **47.96 ± 1.95** | 92.88 ± 0.22 |
| 4-fold mean ± SD | `1-to-1 CanonInst + Rim` | 86.57 ± 0.28 | 79.00 ± 0.84 | 56.70 ± 0.84 | **43.11 ± 1.09** | **25.24 ± 1.06** | 83.64 ± 0.51 | 32.70 ± 4.26 | 92.65 ± 0.13 |
| 4-fold mean ± SD | **`Two-Module Full + Rim`** | **87.63 ± 0.40** | **80.60 ± 0.09** | 60.95 ± 1.55 | 40.97 ± 0.90 | 28.86 ± 2.03 | 83.64 ± 0.51 | 32.70 ± 4.26 | **92.92 ± 0.28** |

### Per-Reactor Breakdown Across All 7 Independent Bioreactors (`Full − C0`: Fold 3 / 4-Fold Mean)

| Reactor | Day | GT Cells | GT Leak (%) | Fold-3 C0 PQ | Fold-3 Full PQ | $\Delta$ Cell PQ (pp) | $\Delta$ Cross R75 (pp) | $\Delta$ Chl PQ (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `10T-1` | 0 | 1,025 | 0.48 | 87.66 | **88.77** | **`+1.11` / `+0.74`** | **`+10.53` / `+10.53`** | `−1.68` / `−1.65` |
| `10T-4` | 1 | 1,630 | 0.92 | 88.74 | **89.57** | **`+0.83` / `+0.60`** | **`+8.68` / `+9.13`** | `−1.86` / `−1.73` |
| `200L-7B` | 2 | 1,689 | 0.48 | 89.99 | **90.34** | **`+0.36` / `+0.37`** | **`+6.52` / `+6.79`** | `−1.80` / `−1.99` |
| `200L-7D` | 2 | 2,729 | 0.89 | 89.45 | **90.22** | **`+0.77` / `+0.84`** | **`+10.00` / `+8.00`** | `−2.29` / `−2.39` |
| `4T-1` | 2 | 1,556 | 1.66 | 85.05 | **85.86** | **`+0.81` / `+0.48`** | **`+12.82` / `+13.89`** | `−2.24` / `−2.40` |
| `40T-1` | 2 | 3,123 | 0.81 | **83.57** | 83.31 | `−0.26` / `−1.48` | **`+6.90` / `+3.10`** | `−1.40` / `−1.14` |
| `40T-6` *(extreme density)* | 2 | 5,686 | 7.94 | **66.50** | 62.42 | `−4.08` / `−9.24` | `−1.78` / `−6.16` | `+0.20` / `−0.21` |

- **What transfers robustly across unseen reactors & cultivation days:** (1) **Crossing-cell recovery** holds across **`6/0`** clean reactors (`+9.65 pp` Fold 3 / `+9.25 pp` 4-fold Cross R75, $p_{\text{Holm}}=2.14\times 10^{-6}$; Crossing Length MAE **`47.90 → 28.86 px`**, `−39.7%`, `6/0` clean reactors; Merge rate `−0.99 pp`, `6/0` reactors). (2) **`CanonVerify` protects out-of-distribution PQ over 1-to-1 `CanonInst`**: on unseen reactors, 1-to-1 `PCA` drops `−1.00 pp` below `C0` (`86.57%` vs `87.57%`), whereas `Two-Module Full` recovers **`+1.07 pp`** over `PCA` (`+1.44 pp` on Fold 3, beating `C0` by `+0.46 pp`, `46/13` fields, `5/1` clean reactors, $p_{\text{Holm}}=2.46\times 10^{-4}$; `5/2` reactor wins across all 7 reactors).
- **Explicit external domain-shift failure boundaries:** (1) **`ChromaRim` fails zero-shot cross-day/cross-batch transfer** (`0/59` clean fields, `0/7` reactors 4-fold; Chl PQ `−1.84 pp`, Chl AP90 `−15.27 pp`, blue-OD error `+0.72 pp`), showing that the `1×` native RGB rim refiner overfits Batch-1 Day-4 illumination/annotation rim conventions and should not be deployed uncalibrated across batches. (2) **Extreme crowding (`40T-6`, `569` cells/field, 32.6% of Batch-2 cells, `7.94%` GT leakage, median cell area `2,084 px` vs `4,367–4,402 px` in Batch 1)** degrades frozen PQ (`73.32% → 64.09%` 4-fold, pulling cell-pooled 70-field PQ from `82.94% → 80.29%`, while field-median ΔPQ remains `+0.30 pp`). (3) Non-crossing length MAE rises (`4.41 → 6.96 px`, `ΔL > +20 px` overshoot `1.37% → 8.10%`).
- **Post-diagnostic follow-up (`v2.1 ScaleNorm + CanonGate`, `outputs/nestpose_v21_scalenorm/`, trained & val-locked strictly on Batch 1):** Testing unsupervised per-field scale normalization (`s_field = clip(L_train_med/L_ref, 0.65, 1.65)` with `0.70–1.35×` Batch-1 scale jitter) + isolated-cell bypass gating (`d_gate ∈ {0,4,8,12}`) pushed Batch-1 43-OOF Cell PQ to **`86.31%`** (`+0.97 pp` vs `C0`, $p_{\text{Holm}}=2.73\times 10^{-12}$; `+0.12 pp` vs `v2 Full`, $p_{\text{Holm}}=0.093$) and Cross R75 to **`52.75%`** (`+7.49 pp` vs `C0`), and lifted Batch-2 59-field Cross R75 further to **`43.53%`** (`+11.81 pp` vs `C0`, Crossing MAE `26.27 px`). However, `v2.1` did **not** outperform `v2 Full` on external PQ (`87.56%` vs `87.63%` 4-fold; `79.85%` vs `80.29%` on 70 fields), `40T-6` (`64.34%`, `s_field` saturated at `1.65` in `39/40` fold-fields), or non-crossing overshoot (`8.41%` vs `8.08%`, as only `11.8%` of dense Batch-2 candidates were isolated enough to bypass). Consequently, **`v2 Full` remains our primary model**, and `v2.1` serves as an informative negative-to-mixed ablation showing that single-cohort scale heuristics cannot replace multi-regime training data under severe scale/crowding shift.

---

## 5. Qualitative Examples

The [*P. tricornutum* comparison figure](../assets/qualitative_comparison.png) shows post hoc selected held-out OOF crops (outside the 6 Fold-1 pilot-validation fields; 50% tile overlap, aligned FOVs, zero GT overlay leakage; source metadata in `docs/paper/fig2_qualitative_meta.json`).

---

## 4. Local Research Artifacts

- *P. tricornutum* 43-OOF & Two-Module: `outputs/nestpose_v2_4fold/` and `outputs/nestpose_v2_4fold/two_module/`
- BBBC010 100-OOF & Two-Module: `outputs/bbbc010_generalization/` and `outputs/bbbc010_generalization/two_module/`
- P1 Controlled Ablations (validation-tuned heuristic selectors & native-grid anchor control): `outputs/p1_ablations/`
- Historical 25% → 50% overlap audit (which shrank the earlier Gate-Only lead from `2.24 pp` to `0.14 pp` under matched tiling, and verified Fold-4 75% vs 50% overlap at `ΔPQ = +0.017 pp`, `5/5`, $p=1.0$): `outputs/overlap50_audit/AUDIT_REPORT.md` and [archive](ARCHIVE.md)
