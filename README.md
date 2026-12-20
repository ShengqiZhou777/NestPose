# NestPose

**An oriented DINOv3 cross-attention plug-in (`+0.85M` trainable parameters, `0.28%` of frozen `Cellpose-DINOv3`) for crossing elongated bio-instance segmentation in brightfield microscopy.**

Single-valued 2D flow decoders (`Cellpose-DINOv3`, `303.6M` frozen parameters) collapse crossing elongated organisms into Y-shaped merges or truncated fragments, even though the frozen 24-layer DINOv3 ViT-L backbone already encodes global body continuity at stride 8. **NestPose (`OrientedPromptDINOv3`)** taps multi-layer frozen DINOv3 tokens (`Block 11` local geometry + `norm Block 23` global semantics) once per image, decodes each flow-relaxed proposal via differentiable $SE(2)$ rotated RoIAlign and 2-layer SAM-style two-way cross-attention, modulates a native-grid Euclidean SDF anchor through a learned **Spatial Conflict Gate $\alpha(x)$**, and ranks instances via `[IOU]`-token source-aware verification—reusing frozen `Cellpose-DINOv3` chloroplasts directly for parent–child pairing.

![NestPose Architecture Overview](assets/fig1_architecture_nanobanana.png)

## Key Results (Strict Validation-Before-Test Locked)

- **BBBC010 *C. elegans* (4-fold 100 OOF wells, 1,407 worms, original overlapping amodal GT):**
  - **87.63% Amodal PQ** (`+2.19 pp` vs `Cellpose-DINOv3`, `75/25` wells, paired Wilcoxon $p = 3.13\times 10^{-10}$), **88.18% AP75** (`+6.32 pp`), **83.38% Crossing R75** (`+16.62 pp`, `245 → 306/367`), **91.12% Isolated SQ**, and **`−37.6%` Crossing Area MAE** (`120.8 → 75.4 px²`).
  - **Causal ablations:** Removing frozen DINOv3 tokens drops PQ (`−0.39 pp`, `63/37`, $p = 0.00321$) and Cross R75 (`−3.82 pp`); replacing $SE(2)$ rotated RoIAlign with axis-aligned decoding (Fold 1) drops PQ (`−0.82 pp`) and Cross R75 (`−7.69 pp`).
- ***Phaeodactylum tricornutum* Diatoms (4-fold 43 OOF fields, 8,962 cells, native `1824×2720` grid):**
  - **86.00% Cell PQ** (`+0.68 pp` vs `Cellpose-DINOv3`, `36/7` fields, $p = 1.64\times 10^{-8}$), **73.78% AP75**, **51.03% Cross R75** (`+5.77 pp`), **`−42.7%` splits**, **`−39.0%` merges**, and **`−41.2%` FP** (`262 → 154`).
  - **Complete-system Pair F1 (reusing frozen `Cellpose-DINOv3` chloroplasts):** **`93.68% → 94.10%`** (`+0.42 pp`, `28/8/7` fields, $p = 1.54\times 10^{-3}$).
- **Zero-Shot External Validation (7 unseen bioreactors, Batch 2, 70 fields / 17,438 cells, zero retuning):**
  - Pre-registered primary Fold 3 wins **7/7 unseen bioreactors** on both Cell PQ and Cross R75—including **`+1.86 pp` on extreme `0.69×` small-cell reactor `40T-6`** (`66.47% → 68.33%`) and **`+0.92 pp` across all 70 fields** (`80.65% → 81.57%`).
  - Across all 4 folds: **`+9.28 pp` Cross R75** (`31.84% → 41.12%`) and **`−28.2%` crossing length MAE** on 59 clean fields, plus **`+6.03 pp` rescue on `40T-6`** over a pixel-space ResUNet refiner (`64.09% → 70.12%`, `−112` fewer misses than `Cellpose-DINOv3`).
  - External Fold-3 ablations confirm causal utility of both DINOv3 tokens (`+1.53 pp` `40T-6` PQ, `+5.90 pp` `40T-6` AP75) and the Spatial Conflict Gate (`+4.18 pp` `clean_59` Cross R75, `+1.66 pp` `40T-6` PQ).
- **Unified Amodal Overlapping Diatom Extension (Fold-3 blind test, 10 fields):**
  - Neighbor-constrained amodal completion + crossing Y-fork synthetic bleed shaving lifts Amodal PQ **`82.57% → 83.57%`** (`+1.00 pp`), AP75 **`+3.84 pp`**, Cross R75 **`+14.93 pp`** (`34.38% → 49.31%`), and Chopped-Cell R75 (`>1` piece in 2D GT) **`+12.57 pp`** (`45.81% → 58.38%`), while simultaneously improving original 2D exclusive GT (`PQ +0.41 pp`, `Cross R75 +9.73 pp`).

![BBBC010 Qualitative Results and Conflict Gate Heatmap](assets/fig2_bbbc010_qualitative_v3.png)

![Diatom Internal and Unseen-Reactor Qualitative Results](assets/fig3_diatoms_qualitative_v3.png)

![Quantitative Benchmarks, Causal Ablations, and Zero-Shot External Generalization](assets/fig4_v3_ablations_and_external.png)

## Benchmarks

### *P. tricornutum* (43 OOF fields, native `1824×2720`, 8 matched fine-tuned cross-family baselines)

| Method | Added Params | Cell PQ | AP50 | AP75 | Cross R75 | Pair F1 |
|---|---:|---:|---:|---:|---:|---:|
| µSAM AIS (fine-tuned) | — | 34.97% | 31.73% | 11.38% | 20.57% | — |
| Omnipose (fine-tuned, `bact_phase`) | — | 33.33% | 36.75% | 2.09% | 1.81% | — |
| InstanSeg (fine-tuned) | — | 71.01% | 86.89% | 44.62% | 22.72% | — |
| Cellpose3 `cyto3` (fine-tuned) | — | 71.25% | 82.99% | 48.10% | 24.87% | — |
| Mask R-CNN R50-FPN-v2 (native) | — | 69.90% | 75.44% | 50.34% | 34.60% | — |
| ConvNeXt-Tiny U-Net (fine-tuned) | — | 66.53% | 76.63% | 37.04% | 22.20% | — |
| Cellpose-SAM (fine-tuned) | — | 81.49% | 93.59% | 67.92% | 43.12% | 93.12% |
| Cellpose-DINOv3 (fine-tuned) | 0 (303.6M) | 85.32% | 94.49% | 71.61% | 45.27% | 93.68% |
| **NestPose (`OrientedPromptDINOv3`)** | **+0.85M (0.28%)** | **86.00%** | **95.47%** | **73.78%** | **51.03%** | **94.10%** |

*Reference:* Zero-shot Cellpose-SAM achieves 69.63% PQ (24.78% Cross R75); zero-shot Cellpose-DINOv3 achieves 85.13% PQ (34.68% Cross R75); relaxing `flow=0.0` without NestPose drops fine-tuned Cellpose-DINOv3 to 83.64% PQ (45.27% Cross R75, 93.31% Pair F1).

### BBBC010 *C. elegans* (100 OOF wells, amodal `eachworm` GT, 8 matched fine-tuned cross-family baselines)

| Method | Added Params | PQ | RQ | SQ | AP75 | AP90 | Cross R75 | Iso. SQ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| µSAM AIS (fine-tuned) | — | 25.24% | 34.34% | 73.52% | 8.69% | 2.86% | 14.44% | 74.86% |
| Omnipose (fine-tuned, `bact_phase`) | — | 56.95% | 67.98% | 83.78% | 43.26% | 11.67% | 34.60% | 85.64% |
| InstanSeg (fine-tuned) | — | 67.13% | 80.26% | 83.64% | 52.01% | 18.28% | 37.33% | 86.68% |
| Cellpose3 `cyto3` (fine-tuned) | — | 74.22% | 89.20% | 83.21% | 62.42% | 12.27% | 46.87% | 85.02% |
| Mask R-CNN R50-FPN-v2 (amodal) | — | 78.71% | 95.26% | 82.63% | 72.66% | 5.42% | 65.12% | 84.01% |
| ConvNeXt-Tiny U-Net (fine-tuned) | — | 83.56% | 95.81% | 87.22% | 76.06% | 34.17% | 55.31% | 89.53% |
| Cellpose-SAM (fine-tuned) | — | 85.33% | 96.43% | 88.49% | 80.25% | 40.95% | 64.31% | 90.58% |
| Cellpose-DINOv3 (fine-tuned) | 0 | 85.44% | 96.25% | 88.77% | 81.86% | 41.24% | 66.76% | 90.86% |
| **NestPose (`OrientedPromptDINOv3`)** | **+0.85M (0.28%)** | **87.63%** | **97.90%** | **89.51%** | **88.18%** | **45.23%** | **83.38%** | **91.12%** |

*Reference:* Zero-shot Cellpose-SAM achieves 68.80% PQ (39.51% Cross R75); zero-shot Cellpose-DINOv3 achieves 75.64% PQ (52.86% Cross R75); relaxing `flow=0.0` without NestPose drops fine-tuned Cellpose-DINOv3 to 84.46% PQ (67.57% Cross R75).

## Package & Paper Artifacts

- **Core model:** [`src/nestpose/models/oriented_prompt_dino.py`](src/nestpose/models/oriented_prompt_dino.py) (`OrientedPromptDINOv3`, `853,508` trainable params)
- **Archived 4-fold checkpoints & summaries:** `outputs/nestpose_v3_oriented_dino/`
- **Manuscript & tables:** [`docs/paper/manuscript/main.pdf`](docs/paper/manuscript/main.pdf) · [`docs/paper/TABLES.tex`](docs/paper/TABLES.tex) · [`assets/fig1_architecture_v3_editable.pptx`](assets/fig1_architecture_v3_editable.pptx)
- **Interactive amodal diatom GT reviewer:** [`assets/diatom_amodal_gt_reviewer.html`](assets/diatom_amodal_gt_reviewer.html)

## Getting Started

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[test]"
nestpose --help
pytest -q
```

For `Cellpose-DINOv3`, install [DINOv3](https://github.com/facebookresearch/dinov3) and download the [Cellpose checkpoints](https://huggingface.co/mouseland/cellpose-sam).

## License

[MIT](LICENSE). Upstream datasets (`BBBC010`, Broad Institute) and pretrained checkpoints remain subject to their respective licenses.
