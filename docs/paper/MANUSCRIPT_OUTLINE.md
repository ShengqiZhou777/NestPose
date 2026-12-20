# NestPose — Manuscript Blueprint, Target Venues, Abstract, and Evidence Map

## 1. Target Journal Positioning (Audited Scope-Fit Tiers)

> Venue guidance reflects verified scope fit and current evidence boundaries (two separately supervised 4-fold OOF cohorts: 43 fields from 2 *P. tricornutum* reactors and 100 wells from 1 BBBC010 *C. elegans* plate). No editorial decision is implied or predicted.

| Tier | Target Venues | Fit & Rationale | Key Reviewer Requirements |
| :--- | :--- | :--- | :--- |
| **Primary First Target** | ***Bioinformatics*** (Bioimage Informatics) | Best scope match for a focused, reproducible computational bioimaging methods paper centered on **proposal completion vs. quality-ranked duplicate suppression** for crossing elongated organisms, with `ChromaRim` as a bounded organelle companion. | Explicitly address Bioinformatics' methodological novelty bar via P1 controlled ablations (validation-tuned heuristic selector vs. learned `CanonVerify`; native-grid SDF anchor vs. direct canonical unwarp) and a transparent precision–recall operating trade-off. |
| **Alternative Target** | *Patterns*, *Computers in Biology and Medicine*, *PLOS Computational Biology*, *BMC Bioinformatics* | Strong fit for a reproducible bioimage-analysis benchmark and open methodological pipeline highlighting tiling fairness, proposal completion, suppression trade-offs, and bounded organelle rim refinement. | Provide a clean versioned artifact manifest, portable per-image sufficient statistics, and explicit runtime/memory profiling alongside parameter counts. |
| **Conditional / Stretch** | *Medical Image Analysis*, *IEEE TMI*, *Communications Biology* | Require stronger isolated mechanism proof, an overlap-capable external comparator, or independently acquired external batches/biological assays (for *Communications Biology*). Note: Springer Nature restricts generative AI artwork; Fig. 1 must be redrawn as an author-created vector diagram prior to any Nature-family submission. | Acquire an independent frozen-pipeline external batch/reactor (and calibrated biochemical assay if making biological phenotyping claims). |

---

## 2. Candidate Titles (Specific, Bounded, Non-Promotional)

1. **Recommended (*Bioinformatics* / Bioimage Informatics):**  
   *NestPose: Flow-Relaxed Canonical Completion and Quality-Ranked Duplicate Suppression for Crossing Bio-Instance Segmentation*
2. **Dual-Scale Companion Variant:**  
   *Canonical Proposal Completion, Quality-Ranked Suppression, and Native-Resolution Rim Refinement for Crossing and Organelle-Bearing Microorganisms*
3. **Concise Methods Style:**  
   *Completing Flow-Relaxed Proposals and Controlling Duplicate Predictions in Elongated Bio-Instance Segmentation*

---

## 3. Draft Abstract (Audited Numbers, Bounded Scope, Zero Spin)

Flow-based foundation models such as Cellpose 4.2 (`CPDINO`, DINOv3 ViT-L, `303.4M` parameters per branch) perform strongly on isolated cells in brightfield microscopy, yet remain challenged by crossing elongated organisms and narrow pigmented organelles. Relaxing flow-consistency filtering (`flow_threshold = 0.0`) retains additional crossing fragments and split instances, but degrades pooled panoptic quality (PQ) due to duplicate predictions and background false positives (`−1.70 pp` in diatoms; `−0.98 pp` in worms). Here we introduce **NestPose**, a lightweight refinement architecture (`2.84M` core parameters, `0.94%` of one backbone; `3.08M` / `1.02%` including the optional `242.6K` organelle head) operating on 50%-overlap `CPDINO` proposals. Its primary architectural contribution, **CanonInst** (`2.77M` 4-scale ResUNet), completes each flow-relaxed candidate in a PCA-aligned horizontal frame and adds the bilinearly unwarped residual onto an unrotated native-grid signed-distance anchor—outperforming an otherwise identical direct canonical unwarp control (`DirectUnwarp`) on BBBC010 across PQ (`+0.34 pp`, `82/18`, $p_{\text{Holm}}=2.81\times 10^{-6}$), SQ (`+0.41 pp`, `85/15`, $p_{\text{Holm}}=7.96\times 10^{-9}$), AP90 (`+2.18 pp`), crossing R75 (`+3.81 pp`), and isolated-worm SQ (`87/13`, $p=2.27\times 10^{-11}$). Coupled with **CanonVerify** (`64.9K`), which combines quality filtering (`+0.46 pp` over rank-only on debris-rich diatoms) and native-space greedy duplicate suppression (`+0.86 pp` over threshold-only on high-crossing worms) with either amodal overlapping or exclusive `argmax` outputs, NestPose also outperforms single-cue validation-tuned heuristics on diatoms (`+0.12` to `+0.28 pp`, $p_{\text{Holm}}\le 0.012$) while remaining comparable to a validation-tuned composite `Area×CProb` selector (`+0.02` / `+0.06 pp`, n.s.). For organelle-bearing cells, an optional `1×` residual head (**ChromaRim**, `242.6K`) tightens chloroplast foreground logits while holding backbone flows fixed and enforcing a `1-px` eroded core floor. We evaluated NestPose in two separately supervised 4-fold out-of-fold studies: 43 *Phaeodactylum tricornutum* fields from two reactors (`8,962` cells, `9,049` chloroplasts, `1,162` disconnected-crossing cells) and 100 *Caenorhabditis elegans* BBBC010 wells from one plate (`1,407` worms; `367` [`26.1%`] sharing $\ge 10$ pixels across `87` wells). Relative to matched 3,000-step `CPDINO`, NestPose improves pooled cell PQ in *P. tricornutum* from `85.34%` to `86.19%` (`+0.86 pp`, `39/4` fields, $p_{\text{Holm}} = 5.08 \times 10^{-10}$), reducing false positives from `258` to `136` (`−47.3%`) while increasing misses from `252` to `277` and trading extreme crossing recall against the simpler one-to-one decoder (`51.12%` vs `54.30%` Cross R75). Across `8,616` common matched cells, crossing-cell length MAE drops from `42.27` to `30.54 px` (overall MAE `13.45 → 12.53 px`, `−6.8%`; non-crossing MAE `9.35 → 9.97 px`; pooled signed bias `−5.31 → −0.59 px`). `ChromaRim` improves chloroplast PQ by `+1.05 pp` (`82.92% → 83.98%`, `42/1`, $p_{\text{Holm}} = 1.13 \times 10^{-10}$; RQ `94.98% → 94.67%`), AP90 by `+5.80 pp` (`45.61% → 51.41%`, `43/0`), and agreement on a mask-derived integrated blue-channel optical-density proxy by `21.7%` (`3.06% → 2.39%`, `42/1` fields, `7,462` non-border chloroplasts), while complete-system parent–child Pair F1 remains comparable (`93.68%` vs `93.76%`, `+0.08 pp`, $p = 0.500$). On BBBC010 with amodal supervision, the same `2.84M` core improves amodal PQ from `85.44%` to `87.72%` (`+2.28 pp`, `79/21` wells, $p_{\text{Holm}} = 6.29 \times 10^{-12}$), AP75 from `81.86%` to `88.77%` (`+6.91 pp`), and crossing-worm R75 from `66.76%` to `83.38%` (`245 → 306/367`, `41/2/44` wells), where completion recovers all `+61` net crossing hits (`245 → 248 → 306`), quality filtering reduces false positives from `62` to `56` (`−6`), and native-space duplicate suppression removes `29` additional duplicate false positives (`56 → 27`), cutting crossing length and area MAE by `41.1%` and `35.8%` on the `302` common-matched crossing worms (`7.69 → 4.53 px`; `110.6 → 71.1 px²`). Finally, in a pre-registered zero-retuning external test across 7 unseen *P. tricornutum* bioreactors spanning Days 0–2 (`70` fields, `17,438` cells; `59` clean-GT fields with $\le 3\%$ chloroplast leakage), frozen two-module inference transfers crossing-cell recovery across all 6 clean reactors (`+9.65 pp` primary Fold-3 / `+9.25 pp` 4-fold Cross R75, $p_{\text{Holm}}=2.14\times 10^{-6}$; crossing length MAE `47.90 → 28.86 px`) and improves Fold-3 cell PQ (`87.25% → 87.71%`, `+0.46 pp`, `5/1` clean reactors, $p_{\text{Holm}}=2.46\times 10^{-4}$; `5/2` wins across all 7 reactors, rescuing `+1.07 pp` 4-fold PQ over 1-to-1 `CanonInst`), while exposing two clear deployment boundaries: zero-shot `ChromaRim` degrades under cross-day shift (`−1.84 pp` Chl PQ, `0/7` reactors) and fixed suppression thresholds degrade under extreme crowding (`40T-6`, `569` cells/field; 70-field pooled PQ `82.94% → 80.29%`).

---

## 4. Section-by-Section Structure & Figure/Table Map

### Section 1 · Introduction (4 paragraphs)
1. **Biological & imaging context**: Brightfield microscopy enables high-throughput morphological analysis of elongated microorganisms (*P. tricornutum* microalgae and *C. elegans* assays) that frequently cross and, in photosynthetic microbes, contain slender internal organelles.
2. **Core computational challenge (proposal recall vs. duplicate suppression)**: Single-pixel 2D flow fields in foundation models (`Cellpose-SAM`, `CPDINO`) cannot simultaneously encode two crossing trajectories at one pixel, motivating flow-consistency filtering (`flow_threshold = 0.4`) that suppresses false positives at the cost of crossing splits and deletions. Simply relaxing `flow_threshold` to `0.0` exposes additional candidate fragments but degrades PQ (`−1.70 pp` diatoms, `−0.98 pp` worms) through duplicate predictions and background debris. Separately, sub-patch boundary blur on narrow chloroplasts degrades mask-derived optical readouts, while unmatched tile overlap (e.g., 25% vs. 50% tiling) can distort baseline comparisons.
3. **Our approach (`NestPose`)**: A `2.84M` two-module canonical refinement core (`CanonInst` + `CanonVerify`) paired with an optional `242.6K` `1×` organelle rim head (`ChromaRim`). Center the methodological question on **when completing flow-relaxed candidates improves crossing recovery and what quality-ranked suppression costs in precision–recall trade-offs**.
4. **Summary of bounded contributions** mapped strictly to Tables 1–5 and Figs. 1–5.

### Section 2 · Related Work (3 subsections, cleanly separated)
- *2.1 Flow- and distance-based bio-instance segmentation*: Cellpose, Cellpose3, Omnipose, Cellpose-SAM, `CPDINO`, InstanSeg, µSAM (pin exact versions/checkpoints and note BBBC010 Omnipose exposure).
- *2.2 Per-instance mask refinement, quality scoring, and overlapping-instance methods*: Mask R-CNN, Mask Scoring R-CNN (direct precedent for learned IoU prediction), PointRend, HQ-SAM; separately discuss overlapping/worm approaches (PatchPerPix, EmbedSeg, WormSwin) without conflating task regimes or published splits.
- *2.3 Nested cell-organelle assignment & brightfield morphological readouts*: Spatial parent-child assignment and mask-derived optical proxies.

### Section 3 · Methods (Exact Implemented Pipeline, Zero Untraced Claims)
- *3.1 Matched 50%-Overlap `CPDINO` Proposals & Flow Relaxation*: `512×512` native tiles, stride `256`, cosine blending (citing our historical 25%→50% overlap audit that shrank an earlier Gate-Only lead from `2.24` to `0.14 pp`, and Fold-4 75% check `ΔPQ = +0.017 pp, p=1.0`). State exact per-fold validation-selected backbone budgets (`3000/1200/2400/3000` diatom cell; `3000/1800/2400/1800` worm `CPDINO`).
- *3.2 Module 1 — `CanonInst` (`2.77M`, widths `24/48/96/160`)*:
  - 9-plane PCA canonical input: 3 intensity/brightfield channels, proposal mask, SDF, neighbor-mask context cue, centered logit, 2 co-rotated flow planes.
  - Canonical frame sizes: `128×384` (diatoms); train-only ≥99% partial-prompt coverage selector on BBBC010 yielding `128×256` (Folds 1/4) and `160×288` (Folds 2/3), covering `184/184` partial prompts and `3,328/3,332` all positive prompts.
  - Balanced real + synthetic training mix (`25–70%` axial cuts + neighbor bleed; diatom noise draws `2.0%–3.0%` of training samples).
  - Native-grid SDF residual anchor: `logit_native = sdf_anchor_native + bilinear_unwarp(residual_canon)` (tested directly against `DirectUnwarp` in Table 5 / P1-B).
- *3.3 Module 2 — `CanonVerify` (`64.9K` Quality Head + Native-Space Greedy Suppression)*:
  - Quality head takes 160 global bottleneck features + 24 mask-pooled decoder features + 4 proposal statistics (`log area`, `mean logit`, `flow error`, `mean inside prob`), trained via SmoothL1 ($\beta=0.1$) against detached best native-GT IoU (`0.0` for designated background noise).
  - Thresholding ($q_i \ge \tau_q$) followed by quality-ranked greedy duplicate suppression in **native space** (suppressing lower-ranked candidate $j$ if native $\text{IoU}(m_i, m_j) \ge \tau_{\text{iou}}$ or $|m_i \cap m_j|/|m_j| \ge \tau_{\text{cov}}$).
  - Post-selection output fork: **Amodal** overlapping masks or **Exclusive** per-pixel `argmax` (subject to probability $\ge 0.5$).
  - Validation-before-test locking protocol (`all_locked.json` UTC receipts & SHA-256 digests; plus explicit disclosure of prior exploratory OOF analyses on both cohorts).
- *3.4 Optional Companion Head — `ChromaRim` (`242.6K` `1×` Residual U-Net)*:
  - 12-channel native input (RGB, Sobel edge, local-contrast cues + frozen `CPDINO` outputs) refining foreground logits with frozen flows and a `1-px` radius disk-eroded core floor prior to flow integration.
- *3.5 Evaluation Metrics, Pairing, & Statistical Protocol*:
  - Exact definitions of pooled `PQ`/`RQ`/`SQ` (IoU ≥ 0.50 Hungarian matching), single-operating-point image-mean `AP50/75/90`, operational crossing definitions (`≥2` 8-connected components on exclusive diatom GT vs `≥10` shared pixels union on amodal BBBC010 GT), and max positive pixel-overlap pairing (`9,023` GT edges).
  - 10,000 paired stratified image bootstrap resamples (`seed=20261214`, fold×reactor for diatoms, fold×control for worms), two-sided paired Wilcoxon signed-rank tests, and explicit Holm multiplicity families (`H6` diatom two-module, `H12` diatom `v2`/Rim, `H3` BBBC010 amodal PQ/RQ/SQ), plus conditional interpretation acknowledging 2 reactors / 1 plate clustering.

### Section 4 · Results (Mapped Cleanly to Tables 1–5 & Figs. 2–5)
- *4.1 Within-Dataset *P. tricornutum* Benchmark & Protocol Fairness* → **Table 1**, **Fig. 2** (`assets/qualitative_comparison.png`, updated to `Two-Module Full + ChromaRim` + failure case).
- *4.2 BBBC010 *C. elegans* Benchmark & Inference-Path Stage Decomposition* → **Table 2**, **Fig. 5** (`assets/fig5_bbbc010_generalization.png`).
- *4.3 Controlled Mechanism Ablations (P1-A Selector Control, P1-B Native-Anchor Control, Operating Trade-offs, & Negative Ablations)* → **Table 3**, **Table 5** (`outputs/p1_ablations/`), **Fig. 4B**.
- *4.4 Downstream Length Error Structure & Mask-Derived Organelle Optical-Density Agreement* → **Table 4**, **Fig. 4A/C/D** (`assets/fig4_downstream_fidelity.png`).

### Section 5 · Discussion & Limitations (Transparent & Reviewer-Proof)
1. **Proposal completion vs. suppression across regimes**: On BBBC010, completion recovers all `+61` crossing hits (`245 → 306`) while quality-ranked suppression removes `29` duplicate FPs (`62 → 27`) at zero hit loss; on debris-rich *P. tricornutum*, `CanonVerify` cuts FPs by `47.3%` (`258 → 136`) and wins global PQ (`86.19%`), at the honest cost of `+25` missed cells vs `C0` and `−37` crossing hits vs 1-to-1 `CanonInst`.
2. **Honest measurement boundaries**: Explain why pooled signed length bias (`−88.8%`) reflects partial cancellation between crossing recovery (`MAE 42.27 → 30.54 px`) and modest non-crossing overestimation (`9.35 → 9.97 px`), why mask-derived blue OD agreement is an image-derived proxy rather than an independent biochemical assay, and why complete-system Pair F1 (`93.68% → 93.76%`, $p=0.500$) shows no significant system-level gain despite `ChromaRim` contour sharpening (`+5.80 pp` AP90, `−0.31 pp` RQ).
3. **Negative findings**: `PCA (128×384)` vs `Axis (320×320)` showed negligible PQ difference (`+0.032 pp`, $p=0.663$); `TwinGate` yielded zero net exact 2-chloroplast gain (`22/189`) and +2 false splits; closely apposed dividing twin chloroplasts (`20/189` in complete systems) remain open.
4. **Explicit study-design limitations**: Separate within-dataset supervised fitting (not zero-shot transfer); 2 reactors / 1 plate sampling units (no between-plate variance); prior exploratory OOF exposure prior to final two-module locking; unknown upstream `CPDINO`/`Cellpose-SAM` pretraining exposure on public BBBC010; need for prospective frozen-pipeline validation on independently acquired batches/reactors.

---

## 5. Figure Inventory & Exact Provenance

| Figure | File | Role | Status |
| :--- | :--- | :--- | :--- |
| **Fig. 1** | `assets/fig1_architecture_vector.{pdf,svg,png}` (`assets/fig1_architecture_editable.pptx`) | Author-controlled 100% native editable vector NestPose architecture (347 native shapes, real `40T-3-17` & `C16` microscopy crops, zero AI artwork, lossless PDF/SVG export, `docs/paper/scripts/fig1_architecture_vector.py`) | Verified 300 dpi (0 overlaps, journal-width QA passed) |
| **Fig. 2** | `assets/qualitative_comparison.png` | Post hoc selected *P. tricornutum* OOF comparison rendered strictly from saved `Two-Module Full + ChromaRim` masks (`40T-3-17`, `40T-3-6`, `40T-2-30` successes + `40T-3-1` ID 353 honest `Full` miss) | Verified 300 dpi (`docs/paper/fig2_qualitative_meta.json`) |
| **Fig. 4** | `assets/fig4_downstream_fidelity.png` | *P. tricornutum* 43-OOF cell length error structure (`8,616` common cells: MAE, subgroup, & bidirectional tails), 2-module + P1-A validation-tuned selector ablations, and mask-derived chloroplast blue OD (`−21.7%`, `42/1`), saturation (`−20.0%`), & area (`−18.1%`) across `7,462` non-border chloroplasts | Verified 300 dpi (`docs/paper/fig4_downstream_metrics.json`) |
| **Fig. 5** | `assets/fig5_bbbc010_generalization.png` | BBBC010 *C. elegans* 100-OOF 7-arm quantitative ablation including P1-B `DirectUnwarp` control (`+0.34 pp` PQ, `+3.81 pp` Cross R75), `302` common-matched crossing MAE sensitivity, and post hoc selected crossing rescues (`C16`, `A11`) | Verified 300 dpi (`docs/paper/fig5_bbbc010_roi_meta.json`) |

---

## 6. Author Decisions Needed Before Submission (`AUTHOR_INPUT_NEEDED`)

1. `AUTHOR_INPUT_NEEDED`: Confirm target journal (`Bioinformatics` recommended first target) and LaTeX template.
2. `AUTHOR_INPUT_NEEDED`: Confirm authorship, affiliations, funding, publication rights for the *P. tricornutum* images/annotations, annotation/adjudication procedure, and public release plan for the frozen research pipeline and per-field sufficient statistics.
3. `AUTHOR_INPUT_NEEDED`: Review `assets/fig1_architecture_editable.pptx` in desktop PowerPoint if any final stylistic tweak is desired before compiling the journal PDF (author-controlled vector PDF/SVG is already publication-ready).
