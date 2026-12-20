# NestPose | Claim and evidence check

**Mode** — Full CCF integrity audit of the English Bioimage Informatics working paper, including claim scope, numerical transcription, references, figure provenance and layout. It documents drafting and verification only. No submission or independent experimental replication was undertaken.

## Scope and inputs

Repository-relative paths below refer to checkout `bfc4c02228aa516b7a88d89dfc9a568ba12d2e33`. M records its earlier generation head, `cdbcd7f22ea367ee5ab6b7ca265e373d3cd0de10`. The numerical contract is `docs/paper/TABLES.tex`, backed by `docs/paper/MANUSCRIPT_OUTLINE.md` (O), `docs/BENCHMARKS.md` (B), `docs/REPRODUCIBILITY.md` (R), `docs/paper/ARTIFACT_MANIFEST.json` (M), the three figure JSON files, and the two external reports below. These take precedence over older exploratory descriptions.

- **Artifacts checked** — The 78 path/size/digest entries of M include the tracked source documents and figures, portable metadata, campaign outputs and retained checkpoints. The SHA-256 of M is `76a8ee79640e8f1322fdb97387ed5e4e74fec207384c5929e168f4e9a5f3d15b`.
- **Deliverables** — `main.tex`, `references.bib`, `main.pdf`, `Makefile` and this record under `docs/paper/manuscript/`. The figures are original relative links. No files were uploaded. No models were changed, predictions generated or new hypotheses tested.
- The named inputs are sufficient for a research draft. There is no project `ccfa.yaml` at the manuscript or repository root. No human authorship, funding award, conflict declaration, public archive or submission status is inferred.

## Claim-evidence matrix

The introduction moves from pixel ambiguity to proposal selection, then to measurement consequences. Methods trace the proposal, completion, selection and optional organelle paths in Fig. 1. Results separate the image cohorts, controlled tests, measurement subsets and frozen transfer. Discussion interprets the same evidence. The abstract uses only the bounded results below.

|Claim or section|Evidence and numerical checks|Status and limit|
|---|---|---|
|§1, §§2.1–2.2, Tables 1–2|O §§3–4, R §§2–4, M datasets, B §§1–2 and last paragraph. Batch 1 has 43/58 fields from two Day-4 reactors. BBBC010 has 100 wells from one plate. Separate four-fold fits. The historical Gate-Only lead contracted from 2.24 to 0.14 pp after tiling was matched.|Supported. Adapter rankings depend on protocol. The two supervised experiments do not test transfer between organisms.|
|§§2.3–2.5, Fig. 1|O §4, B §§1–3, R §§2–4. Decoder plus quality head 2.84M, optional rim head 242.6K. Also checked the two-module design files, native back-projection, quality target, greedy order and P1-A scoring code.|Supported. The unrotated anchor is added after interpolating the residual. Directional coverage divides by the pending mask area. Schematic quality scores are illustrative.|
|§2.6, Tables 1–6|B opening conventions and §§1–4, R §§3–5, run receipts, `src/nestpose/metrics/instances.py`. Image-based inference with pooled point estimates, separate Holm families and paired percentile intervals.|Supported conditional on sampled groups. Fields and wells do not replace reactor or plate replication.|
|§3.1, Tables 1 and 3, Fig. 2|B §1 and Table sources. Cell PQ 85.34% to 86.19%, FP 258 to 136, FN 252 to 277. Crossing hits 526, 631 and 594 for C0, one-to-one and Full. Remove the six original pilot validation fields for the 37-field sensitivity.|Supported. Full versus one-to-one PQ interval crosses zero. A missed object appears in row D.|
|§3.2, Table 2, Fig. 4|B §2 and worm metadata. C0, Flow0, all completions, cutoff and suppression give 245, 248, 306, 306, 306 hits and 30, 77, 62, 56, 27 FP. The one-to-one row is a separate model. Each arm's matched set differs from the 302 shared worms in 85 wells.|Supported. By completion the net gain is 61 hits, of which three were already present at Flow0. Counts do not establish unchanged identities.|
|§3.3, Table 5, Figs. 3–4|B §3 and P1 records. NativeAnchor minus DirectUnwarp yields +0.34 pp PQ, +0.41 pp SQ, −0.07 pp RQ. Common length comparison uses 334 worms. Full versus tuned AreaCProb yields +0.02 and +0.06 pp with nominal p of 0.510 and 0.953.|Supported. No general superiority to composite selection or formal equivalence. The controlled anchor experiment is on worms.|
|§3.4, Table 4, Fig. 3|B §1, `docs/paper/fig4_downstream_metrics.json`. The 8,616 common cells include 1,072 crossing and 7,544 non-crossing. Chloroplast errors are means of field medians over 7,462 common non-border objects. Own-branch Pair F1 93.68% to 93.76% differs from fixed-Rim 93.34% to 93.76%.|Supported. Length gains are conditional on matching. OD is same-image agreement with human masks. No pigment assay or established overall pairing gain.|
|§3.5, Table 6|B §4, R §§3–5 and `outputs/external_batch2_70fields/REPORT.md` (E) §§1–4. Primary Fold 3 on 59 fields gives +9.65 pp cross R75 and +0.46 pp PQ. Four-model mean gives +9.25 pp cross R75, +0.065 pp PQ versus C0 and +1.07 pp PQ versus one-to-one. All 70 fields give 82.94% to 80.29% PQ.|Supported for current frozen models. Prior pilot use applies to all 70 fields. The 0/7 chloroplast result is for the four-model mean, whereas Fold 3 was 1/7.|
|§§3.5–4, follow-up|B §4, E §§2–4 and `outputs/nestpose_v21_scalenorm/REPORT.md` (V) lines 3–9, 95–115, 144–165, 206–220 and 316–376. The v2.1 design followed the Batch 2 diagnosis, with fitting and locking on Batch 1. Clean cross R75 43.53%, all-field PQ 79.85%.|Supported as a follow-up. No independent confirmation of v2.1. A changed effective point-spread function is a possible mechanism only.|
|§4, negative findings|B §1. PCA versus Axis +0.032 pp, p = 0.663. TwinGate 22/189 in its own comparison and two added false splits. Both complete systems recovered 20/189 exact two-child parents.|Supported. Separate comparators and denominators are retained.|

## Numeric consistency findings

**2026-12-16 UTC · verified user material and local checks.** Each table was parsed from the final TeX, with separate handling of signed differences, SDs, significance values and win/loss/tie counts. The 56 displayed rows include contrasts, count summaries and the two parts of Table 5. All **510/510 numeric values** in the bodies agree with the same signed, displayed values in `docs/paper/TABLES.tex`. A second check matched the same 510 numbers to CSV/JSON values or quantities calculated from them, with a tolerance of half the last displayed unit. Dashes and reference labels were checked separately. The count excludes row names, sample sizes in labels, protocol cells, captions, notes and prose. Those were checked against the sources in the matrix and below.

For the following paths, D is `outputs/nestpose_v2_4fold/`, W is `outputs/bbbc010_generalization/`, P is `outputs/p1_ablations/` and E and V use the directories containing the reports defined above.

|Table|Body values|Source within the repository and specific checks|
|---|---:|---|
|1|65|`TABLES.tex` lines 23–36. D `summary_43oof.json` external adapters, `outputs/overlap50_audit/summary_43oof.json` SAM, D `master_43.csv` for CP1200, C0 and v2, and D `two_module/ablation.csv` for Full. Both Rim systems share the same chloroplast scores.|
|2|120|Lines 52–66. W `master_100oof.csv` and `two_module/{ablation_100oof,contrasts_100oof}.csv`, using amodal GT. Checked the last two rows including all ties, the separate exclusive-reference sensitivity, the 302 common crossing matches and the H3 values. Stage counts came from `two_module/summary_100oof.json`, key `diagnostic_amodal_stages`, using predicted count minus TP50 and crossing TP75.|
|3|84|Lines 82–90. D `two_module/{ablation,contrasts}.csv`. Both endpoints of the 37-field row are shown separately. Merge and split are separate columns. The fixed heuristic uses the raw proposal logit divided by source area, without a quality cutoff, per `two_module/transfer.py` line 42 and `design.json`.|
|4|48|Lines 107–119. D `two_module/matched_lengths.csv` and `docs/paper/fig4_downstream_metrics.json`. Rebuilt the five-way intersection by field and reference ID, then recalculated the seven length rows, including strict tails, medians and field directions. Re-averaged all 43 field medians for each of three organelle readouts and counted wins. The 346 excluded cells include 90 crossing cells.|
|5A|37|Lines 136–138 and 151–152. P `p1b_anchor_control/{ablation_100oof,contrasts_100oof}.csv`, amodal predictions and GT. The reported −0.86 px is the full-precision difference on 334 matched crossing worms. Its denominator differs from Table 2.|
|5B|68|Lines 143–153. P `p1a_selector_control/{diatom_43oof,bbbc010_100oof,diatom_contrasts,bbbc010_contrasts}.csv`. The worm column gives selector minus Full. Diatom notes use Full minus selector. AreaCProb is mean probability times log(1 + area) in P `selector.py`, lines 42–44. The two reported p values versus AreaCProb are nominal.|
|6|88|Lines 170–183. E `cohort_summary.csv`, `per_reactor.csv` and `contrasts.csv`. Recomputed four-model means and sample SDs from individual fold estimates. Checked Fold 3 field and reactor counts and adjusted p values for PQ, crossing R75 and crossing MAE. V `batch2_cohort_summary.csv` confirms the separate v2.1 comparison.|

### Independent arithmetic and interpretation

- With NumPy 2.2.6, re-pooled field numerators and denominators from D `field_scores.json` and `two_module/field_scores.json`. Used the archived field order, sorted fold × reactor strata, paired sampling with replacement, 10,000 draws and seed 20261214. Computed two-sided signed-rank probabilities from the exact subset-sum distribution for these four comparisons after rounding paired differences to 12 decimals, dropping zeros and checking that the remaining absolute differences were untied. No other confidence intervals or tests were regenerated.
- The complete-system Pair F1 numerator uses twice 8,384 correct C0 links or twice 8,368 correct Full links. Denominators use 9,023 reference links plus 8,876 or 8,826 predictions. Recalculation gave **+0.083145 pp**, 95% CI [−0.169463, +0.345303], 20/18/5 and nominal p = 0.499808. With Rim held fixed the estimates were **+0.421335 pp**, [0.223140, 0.626859], 27/9/7 and p = 0.000764. This explains the two C0 scores.
- Full minus C0 cell PQ was +0.855443 pp, [0.646457, 1.076548], 39/4/0. Full minus one-to-one was +0.173408 pp, [−0.011471, 0.362459], 28/15/0, nominal p = 0.072733. Differences such as +0.86 pp or the +1.05 pp organelle PQ change were computed before rounding the scores.
- The four fits have overlapping training sets and were assessed on the same external fields. The 59-field mean Full minus C0 cell PQ difference was +0.065013 pp, [−0.178971, +0.316105]. Its small size and uncertain sign are visible in §3.5. The 6/0 reactor result refers to crossing R75 on the 59 eligible fields. Across all seven reactors the four-model counts are 6/1 for crossing R75, 5/2 for cell PQ and 0/7 for chloroplast PQ. Rates are pooled within each model before averaging. High-density 40T-6 contributes 5,686 cells, so the direction of pooled PQ can differ from the majority of reactors.
- **Two reporting exceptions in §3.5.** B lines 140–141 round the three-decimal estimates printed in E lines 41 and 58. Full minus one-to-one cell PQ is +1.0646279337 pp in the CSV, +1.065 in E and **+1.07** in B. Chl PQ relative to C0 is −1.8346453924 pp, −1.835 in E and **−1.84** in B. Direct rounding of the CSV to two decimals gives +1.06 and −1.83. The text follows the requested B convention and identifies the intermediate rounding. The former contrast changes both the proposal source and selection strategy. P1-A isolates selection.
- **Precision in §2.6.** The maximum in E `parity_check.json` is 0.013222548515379184 pp on Full.cell. The displayed bound ≤0.0132 pp applies only at four decimals. The five instance counts agree, with nonzero pixel differences. The parity check used one field. The 0.69× linear size proxy in §4 uses √(2,084 / 4,367) and √(2,084 / 4,402), the square roots of the ratios to the two Batch 1 median areas. It is unrelated to the optical magnification setting.
- **Bypass denominator.** B line 142 quotes 11.8% for dense external candidates without defining the pool. This is not reproduced by the named groups in V `summary.json`, key `candidate_diagnostics`. Across the four fitted models, the 70-field group has 6,993 bypasses in 81,552 candidate evaluations and 40T-6 has 1,466 in 30,807. Section 4 instead uses the explicit Fold 3 row in V line 220 for 40T-6, with 587 of 7,321 qualifying, 40 rejected by the quality cutoff and 547 retained unchanged. The count reaching the scale cap, 39/40, covers all four models on ten fields. A bypass sets the residual to zero and still incurs a quality check.
- **Statistical families.** Separate H3 families cover PQ/RQ/SQ for amodal Full versus C0 and NativeAnchor versus DirectUnwarp. H6 covers PQ/RQ/crossing R75 for Full versus C0 and Full versus the fixed heuristic per diatom cohort. H7 covers six Full-versus-selector PQ contrasts plus RankOnly versus ThreshOnly per dataset. The original H12 covers v2 versus both C0 and CP1200 on cell PQ, Chl PQ, crossing R75 and Chl AP90, PCA versus axis on cell PQ and crossing R75, and Twin versus v2 on exact count and Pair F1 (D `summary_43oof.json`, `design.primary_family`). That v2 arm is one-to-one with Rim. E uses all defined contrasts per cohort and model. The field-level signed-rank test and pooled bootstrap estimate have different weighting.

### Splits, locks and reproducibility

- All 78 entries in M passed file-existence, byte-count and SHA-256 checks (213,331,262 bytes, 23 marked tracked and 55 marked untracked). The top-level digest maps in the three figure metadata files contributed 5, 17 and 13 passing checks. All 24 repository-relative output digests for Fig. 2 and all six for Fig. 4 passed. There were **123 distinct verified files** after deduplication. The 39 dataset-relative ROI digest references point to separate raw-image or annotation roots outside this mount. Their values remain recorded in the metadata. These raw files were not re-hashed or re-segmented here.
- Re-read `outputs/clean_benchmark/folds/fold-{1,2,3,4}.json`, W `splits_4fold.json` and E `protocol_lock.json`. Each field or well appears exactly once in the four test partitions. All 43 fields met the ≤3% leakage criterion. Verified 19/24 reactor counts and 52/48 control counts. Checked each Batch 1 split digest against E, then compared the ID, working hash, original hash as listed and reactor sets to all 70 Batch 2 records. All four intersections were empty for each fold. All 70 flags were true for historical pilot use. Reapplying leakage ≤3% gave 59 fields from six reactors. The 60-field set omitting only 40T-6 is a different sensitivity analysis.
- **UTC order.** Checked the four individual fold selections against each all-fold lock, 16 selected checkpoint digests against M, the diatom first-read hashes, worm and P1 timestamp receipts against the corresponding all-fold SHA-256 values, and the external parity digest and locked model records. External and v2.1 event times after locking are taken from E line 185 and V lines 370–376. These checks do not make the previously explored cohorts pristine.

|Campaign and receipt|Lock in UTC|First subsequent access in UTC|Check|
|---|---|---|---|
|W `two_module/all_locked.json` and `lock_timestamps.json`|2026-12-15 23:50:25.844293|23:50:30.838836|Before first test read|
|D `two_module/all_locked.json` and `fold-*/first_test_read.json`|2026-12-16 01:18:16.250034|01:18:29.655134|Before earliest of four reads|
|P `all_locked.json` and `p1b_anchor_control/lock_timestamps.json`|2026-12-16 03:15:40.513254|03:15:53.016098|Both selector cohorts and the direct control locked|
|E `protocol_lock.json`|2026-12-16 06:28:23.145556|06:28:34|Local pre-registration. Predictions sealed 07:25:06, scoring started 07:36:05|
|V `all_locked.json` and report|2026-12-16 10:39:14.151021|10:42:30.270192 OOF, 10:46:39.456866 external|Sealed 12:28:07.325111, scored from 12:28:14.725256|

The core selects on amodal validation PQ for worms and exclusive PQ for diatoms. In fold order, (quality, IoU, coverage) triples are (0.50, 0.45, 0.55), (0.60, 0.45, 0.65), (0.60, 0.35, 0.65), (0.45, 0.45, 0.65) for worms and (0.65, 0.45, 0.65), (0.65, 0.45, 0.65), (0.60, 0.35, 0.55), (0.50, 0.45, 0.65) for diatoms. The highest inner diatom PQ was 0.88471846 in Fold 3. D `assemble.py` lines 36–49 and `two_module/data.py` lines 114–124 give the positive-inside native anchor 3.5 × clip(signed Euclidean distance / 6, −1, 1) and bilinear residual projection. W `two_module/network.py` supplies the joint loss and score. R §§2 and 4 supply software, peak memory and timings. Fold-specific diatom background fractions from D `two_module/fold-*/train.json` were 3.041%, 2.343%, 1.954% and 2.654% of all draws over 25 epochs, giving 2.0–3.0% at one decimal. No training, inference, checkpoint loading or GPU benchmarks were run for this manuscript.

## Citation metadata findings

**22 unique BibTeX items verified on 2026-12-16.** The 21 requested works are present, plus CellProfiler for the measurement context. The file has 11 journal entries, seven proceedings entries, one book and three explicitly labelled preprints. Nineteen distinct DOIs are recorded, all represented by links in the PDF. The preprint records are the specified editions. The check makes no priority claim about later versions. Full author lists remain in BibTeX. Lists with more than three authors display the first three and “et al.” in the PDF.

## Citation-context findings

Each row gives a record used for the metadata check and the claim the citation supports. No external paper supplies the NestPose benchmark scores.

|Key|Verified record|Scope in manuscript|
|---|---|---|
|`stringer2021`|[Cellpose, Nature Methods 18, 100–106](https://pubmed.ncbi.nlm.nih.gov/33318659/)|Pixel flow and grouping. Journal issue year 2021.|
|`stringer2025`|[Cellpose3, Nature Methods 22, 592–599](https://pubmed.ncbi.nlm.nih.gov/39939718/)|Restoration for segmentation.|
|`pachitariu2025`|[Cellpose-SAM, bioRxiv](https://www.biorxiv.org/content/10.1101/2025.04.28.651001v1.full)|Pretrained representation within Cellpose. The local v2 checkpoint is a separate implementation detail.|
|`simeoni2025`|[DINOv3, arXiv](https://arxiv.org/abs/2508.10104) and [Meta AI](https://ai.meta.com/research/publications/dinov3/)|Encoder family. CPDINO version and parameter count come from R and B.|
|`cutler2022`|[Omnipose, Nature Methods 19, 1438–1448](https://pubmed.ncbi.nlm.nih.gov/36253643/)|Distance-based segmentation. The worm-model exposure decision also uses the [pretrained model documentation](https://omnipose.readthedocs.io/).|
|`archit2025`|[Segment Anything for Microscopy, Nature Methods 22, 579–591](https://pubmed.ncbi.nlm.nih.gov/39939717/)|Microscopy SAM and automatic instance segmentation.|
|`goldsborough2024`|[InstanSeg, arXiv](https://arxiv.org/abs/2408.15954)|Embedding-based grouping. The second author is Ben Philps in the archive record.|
|`liu2022`|[ConvNeXt paper](https://openaccess.thecvf.com/content/CVPR2022/papers/Liu_A_ConvNet_for_the_2020s_CVPR_2022_paper.pdf) and [CVPR record](https://dblp.org/rec/conf/cvpr/0003MWFDX22.html)|Backbone of the local U-Net comparator.|
|`he2017`|[Mask R-CNN paper](https://openaccess.thecvf.com/content_ICCV_2017/papers/He_Mask_R-CNN_ICCV_2017_paper.pdf) and [ICCV record](https://dblp.org/rec/conf/iccv/HeGDG17.html)|Proposal-conditioned masks.|
|`huang2019`|[Mask Scoring R-CNN paper](https://openaccess.thecvf.com/content_CVPR_2019/papers/Huang_Mask_Scoring_R-CNN_CVPR_2019_paper.pdf) and [CVPR record](https://dblp.org/rec/conf/cvpr/HuangHGHW19.html)|Direct precedent for learned mask-IoU scoring.|
|`kirillov2020`|[PointRend paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Kirillov_PointRend_Image_Segmentation_As_Rendering_CVPR_2020_paper.pdf) and [CVPR record](https://dblp.org/rec/conf/cvpr/KirillovWHG20.html)|Point-based refinement of spatial details.|
|`ke2023`|[HQ-SAM, NeurIPS 36, 29914–29934](https://proceedings.neurips.cc/paper_files/paper/2023/hash/5f828e38160f31935cfe9f67503ad17c-Abstract-Conference.html)|Fine mask detail. Page range from proceedings metadata.|
|`mais2020`|[PatchPerPix, ECCV, LNCS 12370](https://link.springer.com/chapter/10.1007/978-3-030-58595-2_18) and [institutional record](https://edoc.mdc-berlin.de/id/eprint/19747/)|Local patch assembly for overlaps.|
|`lalit2022`|[EmbedSeg, Medical Image Analysis 81, 102523](https://pubmed.ncbi.nlm.nih.gov/35926335/)|Embedding-based segmentation of biomedical images.|
|`deserno2023`|[WormSwin, Scientific Reports 13, 11021](https://pubmed.ncbi.nlm.nih.gov/37419938/)|Overlapping and occluded worm outlines. No published score compared across splits.|
|`ljosa2012`|[Broad collection, Nature Methods 9, 637](https://pubmed.ncbi.nlm.nih.gov/22743765/)|Provenance of the collection.|
|`wahlby2012`|[Worm assay toolbox, Nature Methods 9, 714–716](https://pubmed.ncbi.nlm.nih.gov/22522656/) and [BBBC010 dataset](https://bbbc.broadinstitute.org/BBBC010)|Assay and data source. The local W2 choice follows the recorded TIFF and registration checks.|
|`kirillov2019`|[Panoptic segmentation paper](https://openaccess.thecvf.com/content_CVPR_2019/papers/Kirillov_Panoptic_Segmentation_CVPR_2019_paper.pdf) and [CVPR record](https://dblp.org/rec/conf/cvpr/KirillovHGRD19.html)|PQ decomposition. The Hungarian rule at inclusive 0.50 IoU is explicitly a local adaptation.|
|`holm1979`|[Scandinavian Journal of Statistics 6, issue 2](https://www.jstor.org/stable/i412579) and [article 4615733](https://www.jstor.org/stable/4615733)|Sequential multiple testing. The families are project-specific.|
|`wilcoxon1945`|[Biometrics Bulletin 1, issue 6](https://www.jstor.org/stable/i350470) and [article 3001968](https://www.jstor.org/stable/3001968)|Paired signed ranks.|
|`efron1993`|[First-edition publication and copyright page](https://www.cmat.edu.uy/~mordecki/seminario/seminario1.pdf#page=2)|Bootstrap principles. The 1993 Chapman & Hall edition has ISBN 0-412-04231-2. The strata and seed are local choices.|
|`carpenter2006`|[CellProfiler, Genome Biology 7, R100](https://pubmed.ncbi.nlm.nih.gov/17076895/)|Image-based phenotype measurement. The blue-channel OD proxy is defined in this study.|

Conference editions can have different pagination. Author order and titles were checked with the conference papers. IEEE page ranges use the edition linked to the DOI, including ICCV 2017 pp. 2980–2988 for Mask R-CNN and CVPR 2022 pp. 11966–11976 for ConvNeXt. No DOI was inferred for the NeurIPS, Holm or 1993 book records.


## Build and quality checks

**Final cold build: 2026-12-16 14:43:57 UTC**, as dated by the PDF. From the repository root, the reproducible entry point is

```sh
make -C docs/paper/manuscript qa
```

The build used `/data/texlive/2026/bin/x86_64-linux/latexmk` 4.87 with `-norc -pdf -bibtex -interaction=nonstopmode -halt-on-error -file-line-error` and a fresh temporary output directory. The command trace shows three runs of `/data/texlive/2026/bin/x86_64-linux/pdflatex` with shell escape disabled and two runs of `/data/texlive/2026/bin/x86_64-linux/bibtex`. Although the specified directory is named 2026, the binaries identify themselves as pdfTeX 3.141592653-2.6-1.40.28 and BibTeX 0.99d, both TeX Live 2025. The preloaded pdflatex format reports 2026.2.23. No alternative installation was used.

The source uses the installed `oup-authoring-template` 1.2 (2025-11-17), traditional large layout, web links and author–year citations with `natbib` 8.31b and `oup-abbrvnat.bst`. The running heads identify the document as a research draft. Production metadata are omitted. The custom layout uses balanced two-column text around in-place full-width figures and tables. The logged text width is 506.45905 TeX pt (178 mm), with two 86 mm columns and a 6 mm gutter. The text height is 691.5 TeX pt.

|Final check|Observed result|
|---|---|
|Build diagnostics|`/tmp/nestpose-manuscript.SoHYybrp/` contains the transient `latexmk.txt`, `main.log`, `main.blg`, `main.aux`, `main.bbl`, `text.txt` and bounding boxes in `xy.xml`. The final PDF in the manuscript directory is byte-identical to the build output. A new invocation uses a new build directory.|
|Final LaTeX pass|0 errors, 0 warnings, 0 missing characters, 0 undefined or multiply defined labels, 0 missing citations, 0 underfull boxes, 0 overfull horizontal or vertical boxes and therefore 0 overfull hboxes above 10 pt. Counts apply to the converged pass.|
|BibTeX and links|0 BibTeX warnings or errors. The same 22 keys occur in source citations, database records, auxiliary citations, auxiliary bibliography labels, printed bibliography items and PDF citation destinations. All 22 destinations are on page 7. All 19 distinct DOI links occur in the PDF.|
|PDF and extracted text|PDF 1.7, 7 pages, 595.276 × 782.362 PDF points, 5,298,004 bytes. All 21 font entries are embedded. No literal `??` or Unicode replacement character in `pdftotext -layout` output. Exactly five author input fields.|
|Abstract|270 words excluding headings, 277 including headings. Counted by whitespace after retaining the visible link and scientific names and removing formatting commands between the abstract markers.|
|Tree hygiene|Only the five named deliverables in the manuscript directory. Temporary files and page renders reside outside the checkout. No changes to source assets, experimental outputs, datasets or weights.|

### Object references and figure provenance

Checked every `\ref` against its `\label`, the numbered auxiliary entry and the page of the PDF destination. Each row below passed. Source lines refer to the delivered `main.tex`. Multiple callouts in one line are shown explicitly. Equations (1) and (2) have separate destinations on page 2 and are explained in place.

|Object|Key|Label line|Callout lines|PDF page|Content or linked file|
|---|---|---:|---|---:|---|
|Fig. 1|`fig:architecture`|158|140|2|`../../../assets/fig1_architecture_vector.pdf`, included at line 156|
|Fig. 2|`fig:diatom`|269|294|4|`../../../assets/qualitative_comparison.png`, line 267|
|Fig. 3|`fig:downstream`|306|294|5|`../../../assets/fig4_downstream_fidelity.png`, line 304|
|Fig. 4|`fig:worms`|349|297|6|`../../../assets/fig5_bbbc010_generalization.png`, line 347|
|Table 1|`tab:pt_benchmark`|210|235 twice|3|Diatom benchmark and own-branch Pair F1|
|Table 2|`tab:bbbc010`|242|235, 297|3|Amodal worm benchmark, common-match comparison and sensitivity|
|Table 3|`tab:pt_ablation`|274|237|4|Diatom operating points and 37-field sensitivity|
|Table 4|`tab:downstream`|323|294, 316|5|Length, optical density, saturation and area|
|Table 5|`tab:p1_controls`|354|311|6|P1-B and P1-A controls|
|Table 6|`tab:external_batch2`|395|388|7|59 eligible fields and all 70 Batch 2 fields|

- **Fig. 1.** The author-controlled PDF was embedded directly. The drawing and labels stay vector. The two microscopy insets, C16 and 40T-3-17, have effective resolutions of 307 and 466 ppi. The displayed 0.96, 0.93 and 0.27 are schematic scores. No metric was inferred from them.
- **Fig. 2.** `docs/paper/fig2_qualitative_meta.json` links row A to 40T-3-17, cells 183 and 135, row B to 40T-3-6, cell 243, row C to 40T-2-30, chloroplast 41, and row D to 40T-3-1, cell 353. D is a selected failure with a C0 match of 0.899 and no Full match at 0.50. Same views and 50 px bars. The 3200 × 2390 image is placed at 473 ppi.
- **Fig. 3.** `docs/paper/fig4_downstream_metrics.json` supports the common-match length analysis, P1-A comparison and same-image organelle measurements. The 3200 × 2660 image is placed at 544 ppi. The repository's asset index 4 maps to manuscript number 3.
- **Fig. 4.** `docs/paper/fig5_bbbc010_roi_meta.json` identifies the two post hoc examples. C16 is Fold 1, worms 2 and 9, mean pair IoU 0.8980. A11 is Fold 2, worms 2 and 8, mean 0.8818. Both use 20 px bars. The 3200 × 2820 image is placed at 560 ppi. The asset index 5 maps to manuscript number 4.

### Visual inspection of every page

The final rendering command, run in `docs/paper/manuscript/`, was `pdftoppm -png -r 150 main.pdf /tmp/nestpose_manuscript_qa/page`. Each of the seven 1241 × 1630 px files was opened and examined directly after the last build. The identifiers below are the first 16 hexadecimal characters of each PNG SHA-256. The checks included heading attachment, column breaks, legends, scale bars, thin rules, edge clearance and descenders. The final pass followed adjustment of a split citation on page 3.

|PNG|SHA-256 prefix|Visual result|
|---|---|---|
|`page-1.png`|`45ad34cff04218ba`|Pass. Two-line title, distinct author fields, four abstract headings and a clean transition to two columns. Introduction and first methods subsections have attached text.|
|`page-2.png`|`4d0640d19d5b7644`|Pass. Fig. 1 arrows, labels, branch colours and insets are distinct. Equations and their numbers fit their columns. No detached headings in §§2.3–2.5.|
|`page-3.png`|`e469b3ca9cbd0a29`|Pass. §2.6, Table 1, start of Results and Table 2 are clearly separated. Comparator citations stay intact. Numeric columns, notes and the last table rule are visible.|
|`page-4.png`|`961aa9d0814d0d2f`|Pass. Fig. 2 has aligned views in all five columns, including failure D. Table 3 accommodates 13 columns and both sensitivity rows. §3.2 has following text before the column break.|
|`page-5.png`|`60c3ee216e404ab8`|Pass. Fig. 3 panels A–D, axes and annotations are legible. §§3.3 and 3.4 read across the two columns. Table 4 units, tails and organelle rows fit.|
|`page-6.png`|`f6c8d8e7e5550d39`|Pass. Fig. 4 panels and two worm examples are clear. Table 5 stacks the two controls without clipping either set of notes. §3.5 starts with text in both columns.|
|`page-7.png`|`c803f1a50214f908`|Pass. Table 6 retains mean ± SD groups and the final column. Follow-up, Discussion and declarations fit above 22 complete references. The last entry and page margins are clear.|

`pdftotext -bbox-layout` corroborated visual inspection. Table body text spans in PDF points were [48.189, 552.7588], [48.189, 552.7565], [42.520, 547.0845], [48.189, 552.7585], [42.520, 547.0888] and [48.189, 552.7574] in numerical order. The alternating left margins follow the large OUP page design. All six spans round to 178.00 mm. Deviations at table edges were below 0.004 PDF point. Normal optical protrusion in prose was below 2 PDF points. No table entered the margins or overlapped a caption.

### Delivered file fingerprints

```text
8ea7ada51356ba047e2917783ef9c78113a3aa17f2d5d7ddd82f6f49bea6b109  main.tex
e4cd04e4bca7baff3c8f53fa53b3bc9f0061fa5b66163722b98869c7545500f5  references.bib
c4551b7c46414e488e3d694fe4b166508fc8ba5cc63ad61407dd8174296aa625  Makefile
b5ca2bbfba2ccca94df7ed775da9cdb634bb9d19b9e020d6d9622787fdd9fea0  main.pdf
```

These identify the inspected build. A later rebuild can change the PDF timestamp and digest.


## Author inputs, limitations and risks

### Exact AUTHOR_INPUT_NEEDED inventory

The macro defined at `main.tex` line 89 expands to the literal marker in these five positions only. The source definition itself is never printed.

|Printed field|Location|Information needed|
|---|---|---|
|Authors|Page 1, line 112|Approved author names and order|
|Affiliations|Page 1, line 114|Institutional affiliations and author links|
|Corresponding email|Page 1, line 114|Confirmed corresponding author's email|
|Funding|Page 7, line 429|Funding grant identifiers|
|Data and code availability|Page 7, line 433|Repository DOI for the private diatom dataset|

No conflict information was supplied. The declaration is pending, with no presumption of absence and no additional placeholder. The authors must verify the actual declaration, the annotation and adjudication procedure, redistribution rights and the availability of the research pipeline before external use. The draft confers no authorship, release approval or journal clearance.

### Journal requirements and release status

- **Research draft only.** The [Bioinformatics author guidelines](https://academic.oup.com/bioinformatics/pages/author-guidelines) (checked 2026-12-16, article types, AI policy, software, machine learning, data and abstract sections) allow up to seven formatted pages for an Original Paper. The journal requires researchers to write the paper and explicitly disallows drafting a submission from a prompt using an LLM. This requested working draft was generated with AI assistance from the supplied outline, records and instructions. It must not be submitted as written. Disclosure alone does not cure that restriction. The guidelines call for reporting permitted AI use in the cover letter and Methods or Acknowledgements, with supporting details in supplementary material. No submission or contact with the journal was made.
- **Abstract.** The supplied brief requests 250–300 words under four headings. The PDF follows that brief, with contact information in the title block. The journal recommends at most 150 words with a usual fifth heading for contact and allows heading flexibility. A shorter working synopsis follows for planning. It remains subject to the same authorship, contact and release requirements.
- **Evaluation.** The dedicated split description is in §2.1. Only the original frozen Batch 2 comparison tests transfer to other reactors. The pilot flag and later design reuse limit the independence claim. The one-plate BBBC010 results do not provide an independent plate test. The journal requires independent testing for machine learning studies. The paper makes no claim of meeting that standard for each organism or for v2.1.
- **Access.** The release address in `pyproject.toml`, [NestPose on GitHub](https://github.com/ShengqiZhou777/NestPose), returned HTTP 404 to an anonymous request during verification. This does not establish the reason. There is no verified public software archive, example-data deposit or stable diatom data DOI in the checked material. The package licence applies to the local code. It does not establish permission to share images or checkpoints. The abstract describes the local package without asserting public access. The journal expects stable, accessible software and documentation, archived software and test data, the archive URL in the abstract and public deposition of supporting data. The [BBBC010 catalogue](https://bbbc.broadinstitute.org/BBBC010) is a separate public resource. The supplement statement identifies the existing local manifest and metadata only.

### Short working synopsis

**Motivation** Overlapping organisms can yield incomplete masks. Relaxing the flow filter retains fragments but increases false positives.

**Results** NestPose completes proposals by correcting a signed distance field on the original grid, then ranks masks and suppresses duplicates. With separate four-fold fits, panoptic quality rose from 85.34% to 86.19% in 43 diatom fields and from 85.44% to 87.72% in 100 worm wells. Diatom misses increased from 252 to 277. Frozen models improved crossing recall in all six reactors contributing eligible external fields. Across all 70 external fields, mean panoptic quality fell from 82.94% to 80.29%. Mean chloroplast panoptic quality declined in every reactor.

**Availability and implementation** The MIT-licensed Python package includes segmentation and evaluation utilities. BBBC010 is public.

**Contact** See title page.

**Supplementary information** The artifact manifest and figure metadata document the analyses.

*132 words including the five headings, counted on whitespace. No release address or contact identity is implied.*

## Specialist findings and safe edit suggestions

|Source emphasis or risk|Wording used|Reason|
|---|---|---|
|Recovering the 61 additional crossing hits might be attributed entirely to one operation.|The stage account starts with 245, continues through 248 and reaches 306 at completion.|Three of the net additional hits were already present with relaxed proposals. The plateau describes counts.|
|The word “generalisation” could suggest a single model trained on both organisms or transfer to another worm plate.|Two supervised studies and a separately locked external diatom comparison are named throughout.|Weight fitting, test unit and acquisition shift differ across those evaluations.|
|A smaller optical error might imply better pigment quantification.|The readout is described as blue-channel agreement with human-mask measurements on the same images.|The reference is a mask on the same image. Independent biochemical or optical calibration was unavailable.|
|Better ranking could be attributed exclusively to the quality head.|The report names the one-to-one comparison and the separate fixed-completion controls, including AreaCProb.|Only the latter isolate selector choice. Non-significance does not show equivalence.|

**Terminology.** C0 is the matched CPDINO reference. Flow0 disables the consistency check. One-to-one CanonInst refines C0. Full applies completion and CanonVerify to relaxed proposals. Rim denotes ChromaRim. Amodal and exclusive outputs follow the same mask selection. PQ, RQ and SQ use pooled matches. Crossing R75 uses crossing reference objects as its denominator. The three AP measures are image means at a specified operating point. MAE and OD refer to mean absolute error and the integrated blue-channel optical-density proxy, respectively. A percentage-point change in a score and a relative change in an error carry different units.

**Severity.** The authorship and access issues block direct submission. The study-design limitations materially bound interpretation. Rounding, parity precision and the bypass denominator are documented above and were handled in the working text. No unresolved typesetting, reference or table-transcription defects were found.

**Safe edit suggestions.** Preserve the separate comparator definitions, negative results, source precision and failure panels when shortening the paper. Retain the measured 40T-6 denominator unless the source of the aggregate percentage can be established. Real names and addresses can change pagination, so repeat the cold build and inspect all newly rendered pages after editing.

**Next CCFA owner.** Following researcher authorship and release review, the appropriate role for a separate scientific assessment would be `ccf-paper-reviewer`. No delegation, stage acceptance or publication is implied.

**No-invention status.** Claims are limited to the recorded experiments and the bounded secondary calculations above. The possible optical mechanism and the interpretation of scale effects are hypotheses. The identities, grants, repository DOI, public archive, experimental approvals and conflict declaration were not inferred.


## Evidence and execution status

The author-supplied records, independent source verification, local calculations and interpretive hypotheses are distinguished above. The following records document two direct specialist tasks on this draft. No workflow identifier or inter-specialist dispute was supplied. The reporting differences discussed under numeric consistency are source comparisons. Neither record confers acceptance of a paper stage.

### Locked content for the language pass

```yaml
contract_version: "1.0"
source_file: main.tex
locked_numbers:
  - "All 510 displayed table-body values per the table checks above, plus the caption and note denominators"
  - "43 fields, two Day-4 reactors, 100 wells on one plate, 70 external fields from seven reactors, 59 eligible fields from six"
  - "PQ 85.34 to 86.19 and 85.44 to 87.72, external all-field four-model mean 82.94 to 80.29"
  - "10,000 paired image resamples, seed 20261214, separate H3, H6, H7 and H12 families"
locked_units: ["percent", "percentage points", "px", "square pixels", "GiB", "seconds", "minutes", "UTC"]
locked_citations_and_dois:
  - "All 22 keys and 19 DOI strings in the fingerprinted references.bib and the citation matrix"
locked_entities_and_gene_names: ["Phaeodactylum tricornutum", "Caenorhabditis elegans", "No gene claims"]
locked_models_and_datasets:
  - "CPDINO, Cellpose-SAM, NestPose, CanonInst, CanonVerify, ChromaRim, DirectUnwarp, AreaCProb, ScaleNorm, CanonGate"
  - "Batch 1, Batch 2, BBBC010 W2 and the indicated OOF, sensitivity and common-match subsets"
locked_terms: ["C0", "Flow0", "one-to-one", "Full", "native-grid SDF", "amodal", "exclusive", "Pair F1", "crossing R75"]
locked_statistical_meaning:
  - "Pooled PQ and field-based inference, own versus common matches, single-point AP and distinct Holm families"
  - "Differences from full precision except the two explicit report-based rounding cases in section 3.5"
locked_causal_strength:
  - "P1-B controls the anchoring comparison on BBBC010. P1-A holds completions fixed."
  - "The optical mechanism is a hypothesis. Mask-derived agreement is conditional on matches."
locked_uncertainty_and_limitations:
  - "Prior pilot use, limited reactors and plates, uncertain upstream exposure and post-diagnostic reuse of Batch 2"
  - "External chloroplast decline, dense-reactor failure, missed cells and the two-chloroplast limitation"
post_edit_discrepancies: []
author_approved_changes: []
```

### Manuscript writing

```yaml
contract_version: "1.0"
expert_skill: sci-skills-manuscript-writing
project_id: null
paper_family: null
stage_id: null
task_id: null
task_status: PROVISIONAL
inputs_reviewed: ["O, B, R, M and TABLES.tex","E and V and linked experiment records","Four original figures and three figure metadata files","Bibliographic records and Bioinformatics author guidelines"]
outputs: ["main.tex","references.bib","main.pdf","Makefile","CLAIM_EVIDENCE_CHECK.md"]
evidence_status: [VERIFIED_USER_MATERIAL, VERIFIED_SOURCE, EXECUTED_LOCAL, AI_INFERENCE, AUTHOR_INPUT_NEEDED]
assumptions: ["Internal English drafting brief with four abstract headings","The two external report-rounded changes follow B"]
author_input_needed: ["author names and order","affiliations","corresponding email","funding grant IDs","private diatom dataset repository DOI"]
manual_actions: ["Author review of rights, annotation provenance, disclosures and release status before external use"]
quality_checks: ["Claim and citation matrices","510 table-body values and source arithmetic","Split and lock receipts","Cold build and seven-page visual inspection"]
conflicts: []
conflict_resolution_status: NOT_REQUIRED
merge_permission: orchestrator_only
recommended_next_action: "Prepare a researcher-written revision from the verified evidence and resolve the author and release declarations in that revision."
stage_acceptance_recommendation: NOT_ASSESSED
```

### Academic polishing

```yaml
contract_version: "1.0"
expert_skill: sci-skills-academic-polishing
project_id: null
paper_family: null
stage_id: null
task_id: null
task_status: PROVISIONAL
inputs_reviewed: ["main.tex","references.bib","Tables, captions, figures and claim matrix","Rendered main.pdf"]
outputs: ["main.tex","main.pdf","CLAIM_EVIDENCE_CHECK.md"]
evidence_status: [VERIFIED_USER_MATERIAL, VERIFIED_SOURCE, EXECUTED_LOCAL, AI_INFERENCE, AUTHOR_INPUT_NEEDED]
assumptions: ["British scientific English with source names retained","Provisional author and access declarations"]
author_input_needed: ["author names and order","affiliations","corresponding email","funding grant IDs","private diatom dataset repository DOI"]
manual_actions: ["Author review of rights, annotation provenance, disclosures and release status before external use"]
quality_checks: ["Numbers, units, names, references, denominators and inferential scope","Four-part and shorter abstract counts","Cross-references, headings, typography and page margins"]
conflicts: []
conflict_resolution_status: NOT_REQUIRED
merge_permission: orchestrator_only
recommended_next_action: "Prepare a researcher-written revision from the verified evidence and resolve the author and release declarations in that revision."
stage_acceptance_recommendation: NOT_ASSESSED
```

## One next action

Prepare a researcher-written revision from the verified evidence and resolve the author and release declarations in that revision.
