# Phase 1 implementation notes

The manifest selector returned eight rows. The designated interpreter has NumPy, SciPy, Pillow and OpenCV. Pytest is absent from that interpreter's default module search path.

The eight validation masks are uint16 and align with 2720 by 1824 RGB source PNGs on the recorded original grid. There are 1,630 positive instances and 125 multi-component candidates at the 15 px cutoff. An early probe unpacked the SciPy component count as an array and was corrected. The first progress update misadded the per-field candidate totals.

Each added component connects two original focal components and consists entirely of positive original neighbor labels. The final run added 40,434 instance pixels over 40,386 distinct shared pixel locations across the eight fields. There were 102 drafts and 22 neighbor-supported focal cases with no accepted bridge. Of the 102 drafts, 4 were partial and 13 touched the image border. The crossing subset contains 239 cells in 167 distinct focal–neighbor pairs. Filled gaps use the constrained wall fit. An unfilled gap enters the subset only if a digital axial ray through other positive labels connects its two visible components.

The two Oracle arms reference the generated independent masks. Oracle-Exclusive uses the original labels and attains the draft-based exclusive AJI+ bound in both scopes. Oracle-Independent scores against the same independent masks used as the reference.

All stored drafts and ROIs were checked against the authorized source assets, including the manifest SHA-256 values and each ROI's original-image offset. Six metric tests passed with pytest imported from the local cache. The gallery contains 102 cards and 306 embedded PNGs. Its review and download logic passed the Node DOM simulation, including the local-storage failure fallback. LabelMe polygons trace external contours, so 16 ROI cases with internal holes require the corresponding compressed masks for pixel-exact geometry.

## Round 2

Round 2 supersedes the retired Round 1 drafts. In 40T-3-30 Cell 229, 2,353 of the original 2,621 added pixels came from parallel Cell 230 and 268 came from crossing Cell 228. Round 2 adds 172 pixels in Cell 228 and zero in Cell 230, changing the focal area estimate by 2.3044% of the draft area.

Gap endpoints now come from the original facing pixels in each transverse bin, with a one-pixel axial seam at each bank. Direct gap rays establish eligible occluder IDs. Long rays that would follow a parallel cell to a distant bend are filtered using the nearest bank separation and narrower bank width. Inclusion-minimal ray label sets exclude incidental labels grazed by longer label chains. A synthetic bent-bank probe initially still followed the parallel label on a 60 px ray across an 8 px gap, which motivated the ray length limit. Visual inspection of the first preview also found a 14 px fringe on parallel Cell 148 of 40T-2-8 Cell 149. The final Cell 149 draft uses only crossing Cells 143 and 145.

The regenerated Round 2 outputs contain 111 completed focal drafts, 25,058 added instance pixels, 116 LabelMe image and JSON pairs, and 32 per-field Oracle rows. All 25,058 additions satisfy both the local gap gate and the original positive-neighbor constraint. The final `visual_audit_top10.png` was opened in the vision tool and the top ten additions and Cell 229 were visually checked. Nine tests passed. The gallery keeps Round 2 review decisions in a separate browser storage key and includes the round in its JSON export.
