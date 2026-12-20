#!/data/nestpose_ext_eval/.venv/bin/python
"""Build NestPose v3 (OrientedPromptDINOv3, +0.28% params) Editable Vector Fig. 1.

Outputs in `assets/`:
  - fig1_architecture_v3_editable.pptx  (100% editable native PowerPoint shapes)
  - fig1_architecture_v3_vector.pdf     (vector PDF for LaTeX inclusion)
  - fig1_architecture_v3_vector.svg     (vector SVG)
  - fig1_architecture_v3_vector.png     (high-DPI PNG for README & visual QA)

Design reference: CVPR 2024 PrPSeg / Nature flat vector schematic separation of
real microscopy crops and crisp architectural blocks. ZERO ChromaRim!
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

REPO = Path("/home/shockley/mnt/5090/NestPose")
ASSETS = REPO / "assets"
CROPS = Path("/data/nestpose_fig1_redraw/crops")

SLIDE_W, SLIDE_H = Inches(13.333), Inches(7.5)  # 960 x 540 pt
FONT = "Liberation Sans"

# Cohesive publication palette
INK = RGBColor(0x15, 0x25, 0x3A)
SLATE = RGBColor(0x33, 0x41, 0x55)
SLATE_BG = RGBColor(0xF1, 0xF5, 0xF9)
SLATE_BD = RGBColor(0x94, 0xA3, 0xB8)
MUTED = RGBColor(0x47, 0x55, 0x69)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

BLUE = RGBColor(0x17, 0x52, 0xA1)
BLUE_BG = RGBColor(0xED, 0xF3, 0xFB)
BLUE_CARD = RGBColor(0xDB, 0xE8, 0xFA)

INDIGO = RGBColor(0x3B, 0x5B, 0xDB)
INDIGO_BG = RGBColor(0xEE, 0xF2, 0xFF)
INDIGO_CARD = RGBColor(0xE0, 0xE7, 0xFF)

TEAL = RGBColor(0x0C, 0x82, 0x7B)
TEAL_BG = RGBColor(0xEA, 0xF6, 0xF1)

AMBER = RGBColor(0xC8, 0x64, 0x28)
AMBER_BG = RGBColor(0xFD, 0xF1, 0xE8)

GOLD = RGBColor(0xD9, 0x77, 0x06)
GOLD_BG = RGBColor(0xFE, 0xF3, 0xC7)
CRIMSON = RGBColor(0xC6, 0x32, 0x3D)


def set_dash(line, dash_val: str = "dash"):
    ln = line._get_or_add_ln()
    prst = OxmlElement("a:prstDash")
    prst.set("val", dash_val)
    ln.append(prst)


def set_arrow_end(connector, end_type: str = "triangle"):
    ln = connector.line._get_or_add_ln()
    tail = OxmlElement("a:tailEnd")
    tail.set("type", end_type)
    tail.set("w", "med")
    tail.set("len", "med")
    ln.append(tail)


def add_round_box(slide, x, y, w, h, fill, border, lw=1.25, radius=0.06, dashed=False):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Pt(x), Pt(y), Pt(w), Pt(h))
    sh.adjustments[0] = radius
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.color.rgb = border
    sh.line.width = Pt(lw)
    if dashed:
        set_dash(sh.line, "dash")
    sh.shadow.inherit = False
    return sh


def add_text(slide, x, y, w, h, lines, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, margin=(2, 4, 2, 4)):
    """lines: list of tuples (text, size_pt, bold, color)."""
    tb = slide.shapes.add_textbox(Pt(x), Pt(y), Pt(w), Pt(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_top = Pt(margin[0])
    tf.margin_right = Pt(margin[1])
    tf.margin_bottom = Pt(margin[2])
    tf.margin_left = Pt(margin[3])
    for idx, (txt, sz, bold, col) in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(1.5)
        r = p.add_run()
        r.text = txt
        r.font.name = FONT
        r.font.size = Pt(sz)
        r.font.bold = bold
        r.font.color.rgb = col
    return tb


def add_arrow(slide, x1, y1, x2, y2, color=SLATE, lw=1.6, dashed=False):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Pt(x1), Pt(y1), Pt(x2), Pt(y2))
    c.line.color.rgb = color
    c.line.width = Pt(lw)
    if dashed:
        set_dash(c.line, "dash")
    set_arrow_end(c)
    return c


def add_pill(slide, x, y, w, h, text, fill, fg=WHITE, sz=8.0, bold=True, border=None):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Pt(x), Pt(y), Pt(w), Pt(h))
    sh.adjustments[0] = 0.45
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    if border is not None:
        sh.line.color.rgb = border
        sh.line.width = Pt(0.9)
    else:
        sh.line.fill.background()
    sh.shadow.inherit = False
    tf = sh.text_frame
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Pt(4)
    tf.margin_top = tf.margin_bottom = Pt(1)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(sz)
    r.font.bold = bold
    r.font.color.rgb = fg
    return sh


def add_card(slide, x, y, w, h, title, body_lines, fill, border, title_col, body_col=INK, title_sz=9.0, body_sz=7.6, lw=1.1, radius=0.08):
    sh = add_round_box(slide, x, y, w, h, fill, border, lw=lw, radius=radius)
    lines = [(title, title_sz, True, title_col)] + [(b, body_sz, False, body_col) for b in body_lines]
    add_text(slide, x + 4, y + 3, w - 8, h - 6, lines, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, margin=(1, 2, 1, 2))
    return sh


def build_fig1():
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background
    bg.fill.solid()
    bg.fill.fore_color.rgb = WHITE

    # =========================================================================
    # HEADER BANNER
    # =========================================================================
    add_text(
        slide, 18, 10, 924, 34,
        [
            ("NestPose: A 0.28%-Parameter Oriented DINOv3 Cross-Attention Plug-in for Crossing Bio-Instances", 13.5, True, INK),
            ("Reuses frozen DINOv3 multi-layer tokens via SE(2) rotated cross-attention, spatial conflict gating, and source-aware verification", 8.5, False, MUTED),
        ],
        align=PP_ALIGN.LEFT,
    )

    # =========================================================================
    # STAGE 1: BRIGHTFIELD MICROSCOPY INPUT (x=18..146, w=128)
    # =========================================================================
    add_round_box(slide, 18, 56, 128, 466, WHITE, SLATE_BD, lw=1.1, radius=0.03)
    add_pill(slide, 26, 64, 112, 18, "1. Brightfield Input", SLATE, WHITE, sz=8.2)

    # Diatom real microscopy crop
    add_round_box(slide, 26, 92, 112, 152, TEAL_BG, TEAL, lw=0.9, radius=0.05)
    slide.shapes.add_picture(str(CROPS / "fig1_diatom_crop.png"), Pt(32), Pt(98), width=Pt(100), height=Pt(100))
    add_text(slide, 28, 200, 108, 42, [
        ("P. tricornutum", 8.2, True, TEAL),
        ("Crossing fusiform cells", 7.1, False, INK),
        ("+ internal chloroplasts", 7.1, False, MUTED),
    ], align=PP_ALIGN.CENTER, margin=(1, 1, 1, 1))

    # C. elegans real microscopy crop
    add_round_box(slide, 26, 256, 112, 152, BLUE_BG, BLUE, lw=0.9, radius=0.05)
    slide.shapes.add_picture(str(CROPS / "fig1_worm_crop.png"), Pt(32), Pt(262), width=Pt(100), height=Pt(100))
    add_text(slide, 28, 364, 108, 42, [
        ("C. elegans (BBBC010)", 8.2, True, BLUE),
        ("Overlapping nematodes", 7.1, False, INK),
        ("Amodal crossing bodies", 7.1, False, MUTED),
    ], align=PP_ALIGN.CENTER, margin=(1, 1, 1, 1))

    # Shared physical challenge callout
    add_round_box(slide, 26, 420, 112, 92, SLATE_BG, SLATE_BD, lw=0.8, radius=0.06)
    add_text(slide, 30, 424, 104, 84, [
        ("Shared Failure Mode:", 7.8, True, INK),
        ("2D flow heads collapse", 7.2, False, MUTED),
        ("crossing arms into Y-forks", 7.2, False, MUTED),
        ("or truncated fragments.", 7.2, False, MUTED),
        ("Native 1× brightfield grid.", 7.2, True, BLUE),
    ], align=PP_ALIGN.LEFT, margin=(1, 2, 1, 2))

    # Arrows Stage 1 -> Stage 2
    add_arrow(slide, 146, 168, 166, 168, SLATE, lw=1.6)
    add_arrow(slide, 146, 330, 166, 330, BLUE, lw=1.6)

    # =========================================================================
    # STAGE 2: FROZEN FOUNDATION BACKBONE (CPDINO 303.6M) (x=166..344, w=178)
    # =========================================================================
    add_round_box(slide, 166, 56, 178, 466, SLATE_BG, SLATE, lw=1.3, radius=0.03)
    add_pill(slide, 174, 64, 162, 18, "2. Frozen CPDINO (303.6M)", SLATE, WHITE, sz=8.2)

    # 50% overlap native tiling inset
    add_round_box(slide, 176, 90, 158, 56, WHITE, SLATE_BD, lw=0.9, radius=0.08)
    add_text(slide, 180, 92, 150, 16, [("50%-Overlap Native Tiling (512×512)", 7.4, True, SLATE)], align=PP_ALIGN.CENTER, margin=(0, 0, 0, 0))
    # Two overlapping squares schematic
    s_t1 = add_round_box(slide, 200, 110, 48, 28, BLUE_BG, BLUE, lw=1.0, radius=0.05)
    s_t2 = add_round_box(slide, 226, 110, 48, 28, INDIGO_BG, INDIGO, lw=1.0, radius=0.05, dashed=True)
    add_text(slide, 278, 113, 52, 24, [("stride 256\n≡ 0 mod 8", 6.8, True, MUTED)], align=PP_ALIGN.LEFT, margin=(0, 0, 0, 0))

    # Frozen DINOv3 ViT-L block
    add_card(
        slide, 176, 156, 158, 92,
        "DINOv3 ViT-L (100% Frozen)",
        [
            "• 24 RoPE global-attention layers",
            "• Single forward pass per image",
            "• Bit-exact stride-8 feature grid",
            "• Zero backbone gradient updates",
        ],
        WHITE, SLATE, INK, MUTED, title_sz=8.6, body_sz=7.4, lw=1.2,
    )

    # Emitted Output A: Multi-Layer Tokens
    add_card(
        slide, 176, 260, 158, 66,
        "Multi-Layer Frozen Tokens",
        [
            "• Block 11 (1024-d): local geometry",
            "• Norm Block 23 (1024-d): semantics",
            "• Seamless stride-8 fused map",
        ],
        BLUE_BG, BLUE, BLUE, INK, title_sz=8.2, body_sz=7.2, lw=1.1,
    )

    # Emitted Output B: Flow-Relaxed Proposals
    add_card(
        slide, 176, 336, 158, 72,
        "Flow-Relaxed Proposal Pool",
        [
            "• Dense 2D flow + cellprob head",
            "• Flow0 (flow=0.0): keeps fragments",
            "• Tagged C0 (flow=0.4) anchor flags",
        ],
        INDIGO_BG, INDIGO, INDIGO, INK, title_sz=8.2, body_sz=7.2, lw=1.1,
    )

    # Emitted Output C: Frozen CPDINO Chloroplasts (diatoms only)
    add_card(
        slide, 176, 420, 158, 92,
        "Frozen Chloroplast Branch",
        [
            "• Diatoms only (organelle head)",
            "• Reused directly from CPDINO",
            "• Zero extra organelle parameters",
            "• Transfers across bioreactors",
        ],
        TEAL_BG, TEAL, TEAL, INK, title_sz=8.1, body_sz=7.2, lw=1.0, radius=0.07,
    )

    # Internal arrows inside Stage 2
    add_arrow(slide, 255, 146, 255, 156, SLATE, lw=1.3)
    add_arrow(slide, 255, 248, 255, 260, BLUE, lw=1.4)
    add_arrow(slide, 255, 326, 255, 336, INDIGO, lw=1.2)

    # Arrows Stage 2 -> Stage 3
    add_arrow(slide, 334, 293, 366, 293, BLUE, lw=1.8)     # Tokens -> Module 1
    add_arrow(slide, 334, 372, 366, 372, INDIGO, lw=1.8)   # Proposals -> Module 1

    # Dashed bypass arrow for Frozen C0 Chloroplasts -> Stage 4 bottom!
    c_byp1 = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Pt(334), Pt(498), Pt(794), Pt(498))
    c_byp1.line.color.rgb = TEAL; c_byp1.line.width = Pt(1.5); set_dash(c_byp1.line, "dash"); set_arrow_end(c_byp1)
    add_pill(slide, 500, 488, 175, 16, "Frozen CPDINO Chloroplasts", WHITE, TEAL, sz=7.1, bold=True, border=TEAL)

    # =========================================================================
    # STAGE 3: ORIENTEDPROMPTDINOV3 PLUG-IN (+0.85M = 0.28%) (x=366..776, w=410)
    # =========================================================================
    add_round_box(slide, 366, 56, 410, 424, WHITE, BLUE, lw=1.5, radius=0.025)
    add_pill(slide, 378, 64, 386, 19, "3. NestPose Plug-in: OrientedPromptDINOv3  (+853,508 Trainable Params = 0.28%)", BLUE, WHITE, sz=8.3)

    # --- MODULE 1 CONTAINER (Steel Blue, x=376..576, w=200) ---
    add_round_box(slide, 376, 92, 200, 378, BLUE_BG, BLUE, lw=1.2, radius=0.03)
    add_text(slide, 382, 96, 188, 24, [
        ("Module 1 · Oriented Cross-Attention", 8.6, True, BLUE),
        ("Decoder (~0.82M · Once-per-Image + RoI)", 7.2, False, MUTED),
    ], align=PP_ALIGN.LEFT, margin=(0, 2, 0, 2))

    # 1A: TokenAdapter + HighResStem
    add_card(
        slide, 384, 124, 90, 74,
        "TokenAdapter",
        ["74K · Low-Rank", "Block11+23→D64", "Drop0.35+Noise"],
        WHITE, BLUE, BLUE, INK, title_sz=7.8, body_sz=6.9, lw=1.0,
    )
    add_card(
        slide, 478, 124, 90, 74,
        "HighResStem",
        ["84K · Once/Img", "1/1, 1/2, 1/4", "HQ-SAM Pyramid"],
        WHITE, BLUE, BLUE, INK, title_sz=7.8, body_sz=6.9, lw=1.0,
    )

    # 1B: SE(2) Differentiable Rotated RoIAlign
    add_card(
        slide, 384, 210, 184, 68,
        "SE(2) Differentiable Rotated RoIAlign",
        [
            "• PCA principal-axis horizontal canonical grid",
            "• Multi-scale jitter (0.70–1.15×) for scale shift",
            "• Samples DINOv3 (16×32/48) + HighRes + co-rot flow",
        ],
        BLUE_CARD, BLUE, BLUE, INK, title_sz=8.0, body_sz=6.9, lw=1.1,
    )

    # 1C: 2-Layer SAM Two-Way Cross-Attention
    add_card(
        slide, 384, 290, 184, 78,
        "2-Layer Two-Way Cross-Attention",
        [
            "• Queries: [MASK], [IOU] initialized from prompt",
            "• Canonical Oriented Geometry PE (u_∥, u_⊥, SDF)",
            "• Bidirectional Q↔K attention + dilated tok_ctx",
        ],
        WHITE, BLUE, BLUE, INK, title_sz=8.0, body_sz=6.9, lw=1.1,
    )

    # 1D: HQ FiLM Upsampler + Zero-Init Dynamic Kernel
    add_card(
        slide, 384, 380, 184, 80,
        "Multi-Scale HQ FiLM & Dynamic Kernel",
        [
            "• 1/8 → 1/4 → 1/2 → 1/1 FiLM conditioned on [MASK]",
            "• Dynamic hypernetwork w([MASK])·F₁ + local res",
            "• Exact zero init → bit-exact C0 parity at step 0",
        ],
        WHITE, BLUE, BLUE, INK, title_sz=8.0, body_sz=6.9, lw=1.1,
    )

    # Arrows inside Module 1
    add_arrow(slide, 429, 198, 429, 210, BLUE, lw=1.3)
    add_arrow(slide, 523, 198, 523, 210, BLUE, lw=1.3)
    add_arrow(slide, 476, 278, 476, 290, BLUE, lw=1.4)
    add_arrow(slide, 476, 368, 476, 380, BLUE, lw=1.4)

    # --- MODULE 2 CONTAINER (Indigo, x=590..768, w=178) ---
    add_round_box(slide, 590, 92, 178, 378, INDIGO_BG, INDIGO, lw=1.2, radius=0.03)
    add_text(slide, 596, 96, 166, 24, [
        ("Module 2 · Gate & Verification", 8.6, True, INDIGO),
        ("Native Anchor + Filtering (~0.03M)", 7.2, False, MUTED),
    ], align=PP_ALIGN.LEFT, margin=(0, 2, 0, 2))

    # 2A: Spatial Conflict Gate alpha(x) + golden visual schematic!
    add_round_box(slide, 598, 124, 162, 136, WHITE, GOLD, lw=1.2, radius=0.06)
    add_text(slide, 602, 127, 154, 56, [
        ("Spatial Conflict Gate α(x) ∈ (0,1)", 7.9, True, GOLD),
        ("ℓ_native = A_SDF + α(x) · W⁻¹(r_raw)", 7.3, True, INK),
        ("• Full-field sparsity on intact cells", 6.8, False, MUTED),
        ("• Opens selectively at crossing arms", 6.8, False, MUTED),
    ], align=PP_ALIGN.LEFT, margin=(1, 2, 1, 2))
    # Clean crossing gate schematic inset inside 2A
    add_round_box(slide, 606, 186, 146, 66, GOLD_BG, GOLD, lw=0.8, radius=0.08)
    bar1 = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Pt(618), Pt(213), Pt(74), Pt(10))
    bar1.rotation = 28.0; bar1.fill.solid(); bar1.fill.fore_color.rgb = SLATE_BD; bar1.line.color.rgb = SLATE; bar1.line.width = Pt(0.8)
    bar2 = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Pt(618), Pt(213), Pt(74), Pt(10))
    bar2.rotation = -28.0; bar2.fill.solid(); bar2.fill.fore_color.rgb = SLATE_BD; bar2.line.color.rgb = SLATE; bar2.line.width = Pt(0.8)
    hot = slide.shapes.add_shape(MSO_SHAPE.OVAL, Pt(645), Pt(208), Pt(20), Pt(20))
    hot.fill.solid(); hot.fill.fore_color.rgb = GOLD; hot.line.color.rgb = CRIMSON; hot.line.width = Pt(1.0)
    add_text(slide, 696, 190, 54, 58, [
        ("α ≈ 0", 7.2, True, SLATE),
        ("intact rim", 6.5, False, MUTED),
        ("α → high", 7.2, True, CRIMSON),
        ("crossing", 6.5, False, MUTED),
    ], align=PP_ALIGN.LEFT, margin=(0, 0, 0, 0))

    # 2B: Source-Aware Verification & Suppression
    add_card(
        slide, 598, 272, 162, 102,
        "[IOU] Source-Aware Verification",
        [
            "• Predicts mask IoU score qᵢ ∈ [0,1]",
            "• Protects C0 anchors (τ_C0 ≤ 0.45)",
            "• Filters Flow0 debris (τ_new ≥ 0.45)",
            "• Native-space greedy suppression",
            "  (IoU ≥ τ_iou or containment ≥ τ_cov)",
        ],
        INDIGO_CARD, INDIGO, INDIGO, INK, title_sz=7.8, body_sz=6.8, lw=1.1,
    )

    # 2C: Output Fork (Strictly AFTER suppression)
    add_round_box(slide, 598, 386, 162, 74, WHITE, INDIGO, lw=1.1, radius=0.07)
    add_text(slide, 602, 388, 154, 18, [("Post-Suppression Output Fork", 7.8, True, INDIGO)], align=PP_ALIGN.CENTER, margin=(0, 0, 0, 0))
    add_pill(slide, 606, 410, 146, 20, "Amodal Overlap (Worms & Diatoms)", TEAL_BG, TEAL, sz=7.0, bold=True, border=TEAL)
    add_pill(slide, 606, 434, 146, 20, "Exclusive Soft-Argmax (2D Labels)", BLUE_BG, BLUE, sz=7.0, bold=True, border=BLUE)

    # Arrows inside Module 2 & ON-TOP connectors Module 1 -> Module 2
    add_arrow(slide, 679, 260, 679, 272, INDIGO, lw=1.4)
    add_arrow(slide, 679, 374, 679, 386, INDIGO, lw=1.4)
    add_arrow(slide, 576, 220, 590, 220, BLUE, lw=1.8)
    add_arrow(slide, 576, 326, 590, 326, INDIGO, lw=1.6, dashed=True)

    # Arrow Stage 3 -> Stage 4
    add_arrow(slide, 776, 268, 796, 268, AMBER, lw=1.8)

    # =========================================================================
    # STAGE 4: PAIRING & DOWNSTREAM PHENOTYPING (x=796..944, w=148)
    # =========================================================================
    add_round_box(slide, 796, 56, 148, 466, AMBER_BG, AMBER, lw=1.3, radius=0.03)
    add_pill(slide, 804, 64, 132, 18, "4. Phenotyping Outputs", AMBER, WHITE, sz=8.2)

    # 4A: BBBC010 Amodal Gains
    add_card(
        slide, 804, 94, 132, 108,
        "BBBC010 (100 OOF)",
        [
            "• PQ: 85.44 → 87.63%",
            "  (+2.19 pp, p = 3.1e-10)",
            "• CrossR75: 66.8 → 83.4%",
            "  (+16.62 pp crossing)",
            "• DINOv3 proof: p = 0.0032",
        ],
        WHITE, BLUE, BLUE, INK, title_sz=8.2, body_sz=7.0, lw=1.0,
    )

    # 4B: Diatom 43-OOF + Unseen Reactors
    add_card(
        slide, 804, 212, 132, 126,
        "P. tricornutum Diatoms",
        [
            "• 43-OOF PQ: 85.3 → 86.0%",
            "  (+0.68 pp, p = 1.6e-8)",
            "• CrossR75: 45.3 → 51.0%",
            "• 7/7 Unseen Reactors won",
            "  (Primary F3, incl. 40T-6)",
            "• Amodal ext.: +14.9 pp Cr",
        ],
        WHITE, AMBER, AMBER, INK, title_sz=8.2, body_sz=7.0, lw=1.0,
    )

    # 4C: Complete-System Hierarchical Pairing (receives dashed chloroplast arrow!)
    add_card(
        slide, 804, 348, 132, 164,
        "Hierarchical Pairing",
        [
            "Max-Positive-Overlap:",
            "Refined Cell + Frozen Chl",
            "• Complete-System Pair F1:",
            "  93.68% → 94.10%",
            "  (+0.42 pp, p = 0.0015)",
            "• Crossing Length MAE:",
            "  −28.2% on unseen tanks",
        ],
        WHITE, TEAL, TEAL, INK, title_sz=8.2, body_sz=7.0, lw=1.1,
    )

    pptx_path = ASSETS / "fig1_architecture_v3_editable.pptx"
    prs.save(str(pptx_path))
    print("Saved PPTX:", pptx_path)

    # Render lossless PDF, SVG, and high-DPI PNG via LibreOffice + Inkscape + pdftoppm
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        subprocess.run(
            ["libreoffice", "--headless", "--convert-to", "pdf", "--outdir", str(tmp_p), str(pptx_path)],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        pdf_src = tmp_p / (pptx_path.stem + ".pdf")
        pdf_dst = ASSETS / "fig1_architecture_v3_vector.pdf"
        shutil.copyfile(pdf_src, pdf_dst)

        svg_dst = ASSETS / "fig1_architecture_v3_vector.svg"
        subprocess.run(
            ["inkscape", str(pdf_dst), "--export-type=svg", f"--export-filename={svg_dst}"],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )

        png_prefix = tmp_p / "fig1_render"
        subprocess.run(
            ["pdftoppm", "-png", "-r", "240", "-singlefile", str(pdf_dst), str(png_prefix)],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        png_dst = ASSETS / "fig1_architecture_v3_vector.png"
        shutil.copyfile(tmp_p / "fig1_render.png", png_dst)

    print("Saved PDF/SVG/PNG:", pdf_dst, svg_dst, png_dst)


if __name__ == "__main__":
    build_fig1()
