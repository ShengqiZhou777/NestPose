#!/data/nestpose_ext_eval/.venv/bin/python
"""Rebuild NestPose Fig. 1, including all four publication assets.

    /data/nestpose_ext_eval/.venv/bin/python docs/paper/scripts/fig1_architecture_vector.py

All coordinates are typographic points on a nominal 960 x 540 grid. Editable
PowerPoint objects are the master. Only the two supplied PNGs enter ppt/media.
The shapes below translate the supplied PaperBanana reference into a flat,
corrected diagram. The measured silhouette fits are editable mask schematics,
not measurements or predictions from the pictured fields. The local gallery
reference was CVPR 2024 PrPSeg (separation of microscopy and schematic data).

The default crop directory is /data/nestpose_fig1_redraw/crops. If the PNGs
are unavailable on another workstation, the identical PNG bytes can be read
back from the previous editable PPTX. No models or original datasets are used.
Requirements: python-pptx 1.0.2, lxml, Pillow, numpy, Liberation Sans,
DejaVu Sans, fontconfig, LibreOffice Impress, Inkscape and Poppler utilities.
"""

from __future__ import annotations

import argparse
import base64
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unicodedata
from zipfile import ZipFile

from lxml import etree as ET
import numpy as np
from PIL import Image, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

REPO = Path(__file__).resolve().parents[3]
DEFAULT_CROPS = Path("/data/nestpose_fig1_redraw/crops")
MASTER = "fig1_architecture_editable"
STEM = "fig1_architecture_vector"
SLIDE_W, SLIDE_H = Inches(13.333), Inches(7.5)
FONT = "Liberation Sans"
MATH_FONT = "DejaVu Sans"  # for the set-membership sign
INK, SLATE, SUBTLE = "15253A", "334155", "43546B"
WHITE, SLATE_BG, GREY_LINE = "FFFFFF", "F1F5F9", "94A6BB"
BLUE, BLUE_BG = "1752A1", "EDF3FB"
INDIGO, INDIGO_BG = "3B5BDB", "EEF2FF"
TEAL, TEAL_BG = "0C827B", "EAF6F1"
AMBER, AMBER_BG = "C86428", "FDF1E8"
BROWN, PINE = "924419", "08675F"
RED = "C6323D"
A_FILL, B_FILL = "9DC9F2", "C1B9F5"
A_EDGE, B_EDGE = BLUE, "5543AB"
LIGHT_BLUE, LIGHT_INDIGO = "B8CDE8", "C2CDF6"
MINT, DARK_MINT = "A1DCCD", "2B9E88"
NS = {"p": "http://schemas.openxmlformats.org/presentationml/2006/main",
      "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
      "svg": "http://www.w3.org/2000/svg"}

# Figure 5 and Figure 2 native image coordinates, upper bounds exclusive.
CROPS = {
    "worm": ((262, 346, 432, 482),
             "3f04db9fd1ad429cfa5d05830db80e408a9e8aa1a86f595cec301fd52d8f6b13",
             "C. elegans worms, BBBC010, well C16, brightfield channel w2"),
    "diatom": ((788, 1499, 1128, 1720),
               "aed1c73496550d311a268f3efda8698b61fd5f816bad57cb4d7a7577772f2e12",
               "P. tricornutum diatoms, brightfield image 40T-3-17"),
}


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def microscopy(directory, previous):
    """Verify both original PNG files, with lossless fallback to the master."""
    result = {}
    for name, (box, expected, _) in CROPS.items():
        original = directory / f"fig1_{name}_crop.png"
        if original.is_file():
            data = original.read_bytes()
        elif previous is not None and previous.is_file():
            with ZipFile(previous) as z:
                data = next((b for f in z.namelist() if f.startswith("ppt/media/")
                             and sha(b := z.read(f)) == expected), None)
            if not data:
                raise FileNotFoundError(original)
        else:
            raise FileNotFoundError(original)
        with Image.open(BytesIO(data)) as image:
            assert image.size == (box[2] - box[0], box[3] - box[1])
            assert image.format == "PNG" and image.mode == "RGB"
        if sha(data) != expected:
            raise ValueError(f"Unexpected input digest for {original}")
        result[name] = data
    return result


def elem(key, **attributes):
    e = OxmlElement(key)
    for k, value in attributes.items():
        e.set(k, str(value))
    return e


def color(s):
    return RGBColor.from_string(s)


def units(v):
    return round(v * 12700)


def flat(shape):
    """Prevent template shadows, bevels, inherited ends and color substitution."""
    node = shape.element
    style = node.find(qn("p:style"))
    if style is not None:
        node.remove(style)


def stroke(shape, ink, width, dash=None, head=None, tail=None):
    line = shape.line
    if not ink:
        line.fill.background()
        return
    line.width = Pt(width)
    line.color.rgb = color(ink)
    ln = line._get_or_add_ln()
    ln.set("cap", "flat")
    if dash:
        ln.append(elem("a:prstDash", val=dash))
    ln.append(elem("a:round"))
    for tag, end in [("a:headEnd", head), ("a:tailEnd", tail)]:
        if end:
            ln.append(elem(tag, type="triangle", w=end, len=end))


def paint(shape, fill, edge, lw, dash=None, alpha=100):
    flat(shape)
    if fill:
        shape.fill.solid()
        shape.fill.fore_color.rgb = color(fill)
        if alpha != 100:
            rgb = shape.element.find("./p:spPr/a:solidFill/a:srgbClr", NS)
            rgb.append(elem("a:alpha", val=round(alpha * 1000)))
    else:
        shape.fill.background()
    stroke(shape, edge, lw, dash)
    # Non-label shapes are geometry, not empty placeholder paragraphs.
    empty = shape.element.find(qn("p:txBody"))
    if empty is not None:
        shape.element.remove(empty)
    return shape


@lru_cache(None)
def metric_font(family, bold, italic):
    style = "Bold Italic" if bold and italic else "Bold" if bold else "Italic" if italic else "Regular"
    path = subprocess.check_output(["fc-match", "-f", "%{file}", f"{family}:style={style}"],
                                   text=True).strip()
    f = ImageFont.truetype(path, 1000)
    if f.getname()[0] != family:
        raise RuntimeError(f"Missing typeface {family} ({path})")
    return f


def runs(content, size, is_bold, is_italic, ink):
    """Small set of run tags for true subscripts, italic taxa and symbols."""
    style = dict(size=size, bold=is_bold, italic=is_italic, ink=ink, family=FONT, sub=False)
    stack = []
    for t in re.split(r"(<(?:/?[ib]|/?sub|sz=[.0-9]+|c=[A-F0-9]+|/sz|/c)>|∈)", content):
        if not t:
            continue
        if t.startswith("</"):
            style = stack.pop()
        elif t.startswith("<") and t.endswith(">"):
            stack.append(style)
            style = style.copy()
            key = t[1:-1]
            if key == "i":
                style["italic"] = True
            elif key == "b":
                style["bold"] = True
            elif key == "sub":
                style["sub"] = True
            elif key.startswith("sz="):
                style["size"] = float(key[3:])
            elif key.startswith("c="):
                style["ink"] = key[2:]
            else:
                raise ValueError(t)
        else:
            yield t, {**style, "family": MATH_FONT} if t == "∈" else style
    if stack:
        raise ValueError(content)


@dataclass
class Endpoint:
    shape: object
    x: float
    y: float
    side: int


def site(shape, side, position=None):
    """Named attachment at a side midpoint or at a specific side ordinate."""
    x, y, w, h = (v / 12700 for v in (shape.left, shape.top, shape.width, shape.height))
    dx, dy, index = {"T": (x+w/2, y, 0), "L": (x, y+h/2, 1),
                     "B": (x+w/2, y+h, 2), "R": (x+w, y+h/2, 3)}[side]
    if position is not None:
        if side in "TB":
            dx = position
        else:
            dy = position
    # Ellipses in DrawingML expose eight sites in 45-degree increments.
    geo = shape.element.find("./p:spPr/a:prstGeom", NS)
    if geo is not None and geo.get("prst") == "ellipse":
        index *= 2
    return Endpoint(shape, round(dx, 4), round(dy, 4), index)


# Normalized polynomial fits to the colored contours in the supplied reference.
# The two arrays describe the transverse center and the local thickness after
# projecting onto the major axis. Fitted once on the listed source regions.
# This keeps the editable drawing reproducible without referencing any bitmap
# during diagram generation, apart from the two real microscopy images.
PROFILES = {
    # (x0, y0, x1, y1) on the 2048 x 1152 reference
    "blue": ((.2919, -4.27674, 10.24073, -2.94185, -3.96335),
             (1.55771, -2.09803, 2.09236)),                  # 276,624,463,723
    "indigo": ((-.16419, 3.79373, -10.79015, 6.21212, 1.62475),
               (1.52958, -2.34712, 2.54218)),                # 277,619,502,735
    "fragment": ((-.10197, .87997, -1.39577, -.52772, 1.31319),
                 (1.03604, -.09544, .45006)),                 # 455,720,500,748
    "rim": ((.00645, .16445, -.70393, .51889, .11255),
            (.84258, .85299, -.66446)),                      # 1300,990,1420,1070
    "host": ((.04634, -.54714, 2.14884, -1.69898, -.1704),
             (1.08997, .50813, -.75378)),                    # 1630,762,1816,863
    "alignedA": ((.44718, -2.30396, -.10647, 5.96446, -3.69986),
                 (1.43496, -1.69679, 1.65126)),              # 651,445,741,478
    "alignedB": ((-.3472, 4.0037, -10.09109, 6.72194, .04942),
                 (1.45084, -1.88036, 1.93635)),              # 651,383,741,415
}


def silhouette(key, cx, cy, length, depth, angle, bend):
    """Fit a compact closed cubic spline to a reference-derived mask profile."""
    center, thickness = PROFILES[key]
    beta = math.radians(angle)
    c, s = math.cos(beta), math.sin(beta)
    t = np.linspace(0, 2*math.pi, 16, endpoint=False)
    u = .5 * (1 + np.cos(t))
    v = np.polynomial.polynomial.polyval(u, center)
    v = (v - (v.max()+v.min())/2) * bend
    d = np.polynomial.polynomial.polyval(u, thickness)
    x = (u-.5)*length
    y = (v + .5*d*np.sign(np.sin(t))*np.abs(np.sin(t))**.72)*depth
    return np.column_stack((cx+c*x-s*y, cy+s*x+c*y))


def curves(xy):
    """Return closed cubic segments with consistent endpoint tangents."""
    tg = (np.roll(xy, -1, axis=0)-np.roll(xy, 1, axis=0))/6
    return np.stack([xy, xy+tg, np.roll(xy-tg, -1, axis=0),
                     np.roll(xy, -1, axis=0)], axis=1)


def subdivide(c, t):
    """de Casteljau split, without flattening the original editable curve."""
    p0, p1, p2 = c[:-1]*(1-t)+c[1:]*t
    p, q = p0*(1-t)+p1*t, p1*(1-t)+p2*t
    cut = p*(1-t)+q*t
    return np.array([c[0], p0, p, cut]), np.array([cut, q, p2, c[3]])


def intersections(a, b):
    """Find the four crossings of two simple local spline boundaries."""
    def eval_cubic(c, t):
        p = (1-t)**3*c[0]+3*t*(1-t)**2*c[1]+3*t*t*(1-t)*c[2]+t**3*c[3]
        d = 3*((1-t)**2*(c[1]-c[0])+2*t*(1-t)*(c[2]-c[1])+t*t*(c[3]-c[2]))
        return p, d
    ret = []
    for i, first in enumerate(a):
        for j, second in enumerate(b):
            if (np.maximum(first.min(0), second.min(0)) >
                    np.minimum(first.max(0), second.max(0))).any():
                continue
            t = u = .5
            for _ in range(14):
                pt, dt = eval_cubic(first, t)
                pu, du = eval_cubic(second, u)
                if np.linalg.norm(pt-pu) < 1e-9:
                    if 0 < t < 1 and 0 < u < 1:
                        ret.append((i+t, j+u))
                    break
                update = np.linalg.solve(np.column_stack((dt, -du)), pu-pt)
                t, u = t+update[0], u+update[1]
                if max(abs(t), abs(u)) > 3:
                    break
    assert len(ret) == 4
    return sorted(ret)


def subarc(curve, lo, hi):
    """Cubic subpath from one intersection to the next, wrapping if needed."""
    n = len(curve)
    if hi < lo:
        hi += n
    result = []
    for i in range(math.floor(lo), math.floor(hi)+1):
        start, stop = max(0., lo-i), min(1., hi-i)
        segment = subdivide(curve[i % n], stop)[0]
        result.append(subdivide(segment, start/stop)[1] if start else segment)
    return np.array(result)


def divided_masks(a, b):
    """One example of an argmax outcome: B wins all shared pixels.

    Return the actual two disjoint arms of A and the shared patch. Both
    options use identical curves. No clipping bitmap or white cover is used.
    """
    hits = intersections(a, b)
    arms, shared = [], []
    for i, (start, other_start) in enumerate(hits):
        stop, other_stop = hits[(i+1) % 4]
        outer = subarc(a, start, stop)
        if (stop-start) % len(a) > len(a)/4:
            # The matching B arc has the opposite traversal on the A-only mask.
            cut = subarc(b, other_start, other_stop)[::-1, ::-1]
            assert len(cut) <= len(b)//2
            arms.append(np.concatenate((outer, cut)))
            shared.append(cut[::-1, ::-1])
        else:
            shared.append(outer)
    assert len(arms) == 2
    return arms, np.concatenate(shared)


class Figure:
    def __init__(self, photos):
        self.p = Presentation()
        self.p.slide_width, self.p.slide_height = SLIDE_W, SLIDE_H
        self.p._element.find(qn("p:sldSz")).set("type", "custom")
        self.slide = self.p.slides.add_slide(self.p.slide_layouts[6])
        self.slide.background.fill.solid()
        self.slide.background.fill.fore_color.rgb = color(WHITE)
        self.shapes = self.slide.shapes
        # Group insertions must share the parent slide ID allocator.
        self.shapes.turbo_add_enabled = False
        self.photos = photos
        self.names = {}
        self.texts = []
        self.routes = []
        self.group_stack = []
        self.errors = []
        self.p.core_properties.title = "NestPose architecture"
        self.p.core_properties.subject = "Figure 1. Canonical completion and quality-ranked suppression"
        self.p.core_properties.author = "NestPose"
        self.p.core_properties.keywords = "CanonInst, CanonVerify, ChromaRim, brightfield microscopy"

    def mark(self, item, name, alt=None):
        if name in self.names:
            raise KeyError(name)
        item.name = name
        if alt:
            item.element.find(".//p:cNvPr", NS).set("descr", alt)
        self.names[name] = item
        if self.group_stack:
            self.group_stack[-1].append(item)
        return item

    @contextmanager
    def group(self, name, desc=None):
        """Group only semantic units. Inter-module edges stay independent."""
        self.group_stack.append([])
        yield
        items = self.group_stack.pop()
        group = self.shapes.add_group_shape(items)
        self.mark(group, name, desc)

    def box(self, name, x, y, w, h, fill=WHITE, line=None, lw=.8, r=0, dash=None,
            kind=None, angle=0, alpha=100):
        assert w > 0 and h > 0
        geometry = kind or (MSO_SHAPE.ROUNDED_RECTANGLE if r else MSO_SHAPE.RECTANGLE)
        shape = self.shapes.add_shape(geometry, *map(units, (x, y, w, h)))
        if r:
            shape.adjustments[0] = min(r/min(w, h), .5)
        if angle:
            shape.rotation = angle
        return self.mark(paint(shape, fill, line, lw, dash, alpha), name)

    def circle(self, name, x, y, radius, fill, edge=None, lw=.8):
        return self.box(name, x-radius, y-radius, radius*2, radius*2, fill, edge, lw,
                        kind=MSO_SHAPE.OVAL)

    def rule(self, name, x, y, x2, y2, ink=GREY_LINE, lw=.5):
        """Divider, grid line or dimension witness. No data-flow semantics."""
        if y == y2:
            return self.box(name, min(x, x2), y-lw/2, abs(x-x2), lw, ink)
        assert x == x2
        return self.box(name, x-lw/2, min(y, y2), lw, abs(y-y2), ink)

    def label(self, name, x, cy, w, content, size=10.5, ink=INK, bold=False,
              italic=False, align="center", lead=None):
        """Fixed-size author-set runs. Measure at 1000 ppem before exporting."""
        lines = content.split("\n")
        lead = lead or round(size*1.13, 2)
        # Center the ink rather than the full font box. A small lower inset
        # keeps descenders, subscripts and mixed point sizes inside each
        # selectable box without moving the calibrated baseline.
        pad = .45 if len(lines) > 1 else .99
        extra = {"Stage3.heading.name": 2.4, "Verify.reject-rule": 1.7,
                 "Rim.name": 1.5}.get(name, 0)
        h = lead * len(lines) + extra
        y = cy-h/2-.55+pad
        room = .7 if align != "center" else 0
        tx = x-room if align == "left" else x
        tb = self.shapes.add_textbox(*map(units, (tx, y, w+room, h)))
        self.mark(tb, name)
        flat(tb)
        tf = tb.text_frame
        tf.auto_size = MSO_AUTO_SIZE.NONE
        tf.word_wrap = False
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = units(room if align == "left" else 0)
        tf.margin_right = units(room if align == "right" else 0)
        tf.margin_top, tf.margin_bottom = 0, units(pad*2)
        metrics = []
        for index, line in enumerate(lines):
            p = tf.add_paragraph() if index else tf.paragraphs[0]
            p.alignment = {"center": PP_ALIGN.CENTER, "left": PP_ALIGN.LEFT,
                           "right": PP_ALIGN.RIGHT}[align]
            p.space_before = p.space_after = Pt(0)
            p.line_spacing = Pt(lead) if len(lines) > 1 else 1.
            p._p.get_or_add_pPr().append(elem("a:buNone"))
            text_width = 0.
            for chunk, st in runs(line, size, bold, italic, ink):
                run = p.add_run()
                run.text = chunk
                f = run.font
                f.name, f.size = st["family"], Pt(st["size"])
                f.bold, f.italic = st["bold"], st["italic"]
                f.color.rgb = color(st["ink"])
                props = run._r.get_or_add_rPr()
                props.set("lang", "en-US")
                props.set("kern", "0")
                if st["sub"]:
                    props.set("baseline", "-25000")
                ff = metric_font(st["family"], st["bold"], st["italic"])
                text_width += ff.getlength(chunk)*st["size"]/1000*(.68 if st["sub"] else 1)
            if text_width > w+.05:
                self.errors.append(f"{name} line {index+1}: {text_width:.2f} > {w} pt")
            metrics.append((p.text, round(text_width, 3)))
        self.texts.append(dict(name=name, box=[tx, y, w+room, h], lines=metrics,
                               font_size=size, lead=lead, align=align))
        return tb

    def mask(self, name, key, cx, cy, length, depth, angle, fill, line, lw=.9,
             alpha=100, bend=.54, dash=None):
        """One editable PowerPoint freeform, not a raster or an SVG wrapper."""
        xy = silhouette(key, cx, cy, length, depth, angle, bend)
        return self.vector(name, [curves(xy)], fill, line, lw, dash, alpha)

    def vector(self, name, rings, fill, line, lw=.9, dash=None, alpha=100):
        pts = np.concatenate(rings).reshape(-1, 2)
        xmin, ymin = pts.min(axis=0)
        w, h = np.ptp(pts, axis=0)
        shape = self.box(name, xmin, ymin, w, h, fill, line, lw, dash=dash, alpha=alpha)
        pr = shape.element.find(qn("p:spPr"))
        geom = elem("a:custGeom")
        for a in ("avLst", "gdLst", "ahLst", "cxnLst"):
            geom.append(elem("a:"+a))
        for angle_, xx, yy in [(16200000,"hc","t"), (10800000,"l","vc"),
                               (5400000,"hc","b"), (0,"r","vc")]:
            conn = elem("a:cxn", ang=angle_)
            conn.append(elem("a:pos", x=xx, y=yy))
            geom[-1].append(conn)
        geom.append(elem("a:rect", l="l", t="t", r="r", b="b"))
        paths = elem("a:pathLst")
        path = elem("a:path", w=units(w), h=units(h))
        def point(p):
            return elem("a:pt", x=units(p[0]-xmin), y=units(p[1]-ymin))
        for ring in rings:
            assert np.allclose(ring[:, 3], np.roll(ring[:, 0], -1, axis=0), atol=1e-7)
            move = elem("a:moveTo")
            move.append(point(ring[0, 0]))
            path.append(move)
            for _, a, b, c in ring:
                seg = elem("a:cubicBezTo")
                seg.extend([point(a), point(b), point(c)])
                path.append(seg)
            path.append(elem("a:close"))
        paths.append(path)
        geom.append(paths)
        pr.replace(pr.find(qn("a:prstGeom")), geom)
        return shape

    def pair(self, name, cx, cy, width, height, mode="amodal", thick=None,
             lw=1, angle=None):
        """Superposed transparent masks vs exclusive pixel ownership."""
        angle = angle or math.degrees(math.atan2(height*.81, width*.91))
        length = .935*width/math.cos(math.radians(angle))
        thick = thick or .105*width
        with self.group(name, "The two silhouettes depict distinct crossing instances."):
            a = curves(silhouette("blue", cx, cy, length, thick, angle, .53))
            b = curves(silhouette("indigo", cx, cy, length, thick, -angle, .58))
            if mode == "exclusive":
                arms, _ = divided_masks(a, b)
                self.vector(name+".A-exclusive", arms, A_FILL, A_EDGE, lw)
                self.vector(name+".B-exclusive", [b], B_FILL, B_EDGE, lw)
            else:
                self.vector(name+".A", [a], A_FILL, A_EDGE, lw, alpha=77)
                self.vector(name+".B", [b], B_FILL, B_EDGE, lw, alpha=62)
                if mode == "shared":
                    _, shared = divided_masks(a, b)
                    self.vector(name+".shared-pixels", [shared], "7468C4", B_EDGE, .55)
        return self.names[name]

    def cross(self, name, x, y, size=10):
        """A native plus rotated through 45 degrees. Always outside text."""
        mark = self.box(name, x-size/2, y-size/2, size, size, RED,
                        kind=MSO_SHAPE.CROSS, angle=45)
        mark.adjustments[0] = .395
        return mark

    def edge(self, name, a, b, ink=BLUE, lw=1.45, *, via=None, dash=None,
             end="med", start=None):
        """PowerPoint connectors, with two references and explicit 90° geometry.

        via=('x', value) is horizontal-vertical-horizontal. The rotated version
        via=('y', value) is vertical-horizontal-vertical. One-bend routes use
        via='hv' or 'vh'. All endpoint coordinates are in the page frame.
        """
        x1, y1, x2, y2 = a.x, a.y, b.x, b.y
        points = [(x1, y1)]
        turn = 0
        adjusted = None
        if abs(x1-x2) < .002 or abs(y1-y2) < .002:
            assert via is None, name
            if abs(x1-x2) < .002:
                x2 = x1
            if abs(y1-y2) < .002:
                y2 = y1
            kind = MSO_CONNECTOR.STRAIGHT
        else:
            assert via is not None, (name, x1, y1, x2, y2)
            kind = MSO_CONNECTOR.ELBOW
            if via == "hv":
                points.append((x2, y1))
            elif via == "vh":
                points.append((x1, y2))
                turn = 90
            elif via[0] == "x":
                points.extend([(via[1], y1), (via[1], y2)])
                adjusted = (via[1]-x1)/(x2-x1)
            elif via[0] == "y":
                points.extend([(x1, via[1]), (x2, via[1])])
                turn = 90
                adjusted = (via[1]-y1)/(y2-y1)
            else:
                raise ValueError(via)
        points.append((x2, y2))
        for u, v in zip(points, points[1:]):
            assert (u[0] == v[0]) != (u[1] == v[1]), (name, u, v)
        coords = (x1, y1, x2, y2)
        if turn:
            mx, my = (x1+x2)/2, (y1+y2)/2
            dx, dy = (y2-y1)/2, (x1-x2)/2
            coords = (mx-dx, my-dy, mx+dx, my+dy)
        line = self.shapes.add_connector(kind, *map(units, coords))
        flat(line)
        if turn:
            line.rotation = turn
        geometry = line.element.find("./p:spPr/a:prstGeom", NS)
        if via == "hv" or via == "vh":
            geometry.set("prst", "bentConnector2")
        if adjusted is not None:
            geometry.find(qn("a:avLst")).append(
                elem("a:gd", name="adj1", fmla=f"val {round(adjusted*100000)}"))
        links = line.element.find("./p:nvCxnSpPr/p:cNvCxnSpPr", NS)
        for key, anchor in (("a:stCxn", a), ("a:endCxn", b)):
            links.append(elem(key, id=anchor.shape.shape_id, idx=anchor.side))
        stroke(line, ink, lw, dash=dash, head=start, tail=end)
        self.routes.append(dict(name=name, source=a.shape.name, target=b.shape.name,
                                points=points, color=ink, dashed=bool(dash), width=lw))
        return self.mark(line, name)

    def measure(self, name, x1, x2, y, min_y, max_y, ink=SLATE, lw=.94):
        left = self.rule(name+".left", x1, min_y, x1, max_y, ink, .65)
        right = self.rule(name+".right", x2, min_y, x2, max_y, ink, .65)
        return self.edge(name, Endpoint(left, x1, y, 3), Endpoint(right, x2, y, 1),
                         ink, lw, start="med", end="med")

    def picture(self, key, x, y, w, bar, col):
        doc, _, desc = CROPS[key]
        png = self.photos[key]
        h = w * (doc[3]-doc[1])/(doc[2]-doc[0])
        n = "Input."+key
        with self.group(n+".image", desc):
            frame = self.box(n+".frame", x-1.8, y-1.8, w+3.6, h+3.6,
                             WHITE, col, .86, 4.2)
            pic = self.shapes.add_picture(BytesIO(png), units(x), units(y), units(w), units(h))
            self.mark(pic, n+".micrograph", f"{desc}. Native crop {doc}.")
            length = w*bar/(doc[2]-doc[0])
            self.rule(n+".pixel-bar", x, y+h+11, x+length, y+h+11, SLATE, 1.7)
            self.label(n+".pixel-unit", x+length+4, y+h+11, 38, f"{bar} px", 10,
                       SLATE, align="left")
        return frame


def headers(g):
    for j, x, w, title, size, paint_ in [
        (1, 7.5, 114, "1 · High-Resolution\nBrightfield\nMicroscopy", 11.5, SLATE_BG),
        (2, 127, 146, "2 · Dedicated\nFoundation Proposals", 12, SLATE_BG),
        (3, 279, 518, "3 · Dual-Scale Targeted Refinement", 13, BLUE_BG),
        (4, 803, 149.5, "4 · Hierarchical\nAssignment &\nDownstream Readouts", 12, AMBER_BG),
    ]:
        n = f"Stage{j}.heading"
        with g.group(n):
            g.box(n+".background", x, 7.5, w, 43.5, paint_, r=4.5)
            g.label(n+".name", x+2, 20.5 if j == 3 else 29.25, w-4, title, size,
                    INK, True, lead=13)
            if j == 3:
                g.label(n+".budget", x+3, 39, w-6,
                        "(3.08M added params: 2.84M core [0.94%] + 242.6K ChromaRim)",
                        11.5, SLATE)


def inputs(g):
    with g.group("Input.worm"):
        g.label("Input.worm.taxon", 7.5, 112, 106, "<i>C. elegans</i> worms", 11.5, INK, True)
        g.label("Input.worm.id", 7.5, 126, 106, "(BBBC010, C16)", 10.5, SLATE)
        worm = g.picture("worm", 22, 140, 76, 20, SLATE)
    with g.group("Input.diatom"):
        g.label("Input.diatom.taxon", 7, 271, 106, "<i>P. tricornutum</i>", 12, INK, True)
        g.label("Input.diatom.kind", 7, 285, 106, "diatoms", 11.5, INK, True)
        g.label("Input.diatom.id", 7, 298.5, 106, "(40T-3-17)", 10.5, SLATE)
        diatom = g.picture("diatom", 10, 310, 100, 50, SLATE)
    with g.group("Input.routing-key"):
        for k, yy, paint_, desc, dash in [
            ("core", 427, BLUE, "Core path", None),
            ("optional", 466, TEAL, "Optional path", "dash")]:
            n = "Input.legend."+k
            # A native line sample with source and terminal tick marks.
            l = g.circle(n+".origin", 24, yy, 1.8, paint_)
            r = g.rule(n+".tip", 75, yy-.2, 75, yy+.2, paint_, .25)
            g.edge(n+".sample", site(l, "R"), site(r, "L"), paint_, 1.6, dash=dash)
            g.label(n+".key", 8, yy+13, 83, desc, 10.5, SLATE)
    return worm, diatom


def flow_field(g, name, x, y, w, h, nx=5, ny=3, ink=BLUE, panel=True):
    """These small directional glyphs denote a vector field, not graph edges."""
    with g.group(name, "Schematic convergent components of the 2D flow field."):
        if panel:
            g.box(name+".field", x, y, w, h, "F6FAFF", LIGHT_BLUE, .6, 2)
        dx, dy = w/nx, h/ny
        for i in range(ny):
            for j in range(nx):
                px, py = x+(j+.5)*dx, y+(i+.5)*dy
                ux, uy = (nx-1)/2-j, (ny-1)/2-i
                k = name+f".v{i+1}-{j+1}"
                if ux == uy == 0:
                    g.circle(k, px, py, 1.05, ink)
                else:
                    ang = math.degrees(math.atan2(uy, ux*.73))
                    length = min(dx, dy)*.73
                    arrow = g.box(k, px-length/2, py-length*.267, length, length*.534,
                                  ink, kind=MSO_SHAPE.RIGHT_ARROW, angle=ang)
                    arrow.adjustments[0] = .36


def lock_badge(g, n, cx, cy):
    with g.group(n):
        g.box(n+".base", cx-26, cy-6.6, 52, 13.2, SLATE_BG, "C5D1DF", .55, 2.4)
        g.box(n+".shackle", cx-20, cy-4.5, 5.3, 6.6, None, SLATE, 1.15, 2.6)
        g.box(n+".lock", cx-21.6, cy-1.1, 8.5, 5.9, SLATE, r=1)
        g.circle(n+".keyhole", cx-17.35, cy+1.6, .91, WHITE)
        g.label(n+".word", cx-11.4, cy+.1, 36.5, "Frozen", 10, SLATE, True)


def proposals(g):
    left, width, cx = 132, 137, 200.5
    with g.group("Proposals.tiling", "Two identical native tiles. Half the width is shared."):
        g.box("Tiles.frame", left, 59, width, 105.5, WHITE, GREY_LINE, .8, 5)
        g.label("Tiles.title", left+1, 70, width-2, "50% Overlap Native Tiling", 10, SLATE, True)
        d = 48
        x = cx-.75*d
        y = 80
        # No overlapping opaque tile fills. The shared strip is exactly d/2.
        g.box("Tiles.extent", x, y, 1.5*d, d, SLATE_BG)
        g.box("Tiles.shared", x+d/2, y, d/2, d, "B9D2EF")
        g.box("Tiles.left", x, y, d, d, None, SLATE, .89)
        g.box("Tiles.right", x+d/2, y, d, d, None, SLATE, .89)
        g.label("Tiles.A", x+2, y+d/2, d/2-4, "A", 10.5, SLATE, True)
        g.label("Tiles.B", x+d+2, y+d/2, d/2-4, "B", 10.5, SLATE, True)
        g.measure("Tiles.half", x+d/2, x+d, 134, y+d, 137)
        g.label("Tiles.annotation", left+1, 143, width-2, "50% overlap", 10, BLUE, True)
        g.label("Tiles.geometry", left+1, 155, width-2, "(512 px tile, 256 px stride)", 10, SLATE)
    with g.group("Proposals.cell"):
        cp = g.box("Cell.frame", left, 173, width, 54, SLATE_BG, SLATE, 1, 5)
        g.label("Cell.branch", left+1, 191.5, width-2,
                "CPDINO Cell /\nOrganism Branch", 11.5, INK, True, lead=13)
        g.label("Cell.encoder", left+1, 214, width-2, "(DINOv3 ViT-L · 303.4M)", 10.5, SLATE)
    with g.group("Proposals.pool"):
        pool = g.box("Pool.frame", left, 240, width, 112, SLATE_BG, GREY_LINE, .85, 5)
        g.label("Pool.title", left+1, 258, width-2, "Flow-Relaxed\nCandidate Pool", 11.5,
                INK, True, lead=13)
        g.label("Pool.threshold", left+1, 278.5, width-2, "(flow_threshold = 0.0)", 10.5, SLATE)
        g.box("Pool.paper", left+6, 289, width-12, 57, WHITE, r=3.5)
        g.pair("Pool.candidates", 195, 314.5, 100, 45, thick=10.5, lw=1.12)
        g.mask("Pool.retained-fragment", "fragment", 247.5, 337, 19, 6.3, -22, "E3E8F0",
               SLATE, 1.1)
    g.edge("Route.cell-to-pool", site(cp, "B"), site(pool, "T"), BLUE, 1.6)
    with g.group("Proposals.organelle"):
        g.box("Org.frame", left, 361, width, 141, WHITE, TEAL, 1.05, 5, "dash")
        g.label("Org.title", left+1, 372.5, width-2, "Optional Organelle Branch", 10, PINE, True)
        g.label("Org.scope", left+1, 385, width-2, "(Organelle-Bearing Cells)", 10, SLATE)
        org = g.box("Org.backbone", left+2.5, 395, width-5, 31, SLATE_BG, GREY_LINE, .8, 3.5)
        g.label("Org.name", left+3, 404, width-6, "CPDINO Organelle Branch", 10, INK, True)
        g.label("Org.encoder", left+6, 416.5, width-12, "(DINOv3 ViT-L)", 10, SLATE)
        chl = g.box("Org.proposals", left+1, 437, width-2, 60, WHITE)
        g.label("Org.outputs", left+2, 449.8, width-4,
                "Initial Chloroplast Proposals\n& Frozen 2D Flow Field", 10, SLATE, lead=11.4)
        g.mask("Org.chloroplast", "rim", 168, 478, 46, 17, -18, MINT, TEAL, 1.1)
        flow_field(g, "Org.flow", 201, 463, 55, 17.5, 6, 2)
        lock_badge(g, "Org.lock", 228.5, 488.2)
        g.edge("Org.proposal-arrow", site(org, "B"), site(chl, "T"), TEAL, 1.3)
    return cp, pool, org, chl


def step(g, n, x, cy, total, num, title, ink, size=11, lead=None):
    with g.group(n+".heading"):
        disk = g.circle(n+".index", x+6.6, cy, 6.6, ink)
        g.label(n+".number", x+.4, cy-.12, 12.4, str(num), 10, WHITE, True)
        g.label(n+".text", x+17.7, cy, total-17.7, title, size, ink, True,
                align="left", lead=lead)
    return disk


def canonical_input(g):
    step(g, "Warp", 298, 124, 228, 1, "PCA Canonical Warp", BLUE, 11.5)
    # Even the detached candidate is transformed. Filtering occurs later.
    for j, (key, angle, fill, border, length, aligned) in enumerate([
            ("alignedA", 25, A_FILL, A_EDGE, 22.5, 42),
            ("alignedB", -25, B_FILL, B_EDGE, 22.5, 42),
            ("fragment", -24, "D1D8E3", SLATE, 12.8, 17)]):
        n = "Warp.candidate"+str(j+1)
        yc, h = 140.3+j*15.1, 12.7
        with g.group(n):
            native = g.mask(n+".tilted", key, 310.5, yc, length, 4.5, angle, fill, border, .79)
            grid = g.box(n+".grid", 336, yc-h/2, 49, h, "F9FBFF", GREY_LINE, .53)
            for i in range(1, 9):
                x = 336+i*49/9
                g.rule(n+f".grid-v{i}", x, yc-h/2, x, yc+h/2, "CAD9E7", .52)
            for i in (1, 2):
                row = yc-h/2+h*i/3
                g.rule(n+f".grid-h{i}", 336, row, 385, row, "CAD9E7", .52)
            g.mask(n+".aligned", key, 360.5, yc, aligned, 4.8, 0, fill, border, .86)
            g.edge(n+".rotate", Endpoint(native, 324, yc, 3), site(grid, "L"), BLUE, 1.15)
    g.label("Warp.sizes", 393, 154.5, 135,
            "<b>Diatoms:</b> 128×384\n<b>Worms:</b> 128×256 (F1/4)\nor 160×288 (F2/3)",
            10.5, SLATE, align="left", lead=12.5)
    g.label("Warp.nine-input-planes", 298, 190.9, 230.5,
            "<b>9 input planes:</b> 3 brightfield, proposal mask, SDF,\n"
            "neighbor context, centered logit, 2 co-rotated flows",
            10, SLATE, align="left", lead=12.2)


def network(g, n, left, right, top, step_size, box_w, box_h, layers, col,
            colors, show_scales=False):
    """A native U-shaped encoder–decoder. One skip per non-bottleneck level."""
    center = (left+right)/2
    prev_l = prev_r = None
    with g.group(n, "Encoder, bottleneck and decoder with corresponding skip connections."):
        for k in range(layers):
            y = top+k*step_size
            w = box_w*(1+k*.13)
            if show_scales:
                g.label(f"{n}.level{k+1}", left-box_w/2-24, y, 20,
                        f"1/{2**k}", 10, SLATE, True, align="right")
            if k == layers-1:
                half_span = w*(.98 if layers == 4 else 1.55)
                x1, x2 = center-half_span, center+half_span
                bottleneck = g.box(n+".bottleneck", x1, y-box_h/2, x2-x1, box_h, col,
                                   col, .64, 1.2)
                a = b = bottleneck
            else:
                offset = k*(right-left)*.121
                a = g.box(f"{n}.encoder{k+1}", left+offset-w/2, y-box_h/2,
                          w, box_h, colors[k], col, .72, 1.2)
                b = g.box(f"{n}.decoder{k+1}", right-offset-w/2, y-box_h/2,
                          w, box_h, colors[k], col, .72, 1.2)
                g.edge(f"{n}.skip{k+1}", site(a, "R"), site(b, "L"), col, .76,
                       dash="dash", end="sm")
            if k == 0:
                net_in, net_out = a, b
            else:
                # Center the down- and up-sampling arrows in the shared
                # footprint of the two adjacent blocks. Straight stems stay
                # legible even in the smaller 3-level ChromaRim schematic.
                begin = max(prev_l.left, a.left)
                end = min(prev_l.left + prev_l.width, a.left + a.width)
                assert end - begin >= units(3)
                dl = (begin+end)/25400
                dr = 2*center-dl
                g.edge(f"{n}.down{k}", site(prev_l, "B", dl), site(a, "T", dl),
                       col, .84, end="sm")
                g.edge(f"{n}.up{k}", site(b, "T", dr), site(prev_r, "B", dr),
                       col, .84, end="sm")
            prev_l, prev_r = a, b
    return net_in, net_out


def divider(g, name, x1, x2, y, col, arrow_color=None, link=None):
    if arrow_color:
        cx = (x1+x2)/2
        g.rule(name+".left", x1, y, cx-8, y, col, .63)
        g.rule(name+".right", cx+8, y, x2, y, col, .63)
        origin, target = (g.names[label] for label in link)
        g.edge(name+".next", Endpoint(origin, cx, y-4.9, 2),
               Endpoint(target, cx, y+4.9, 0), arrow_color, 1.49)
    else:
        g.rule(name, x1, y, x2, y, col, .63)


def canoninst(g):
    x, w = 290.5, 245
    with g.group("CanonInst", "Canonical warp, prediction and residual-only return to the native grid."):
        frame = g.box("Inst.frame", x, 81.5, w, 308.5, WHITE, BLUE, .9, 4.6)
        g.box("Inst.header", x+.55, 82, w-1.1, 30.8, BLUE_BG, r=4)
        g.label("Inst.name", x+2, 91, w-4, "CanonInst · 2.77M", 13, BLUE, True)
        g.label("Inst.role", x+2, 104.5, w-4, "4-Scale ResUNet · Canonical Completion",
                10.5, SLATE)
        with g.group("Inst.PCA"):
            canonical_input(g)
        with g.group("Inst.ResUNet"):
            step(g, "ResUNet", 298, 222, 225, 2, "4-Scale ResUNet", BLUE, 11.5)
            _, res = network(g, "Inst.scales", 329, 407, 236.5, 14, 13, 6.3, 4, BLUE,
                             ["DDEDFD", "A6CBF1", "6EA5E5"], True)
            delta = g.box("Inst.residual", 426.5, 230, 102, 55.5, BLUE_BG, LIGHT_BLUE, .62, 3.5)
            for i, (profile, col, ang) in enumerate([("blue", A_EDGE, 23), ("indigo", B_EDGE, -23)]):
                g.mask(f"Inst.residual.contour{i}", profile, 477.5, 243.2, 45, 5.2, ang,
                       None, col, .87)
            g.label("Inst.residual.caption", 427, 269, 101,
                    "Canonical boundary\n& crossing residual", 10, INK, True, lead=11.6)
            g.edge("Inst.to-residual", site(res, "R"), site(delta, "L", 236.5), BLUE, 1.18)
        divider(g, "Inst.warp-to-net", 298, 528, 210, LIGHT_BLUE, BLUE,
                ("Warp.nine-input-planes", "ResUNet.heading"))
        divider(g, "Inst.decoder-rule", 298, 455, 291.5, LIGHT_BLUE)
        with g.group("Inst.native"):
            step(g, "Anchor", 298, 306.4, 173, 3,
                 "Native-Grid SDF Anchor +\nBilinear Residual Unwarp", BLUE, 10.5, 11.6)
            anchor = g.box("Anchor.native-grid", 298, 321.4, 93.5, 33.7, BLUE_BG, "8AAED9", .77, 3)
            g.label("Anchor.native-label", 299, 338.5, 91.5,
                    "Unrotated\nnative-grid SDF\nanchor", 10, INK, True, lead=10.1)
            unwarp = g.box("Anchor.unwarp", 433, 321.4, 95.5, 33.7, BLUE_BG, "8AAED9", .77, 3)
            g.label("Anchor.unwarp-label", 433.5, 338.5, 94.5,
                    "<b>Bilinear residual</b>\n<b>unwarp</b>\n(residual only)", 10, INK, lead=10.1)
            add = g.circle("Anchor.add", 412.25, 338.25, 9, WHITE, BLUE, 1.23)
            g.rule("Anchor.plus-horizontal", 407.65, 338.25, 416.85, 338.25, BLUE, 1.57)
            g.rule("Anchor.plus-vertical", 412.25, 333.65, 412.25, 342.85, BLUE, 1.57)
            completed = g.box("Anchor.completed", 298, 364.5, 230.5, 20, BLUE_BG, BLUE, .79, 3)
            g.pair("Anchor.masks", 323, 374.5, 34, 14.5, thick=4, lw=.76)
            g.label("Anchor.completed-label", 345, 374.3, 179,
                    "Completed native masks {<i>m</i><sub><i>i</i></sub>}", 10.5, BLUE, True)
            g.edge("Anchor.SDF-bypass", site(anchor, "R"), site(add, "L"), BLUE, 1.33)
            g.edge("Anchor.inverse-to-sum", site(unwarp, "L"), site(add, "R"), BLUE, 1.33)
            g.edge("Anchor.sum-to-masks", site(add, "B"), site(completed, "T", 412.25), BLUE, 1.39)
        g.edge("Anchor.residual-only", site(delta, "B", 480.75), site(unwarp, "T"), BLUE, 1.39)
    return frame, anchor, completed


def q(i):
    return f"<i>q</i><sub>{i}</sub>"


def tau(t):
    return f"<i>τ</i><sub>{t}</sub>"


def quality(g):
    step(g, "Verify.quality", 559.5, 124, 141, 1, "Learned Quality Head", INDIGO, 11.5)
    g.label("Verify.example", 703, 124, 77.5, "Example scores", 10, SUBTLE, italic=True, align="right")
    g.label("Verify.loss", 555.5, 140.2, 228,
            q("<i>i</i>")+" ∈ [0, 1] · SmoothL1 vs best native-GT IoU", 10.5, SLATE)
    for i, (v, contour, fill, col) in enumerate([
            ("0.96", "blue", A_FILL, A_EDGE),
            ("0.93", "indigo", B_FILL, B_EDGE),
            ("0.27", "fragment", "D1D8E3", SLATE)], 1):
        x = 559.5+(i-1)*75.5
        k = f"Verify.q{i}"
        with g.group(k+".candidate"):
            g.box(k+".card", x, 150, 69, 34, INDIGO_BG if i != 3 else "FFF4F2",
                  LIGHT_INDIGO if i != 3 else "ECB7B6", .63, 3.5)
            if i == 3:
                g.mask(k+".fragment", contour, x+26, 159.8, 18, 6.4, -19, fill, col, .8)
                g.cross(k+".reject", x+48, 159.8, 11.5)
            else:
                g.mask(k+".mask", contour, x+34.5, 159.8, 37, 5.3, 16 if i==1 else -16,
                       fill, col, .94)
            g.label(k+".score", x+1, 175.3, 67, q(i)+" = "+v, 11, INK if i != 3 else RED, True)
    g.label("Verify.reject-rule", 559.5, 195.9, 220,
            "Reject "+q("<i>i</i>")+" < "+tau("q")+" (debris filtered)", 10.5, RED, True)


def suppression(g):
    step(g, "Verify.suppression", 559.5, 222, 223, 2, "Quality-Ranked Greedy Suppression",
         INDIGO, 11)
    g.label("Verify.space", 577, 235.4, 199, "(Native Space)", 10.5, SLATE, True, align="left")
    g.label("Verify.order", 558.5, 249.5, 119, "High → Low", 10.5, INK, True)
    g.label("Verify.survivors", 558.5, 263.5, 119, q(1)+" (0.96) > "+q(2)+" (0.93)", 10.5, SLATE)
    # The duplicate is a separate schematic example, not the rejected debris.
    g.mask("Verify.duplicate-outline", "blue", 725, 252.7, 79, 8.2, 20,
           None, RED, .95, dash="dash")
    g.pair("Verify.distinct", 719.3, 248, 71, 31, thick=7.7, lw=1)
    g.cross("Verify.duplicate-removed", 763.8, 264.5, 12.5)
    g.label("Verify.overlap-rule", 555.5, 285.2, 228,
            "<b>Suppress duplicates:</b> native IoU ≥ "+tau("iou")+"\nor containment ≥ "+tau("cov"),
            10.5, INK, lead=12)


def fork(g):
    step(g, "Verify.fork", 559.5, 316, 218, 3, "Post-Selection Output Fork", INDIGO, 11.5)
    for suffix, cy, title, explanation, mode in [
        ("amodal", 339, "Amodal Overlapping Masks", "(shared crossing pixels retained)", "shared"),
        ("exclusive", 371.5, "Global Per-Pixel Argmax", "(exclusive non-overlapping masks)", "exclusive"),
    ]:
        n = "Verify."+suffix
        with g.group(n):
            g.box(n+".panel", 559, cy-12.75, 215.5, 25.5, INDIGO_BG, r=3.5)
            g.pair(n+".masks", 582.5, cy, 38, 18, thick=5.3, mode=mode, lw=.82)
            g.label(n+".title", 604, cy-6, 169.5, title, 10.5, INK, True)
            g.label(n+".meaning", 604, cy+6, 169.5, explanation, 10, SLATE)
    g.box("Verify.or-background", 571, 349, 23, 12.5, WHITE, r=3)
    g.label("Verify.OR", 571, 355.3, 23, "OR", 10, INDIGO, True)
    g.rule("Verify.fork-span", 780, 339, 780, 371.5, INDIGO, .95)
    for i, y in enumerate((339, 371.5)):
        g.rule(f"Verify.fork-leg{i+1}", 774.5, y, 780, y, INDIGO, .95)
    return g.circle("Verify.selected", 780, 355.25, 1.9, INDIGO)


def canonverify(g):
    x, w = 552, 235
    with g.group("CanonVerify", "Quality cutoff, greedy suppression, then a choice of mask representation."):
        frame = g.box("Verify.frame", x, 81.5, w, 308.5, WHITE, INDIGO, .9, 4.6)
        g.box("Verify.header", x+.55, 82, w-1.1, 30.8, INDIGO_BG, r=4)
        g.label("Verify.name", x+2, 91, w-4, "CanonVerify · 64.9K", 13, INDIGO, True)
        g.label("Verify.role", x+1, 104.5, w-2,
                "Quality Head + Native-Space Greedy Suppression", 10, SLATE)
        with g.group("Verify.quality-filter"):
            quality(g)
        with g.group("Verify.native-suppression"):
            suppression(g)
        with g.group("Verify.output-choice"):
            output = fork(g)
        divider(g, "Verify.quality-to-suppression", 559, 780, 210, LIGHT_INDIGO, INDIGO,
                ("Verify.reject-rule", "Verify.suppression.heading"))
        divider(g, "Verify.suppression-to-fork", 559, 780, 303, LIGHT_INDIGO, INDIGO,
                ("Verify.overlap-rule", "Verify.fork.heading"))
    return frame, output


def core(g):
    g.box("Core.frame", 284.5, 59, 508.5, 337, "F7FAFE", "7098C9", 1, 6)
    g.label("Core.engine", 291, 70.3, 495,
            "Core Two-Module Refinement Engine · 2.84M", 13, BLUE, True)
    frame, anchor, completed = canoninst(g)
    verify, selected = canonverify(g)
    g.edge("Route.completed-to-CanonVerify", site(completed, "R"), site(verify, "L", 166),
           BLUE, 1.55, via=("x", 543.75))
    return frame, anchor, selected


def native_cues(g):
    n = "Rim.inputs"
    with g.group(n):
        cues = g.box(n+".frame", 290.5, 438, 143.5, 70, WHITE, "9CCEC4", .7, 3.7)
        g.label(n+".description", 292, 451.7, 140.5,
                "Frozen CPDINO Flow\n+ 1× Native RGB", 10.5, PINE, True, lead=11.5)
        flow_field(g, n+".frozen-flow", 297, 465.3, 36, 19, 4, 2, TEAL, True)
        for i, (col, edge) in enumerate([("F6BBB3", "B76562"), ("A5D8C8", TEAL), ("ADCEF0", BLUE)]):
            g.box(n+f".rgb-plane{i+1}", 300+i*4, 488+i*2.1, 21, 10.5, col, edge, .6, 1.1)
        for k, (word, yc) in enumerate([("Sobel gradient", 474), ("Local contrast", 494)]):
            g.box(n+f".cue{k+1}", 340, yc-7.7, 87, 15.4, TEAL_BG, "B1DBD0", .55, 2.3)
            g.label(n+f".cue-label{k+1}", 341, yc, 85, word, 10, PINE, True)
    return cues


def rim_floor(g):
    n = "Rim.floor"
    with g.group(n):
        box = g.box(n+".frame", 448, 438, 186, 70, WHITE, "9CCEC4", .7, 3.7)
        g.label(n+".model", 449, 451.7, 184,
                "1× Residual U-Net +\n1-px Radius Eroded Core Floor", 10.5, PINE, True, lead=11.5)
        _, output = network(g, "Rim.unet", 459.5, 506, 468, 10, 8.4, 4.5, 3,
                            TEAL, ["C1E8DD", "76C9B4"])
        outer = g.mask(n+".editable-rim", "rim", 577.5, 477.5, 73, 21.6, -8, MINT, TEAL, 1.03)
        g.mask(n+".protected-core", "rim", 577.5, 477.5, 60, 12.2, -8, DARK_MINT, PINE, .71)
        g.edge(n+".floor-rule", site(output, "R"), site(outer, "L", 481), TEAL, 1.15, via=("x", 523))
        for i, (x, w, fill, title) in enumerate([
                (453.5, 87.5, DARK_MINT, "Protected core"),
                (543.5, 86.5, MINT, "Editable rim")]):
            g.box(n+f".region{i+1}", x, 495.2, 8.2, 7.3, fill, PINE, .59, .95)
            g.label(n+f".region-label{i+1}", x+11.4, 499, w-11.4, title, 10, SLATE, align="left")
    return box


def rim_integration(g):
    n = "Rim.integration"
    with g.group(n):
        box = g.box(n+".frame", 648, 438, 139, 70, WHITE, "9CCEC4", .7, 3.7)
        flow = g.label(n+".process", 650, 446.8, 135, "Flow Integration", 10.5, PINE, True)
        with g.group(n+".masks"):
            for i, (cx, cy, ang) in enumerate([(688, 470, -14), (745, 470, -14)]):
                g.mask(n+f".proposal{i+1}", "rim", cx, cy, 49, 17, ang,
                       None, "58A794", .75, dash="dash")
                g.mask(n+f".refined{i+1}", "rim", cx, cy, 40, 11.5, ang,
                       "77CBB4", PINE, .92)
        g.edge(n+".decode", Endpoint(flow, 717.5, 455, 2),
               Endpoint(g.names[n+".masks"], 717.5, 464, 0), TEAL, 1.4)
        g.label(n+".outcome", 649, 493.7, 137,
                "Sharpened\nChloroplast Masks", 10.5, PINE, True, lead=11.5)
    return box


def chromarim(g):
    g.box("Rim.frame", 284.5, 413.5, 508.5, 119, TEAL_BG, TEAL, 1.04, 6)
    g.label("Rim.name", 289.5, 425.6, 498.5,
            "<sz=12.5>ChromaRim · 242.6K</sz> · Optional Within-Cohort 1× Residual U-Net · "
            "Subcellular Rim Refinement", 10.5, PINE, True)
    cues = native_cues(g)
    floor = rim_floor(g)
    masks = rim_integration(g)
    g.edge("Route.Rim-features", site(cues, "R"), site(floor, "L"), TEAL, 1.4)
    g.edge("Route.Rim-logits", site(floor, "R"), site(masks, "L"), TEAL, 1.4)
    g.label("Rim.calibration", 376, 519.5, 410,
            "Within-cohort native optics; requires calibration across batch/resolution shifts",
            10.5, PINE, italic=True)
    return cues, masks


def readouts(g):
    x, w, cx = 815, 137.5, 883.75
    with g.group("Readouts.morphology"):
        morph = g.box("Length.frame", x, 59, w, 145.5, AMBER_BG, AMBER, .95, 5)
        g.label("Length.title", x+1, 73.3, w-2, "Downstream Readouts", 11.5, BROWN, True)
        g.rule("Length.top-rule", x+8, 84, x+w-8, 84, "E8B28E", .63)
        g.label("Length.readout", x+2, 101, w-4, "Crossing-Aware Length\n& Area Quantification",
                11, INK, True, lead=12.6)
        g.label("Length.definition", x+1, 121, w-2, "(major-axis extent <i>L</i>)", 10.5, SLATE)
        g.box("Length.paper", x+6, 132, w-12, 66, WHITE, r=3.8)
        g.label("Length.L", cx-10, 139.5, 20, "L", 11.5, SLATE, True, True)
        g.measure("Length.extent", cx-49, cx+49, 147, 142, 155, SLATE, 1.03)
        g.mask("Length.major-axis-instance", "alignedA", cx, 174, 98, 11.5, 0,
               A_FILL, A_EDGE, 1.1, alpha=85, bend=.27)
        g.mask("Length.crossing-instance", "indigo", cx, 173, 73, 9.9, -32,
               B_FILL, B_EDGE, 1.06, alpha=59, bend=.27)
    with g.group("Readouts.assignment"):
        pair = g.box("Pair.frame", x, 214, w, 182, AMBER_BG, AMBER, .95, 5)
        g.label("Pair.name", x+2, 232, w-4, "Max Positive\nOverlap Pairing", 12,
                BROWN, True, lead=13.4)
        g.rule("Pair.top-rule", x+8, 250, x+w-8, 250, "E8B28E", .63)
        g.label("Pair.host-input", x+2, 263, w-4, "Selected host-cell masks", 10, INDIGO, True)
        g.box("Pair.paper", x+6, 275, w-12, 51, WHITE, r=3.8)
        g.mask("Pair.host", "host", cx, 300.5, 106, 26, -12,
               INDIGO_BG, B_EDGE, 1.2, bend=.55)
        for i, (dx, dy) in enumerate([(-22, 5), (20, -4)]):
            g.mask(f"Pair.organelle{i+1}", "rim", cx+dx, 300.5+dy, 31.5, 12.4, -13,
                   "73C8AC", PINE, .89)
        g.label("Pair.relation", x+1, 342, w-2,
                "chloroplast → host cell\n(many-to-one allowed)", 10.5, SLATE, lead=12.3)
        g.rule("Pair.input-rule", x+8, 361, x+w-8, 361, "E8B28E", .63)
        g.label("Pair.chloroplast-input", x+1, 377.6, w-2, "ChromaRim / C0\nchloroplast masks",
                10.5, PINE, True, lead=11.6)
    with g.group("Readouts.optical-density"):
        od = g.box("OD.frame", x, 410, w, 122.5, AMBER_BG, AMBER, .95, 5)
        g.label("OD.name", x+1, 435, w-2,
                "Mask-Derived\nBlue-Channel\nOptical-Density Proxy", 11.5, BROWN, True, lead=13.5)
        g.box("OD.paper", x+6, 462, w-12, 45, WHITE, r=3.8)
        for i, (px, label, length) in enumerate([(853.3, "Predicted", 45), (914.5, "Human", 43)]):
            g.mask(f"OD.region{i+1}", "rim", px, 478, length, 15, -14,
                   "B2D3F5", BLUE, .9)
            g.mask(f"OD.channel{i+1}", "rim", px+.2, 477.9, 31, 8, -15,
                   "6098D4", None)
            g.label(f"OD.identity{i+1}", px-29, 498, 58, label, 10, SLATE)
        g.label("OD.scope", x+1, 519.3, w-2, "(same-image agreement)", 10.5, SLATE)
    g.edge("Route.pair-to-OD", site(pair, "B"), site(od, "T"), AMBER, 1.55)
    return morph, pair


def diagram(photos):
    g = Figure(photos)
    headers(g)
    worm, diatom = inputs(g)
    cell, pool, org, chl = proposals(g)
    inst, anchor, selected = core(g)
    cues, masks = chromarim(g)
    morph, pair = readouts(g)

    # Two source arrows enter the same CPDINO organism backbone. Both
    # organelle signals start separately on the diatom picture.
    g.edge("Route.worm-to-cell", site(worm, "R", 182), site(cell, "L", 182), BLUE, 1.62)
    g.edge("Route.diatom-to-cell", site(diatom, "R", 327), site(cell, "L", 212),
           BLUE, 1.62, via=("x", 121))
    g.edge("Route.diatom-to-organelle", site(diatom, "R", 362), site(org, "L"),
           TEAL, 1.52, via=("x", 121), dash="dash")
    rgb = g.label("Input.native-RGB", 158, 520.5, 85, "1× native RGB", 11, PINE, True)
    g.edge("Route.diatom-native-RGB", site(diatom, "B", 98), site(rgb, "L", 520.5),
           TEAL, 1.5, via="vh", dash="dash", end=None)
    g.edge("Route.RGB-to-ChromaRim", site(rgb, "R", 520.5), site(cues, "B"),
           TEAL, 1.5, via="hv", dash="dash")
    j = g.circle("Route.proposal-split", 277, 317, 1.9, BLUE)
    g.edge("Route.pool-to-split", site(pool, "R", 317), site(j, "L"), BLUE, 1.45, end=None)
    g.edge("Route.pool-to-warp", site(j, "T"), site(inst, "L", 145),
           BLUE, 1.45, via="vh")
    g.edge("Route.pool-to-SDF", site(j, "B"), site(anchor, "L"),
           BLUE, 1.45, via="vh")
    g.edge("Route.frozen-flow", site(chl, "R", 473), site(cues, "L"),
           TEAL, 1.46, dash="dash")
    j = g.circle("Route.selected-mask-split", 803.5, 263, 1.95, INDIGO)
    g.edge("Route.selected-masks", site(selected, "R"), site(j, "B"),
           INDIGO, 1.52, via="hv", end=None)
    g.edge("Route.masks-to-length", site(j, "T"), site(morph, "L", 171),
           INDIGO, 1.52, via="vh")
    g.edge("Route.host-to-pair", site(j, "R"), site(pair, "L", 263), INDIGO, 1.52)
    bypass = g.label("Org.C0-bypass", 427, 405.4, 223.5,
                     "C0 chloroplast masks if ChromaRim is off", 10.5, PINE, True)
    k = g.circle("Route.chloroplast-join", 803.5, 404.85, 1.95, TEAL)
    g.edge("Route.C0-source", site(chl, "R", 448), site(bypass, "L", 404.85),
           TEAL, 1.25, via=("x", 277), dash="dash", end=None)
    g.edge("Route.C0-to-join", site(bypass, "R", 404.85), site(k, "L"),
           TEAL, 1.25, dash="dash", end=None)
    g.edge("Route.ChromaRim-to-join", site(masks, "R"), site(k, "B"),
           TEAL, 1.52, via="hv", dash="dash", end=None)
    g.edge("Route.chloroplast-to-pair", site(k, "T"), site(pair, "L", 377.6),
           TEAL, 1.52, via="vh", dash="dash")
    return g



def add_notes(g):
    """Keep interpretation and provenance with the editable slide."""
    notes = g.slide.notes_slide.notes_text_frame
    notes.clear()

    def paragraph(text, first=False, heading=False):
        p = notes.paragraphs[0] if first else notes.add_paragraph()
        if not text:
            return
        ppr = p._p.get_or_add_pPr()
        if heading:
            ppr.append(elem("a:buNone"))
        else:
            ppr.set("marL", str(units(13)))
            ppr.set("indent", str(-units(11)))
            ppr.append(elem("a:buChar", char="•"))
        r = p.add_run()
        r.text = text
        r.font.name = FONT
        r.font.size = Pt(11 if heading else 10)
        r.font.bold = heading
        r.font.color.rgb = color(INK)

    paragraph("Notes", first=True, heading=True)
    for line in [
        "Both micrographs are native brightfield crops. The scale bars measure input pixels. "
        "The contours, flows and quality scores are schematic examples.",
        "CanonInst adds only the bilinearly unwarped residual to the native signed-distance "
        "anchor. The quality head uses bottleneck features, mask-pooled decoder features and "
        "proposal statistics. Its target is the best native ground-truth IoU.",
        "The score filter removes the 0.27 example before ranking. The red dashed duplicate "
        "illustrates a separate suppression decision. Containment uses the lower-ranked "
        "mask area as denominator. The exclusive decoder applies a 0.5 probability floor.",
        "CanonInst and CanonVerify contribute 2,774,545 and 64,897 parameters, respectively. "
        "Their sum is 0.94% of one 303.4M backbone. ChromaRim adds 242,577 for a total of "
        "3,082,019 additional parameters.",
        "ChromaRim adjusts foreground logits and retains the frozen flows. When it is "
        "disabled, C0 provides the chloroplast masks. Each chloroplast with positive host "
        "overlap goes to the cell with the largest overlap in pixels.",
        "Length is the major-axis extent. Optical density compares integrated blue-channel "
        "values under predicted and human chloroplast masks on the same image. This "
        "comparison measures mask agreement in the readout, without biochemical calibration.",
    ]:
        paragraph(line)
    paragraph("")
    paragraph("")
    paragraph("Sources", heading=True)
    for line in [
        "docs/paper/TABLES.tex, Tables 1–6, and docs/paper/MANUSCRIPT_OUTLINE.md, sections "
        "3.1–3.5. The latter gives the architecture and operating rules.",
        "docs/paper/fig5_bbbc010_roi_meta.json, C16 [262, 346, 432, 482]. "
        "docs/paper/fig2_qualitative_meta.json, 40T-3-17 [788, 1499, 1128, 1720].",
        "outputs/nestpose_v2_4fold/ contains decoder.py, two_module/, chroma.py and "
        "train_chroma.py. See also outputs/bbbc010_generalization/two_module/network.py.",
        "src/nestpose/phenotypes.py, best_parents, and docs/paper/scripts/fig4_data.py. "
        "Layout reference in assets/fig1_architecture_paperbanana.png.",
    ]:
        paragraph(line)


def package_metadata(g):
    """Drop the stock template thumbnail and replace its 4:3, zero-slide metadata."""
    package = g.p.part.package
    for rel in list(package._rels.values()):
        if rel.reltype == RT.THUMBNAIL:
            package.drop_rel(rel.rId)
    props = g.p.core_properties
    props.last_modified_by = props.author
    props.comments = "Figure 1. Native editable diagram with two brightfield crops."
    # Date the design by the source revision, also on reproducible rebuilds.
    stamp = datetime.fromtimestamp(Path(__file__).stat().st_mtime, timezone.utc)
    props.created = props.modified = stamp.replace(tzinfo=None, microsecond=0)
    g.slide.name = props.title
    extended = package.part_related_by(RT.EXTENDED_PROPERTIES)
    app = ET.fromstring(extended.blob)
    for child in list(app):
        app.remove(child)
    for key, value in [
        ("Application", "python-pptx"), ("PresentationFormat", "Widescreen (16:9)"),
        ("Slides", "1"), ("Notes", "1"), ("HiddenSlides", "0"),
        ("Paragraphs", str(sum(len(t["lines"]) for t in g.texts))),
        ("Words", str(sum(len(s.split()) for t in g.texts for s, _ in t["lines"]))),
    ]:
        ET.SubElement(app, "{"+app.nsmap[None]+"}"+key).text = value
    extended.blob = ET.tostring(app, encoding="UTF-8", xml_declaration=True, standalone=True)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def plain(s):
    """Normalize typographic equivalences and layout spaces, preserving order."""
    return "".join(unicodedata.normalize("NFKC", s).split())


def verify_master(g, master):
    """Check the actual saved OOXML tree, including every connector reference."""
    require(not g.errors, "\n".join(g.errors))
    with ZipFile(master) as z:
        require(z.testzip() is None, "Damaged PowerPoint archive")
        pages = [f for f in z.namelist() if re.fullmatch(r"ppt/slides/slide\d+.xml", f)]
        require(pages == ["ppt/slides/slide1.xml"], "Expected exactly one figure")
        root = ET.fromstring(z.read(pages[0]))
        ppt = ET.fromstring(z.read("ppt/presentation.xml"))
        size = ppt.find("p:sldSz", NS)
        require((int(size.get("cx")), int(size.get("cy"))) == (SLIDE_W, SLIDE_H), "Slide dimensions")
        notes = ET.fromstring(z.read("ppt/notesSlides/notesSlide1.xml"))
        paragraphs = notes.xpath("//p:sp[p:nvSpPr/p:nvPr/p:ph[@type='body']]/p:txBody/a:p",
                                 namespaces=NS)
        expected = g.slide.notes_slide.notes_text_frame.paragraphs
        require(len(expected) == len(paragraphs), "Incomplete notes")
        for item, para in zip(expected, paragraphs):
            require("".join(para.itertext()) == item.text, "Notes text changed")
            if item.text in {"Notes", "Sources"}:
                require(para.find("a:r/a:rPr", NS).get("b") == "1", "Notes heading")
            elif item.text:
                require(para.find("a:pPr/a:buChar", NS) is not None, "Missing notes bullet")
        media = [z.read(f) for f in z.namelist() if f.startswith("ppt/media/")
                 or f.lower().endswith((".jpeg", ".jpg", ".png", ".svg", ".emf"))]
        require(Counter(media) == Counter(g.photos.values()), "Expected the two original PNGs only")

    props = root.xpath("//p:cNvPr", namespaces=NS)
    ids = [e.get("id") for e in props]
    require(len(set(ids)) == len(ids) == len(g.names)+1, "Non-unique object IDs")
    names = {e.get("name"): e.get("id") for e in props if e.get("name")}
    require(set(names) == set(g.names), "Missing or duplicated Selection Pane names")
    for item, obj in g.names.items():
        require(names[item] == str(obj.shape_id), item)
    require(len(root.findall(".//p:pic", NS)) == 2, "Unexpected picture count")
    require(not root.xpath("//a:normAutofit|//a:spAutoFit|//p:oleObj|//a:blipFill", namespaces=NS),
            "Automatic text resizing, embedded object or bitmap shape fill")
    labels = root.xpath("//p:sp[p:txBody//a:t]", namespaces=NS)
    require(len(labels) == len(g.texts), "Label count")
    for el, label in zip(labels, g.texts):
        lines = ["".join(p.itertext()) for p in el.findall("p:txBody/a:p", NS)]
        require(lines == [s for s, _ in label["lines"]], "Text mismatch in "+label["name"])
    connectors = {e.find("p:nvCxnSpPr/p:cNvPr", NS).get("name"): e
                  for e in root.findall(".//p:cxnSp", NS)}
    require(len(connectors) == len(g.routes), "Connector count")
    for route in g.routes:
        name = route["name"]
        e = connectors[name]
        for link, endpoint in [("stCxn", "source"), ("endCxn", "target")]:
            anchor = e.find("p:nvCxnSpPr/p:cNvCxnSpPr/a:"+link, NS)
            require(anchor is not None and anchor.get("id") == names[route[endpoint]],
                    f"Broken {endpoint} in {name}")
        path = route["points"]
        require(all((a[0] == b[0]) != (a[1] == b[1]) for a, b in zip(path, path[1:])),
                "Non-orthogonal path in "+name)

    # Both square outlines, the shaded strip and witness lines share the same
    # native edges. Verify in EMUs to avoid rounding to a rendered pixel.
    t1, t2, band, ruler = [g.names["Tiles."+k] for k in ("left", "right", "shared", "half")]
    require(t1.height == t2.height == t1.width == t2.width == band.height and
            t1.top == t2.top == band.top and t2.left == band.left == ruler.left and
            2*(t2.left-t1.left) == t1.width == 2*band.width == 2*ruler.width and
            ruler.left+ruler.width == t1.left+t1.width, "Overlap dimension")
    ln = connectors["Tiles.half"].find("p:spPr/a:ln", NS)
    require(all(ln.find("a:"+k, NS).get("type") == "triangle" for k in ("headEnd", "tailEnd")),
            "Double-ended overlap arrow")
    sp_count = len(root.findall(".//p:sp", NS))
    fonts = root.xpath("//a:rPr/a:latin/@typeface", namespaces=NS)
    sizes = [float(v)/100 for v in root.xpath("//a:rPr/@sz", namespaces=NS)]
    require(set(fonts) <= {FONT, MATH_FONT} and min(sizes) >= 10, "Text style out of spec")
    return {
        "slide_count": 1, "slide_inches": [13.333, 7.5], "canvas_emu": [SLIDE_W, SLIDE_H],
        "top_level": len(g.shapes), "groups": len(root.findall(".//p:grpSp", NS)),
        "pictures": 2, "shapes_including_labels": sp_count, "text_boxes": len(labels),
        "freeforms": len(root.findall(".//a:custGeom", NS)), "connectors": len(connectors),
        "bound_connector_ends": 2*len(connectors), "native_leaf_shapes": sp_count+len(connectors),
        "all_objects_including_groups": len(g.names), "fonts": sorted(set(fonts)),
        "font_pt": [min(sizes), max(sizes)], "tile_side_pt": t1.width/12700,
        "shared_width_pt": band.width/12700, "measured_width_pt": ruler.width/12700,
        "microscopy_sha256": {k: sha(v) for k, v in g.photos.items()},
    }



# The private profile is also effective on LibreOffice 7.3, which may ignore
# filter JSON passed on the command line. Never alter a user's normal profile.
LOSSLESS_PROFILE = """<?xml version="1.0" encoding="UTF-8"?>
<oor:items xmlns:oor="http://openoffice.org/2001/registry"
 xmlns:xs="http://www.w3.org/2001/XMLSchema"
 xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
<item oor:path="/org.openoffice.Office.Common/Filter/PDF/Export">
 <prop oor:name="UseLosslessCompression" oor:op="fuse"><value>true</value></prop>
 <prop oor:name="ReduceImageResolution" oor:op="fuse"><value>false</value></prop>
 <prop oor:name="Quality" oor:op="fuse"><value>100</value></prop>
 <prop oor:name="ExportNotesPages" oor:op="fuse"><value>false</value></prop>
 <prop oor:name="ExportBookmarks" oor:op="fuse"><value>false</value></prop>
</item>
</oor:items>
"""


def call(*args, logs):
    proc = subprocess.run(list(map(str, args)), capture_output=True, text=True, timeout=150)
    logs.append({"command": list(map(str, args)), "returncode": proc.returncode,
                 "stderr": proc.stderr.strip()})
    if proc.returncode:
        raise RuntimeError(f"{proc.args[0]} failed\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout


def render(master, pdf, svg, png, work, logs):
    profile = work/"impress"
    (profile/"user").mkdir(parents=True)
    (profile/"user/registrymodifications.xcu").write_text(LOSSLESS_PROFILE, encoding="utf-8")
    call("soffice", "-env:UserInstallation="+profile.as_uri(), "--headless", "--convert-to",
         "pdf", "--outdir", work, master, logs=logs)
    master.with_suffix(".pdf").replace(pdf)
    call("inkscape", pdf, "--pages=1", "--export-type=svg", "--export-plain-svg",
         "--export-filename="+str(svg), logs=logs)
    call("pdftoppm", "-png", "-r", "300", "-singlefile", pdf, png.with_suffix(""), logs=logs)

    # Keep Inkscape's geometry, typeset positions and live text. Specify physical
    # dimensions and cross-platform font fallbacks in the portable SVG.
    doc = ET.parse(str(svg))
    root = doc.getroot()
    root.set("width", "13.333in")
    root.set("height", "7.5in")
    root.set("role", "img")
    root.set("aria-labelledby", "figure-title figure-description")
    for i, (tag, key, description) in enumerate([
        ("title", "figure-title", "NestPose architecture"),
        ("desc", "figure-description",
         "Brightfield images of worms and diatoms feed a CPDINO proposal branch. "
         "CanonInst completes candidates and CanonVerify selects masks. Optional "
         "ChromaRim refines diatom chloroplasts. The readouts describe morphology, "
         "organelle assignment and same-image blue-channel optical-density agreement."),
    ]):
        piece = ET.Element("{"+NS["svg"]+"}"+tag, id=key)
        piece.text = description
        piece.tail = "\n  "
        root.insert(i, piece)
    # LibreOffice crops a fraction of a point off the PDF background path.
    # Place opaque white underneath it, right to all four SVG page edges.
    white = ET.Element("{"+NS["svg"]+"}rect", id="page-white", x="0", y="0",
                       width="100%", height="100%", fill="#FFFFFF")
    white.set("shape-rendering", "crispEdges")
    white.tail = "\n  "
    root.insert(2, white)
    for el in root.xpath("//svg:tspan[@style]", namespaces=NS):
        style = el.get("style")
        for family in (FONT, MATH_FONT):
            key = f"font-family:'{family}'"
            style = style.replace(key+";", key+",Arial,sans-serif;")
        el.set("style", style)
    doc.write(str(svg), encoding="UTF-8", xml_declaration=True)
    return root


def pixel_fingerprint(data):
    with Image.open(BytesIO(data)) as img:
        if "A" in img.getbands():
            require(img.getchannel("A").getextrema() == (255, 255), "Crop opacity changed")
        return img.size, sha(img.convert("RGB").tobytes())


def inspect_labels(g, svg, root, logs):
    """Measure actual ink in the exported SVG, matching text runs by reading order."""
    raw = call("inkscape", svg, "--query-all", logs=logs)
    # Inkscape reports visual bounds at 96 CSS pixels per inch.
    query = {}
    for line in raw.splitlines():
        k, x, y, w, h = line.split(",")
        query[k] = [float(v)*72/96 for v in (x, y, w, h)]
    runs_iter = iter(t for t in root.xpath("//svg:text", namespaces=NS)
                     if plain("".join(t.itertext())))
    lines, boxes, reserves = [], [], []
    for item in g.texts:
        name = item["name"]
        x, y, w, h = item["box"]
        require(x >= 0 and y >= 0 and x+w <= 959.98 and y+h <= 540, f"Off slide: {name}")
        boxes.append((name, x, y, x+w, y+h))
        for wanted, _ in item["lines"]:
            actual, xs, ys = "", [], []
            while actual != plain(wanted):
                node = next(runs_iter)
                a, b, c, d = query[node.get("id")]
                xs.extend((a, a+c))
                ys.extend((b, b+d))
                actual += plain("".join(node.itertext()))
                require(plain(wanted).startswith(actual), f"Changed text in {name}")
            ink = min(xs), min(ys), max(xs), max(ys)
            reserve = min(ink[0]-x, ink[1]-y, x+w-ink[2], y+h-ink[3])
            require(reserve >= 0, f"Ink outside {name} by {-reserve:.3f} pt")
            reserves.append(reserve)
            lines.append((name, *ink))
    require(next(runs_iter, None) is None, "Unexpected text in SVG")

    def separation(u, v):
        return max(u[0], v[0])-min(u[2], v[2]), max(u[1], v[1])-min(u[3], v[3])

    clearances = []
    for array in (lines, boxes):
        for index, (key, *bbox) in enumerate(array):
            for other, *bbox2 in array[:index]:
                dx, dy = separation(bbox, bbox2)
                require(dx >= 0 or dy >= 0, f"Text collision: {key} and {other}")
                if key != other and array is lines:
                    clearances.append(math.hypot(max(dx, 0), max(dy, 0)))
    gaps = []
    for edge in g.routes:
        pts = edge["points"]
        for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
            seg = min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)
            for key, *bbox in lines:
                dx, dy = separation(bbox, seg)
                gap = math.hypot(max(dx, 0), max(dy, 0))-edge["width"]/2
                require(gap > 0, f"Connector {edge['name']} crosses {key}")
                gaps.append(gap)
    return {"checked_lines": len(lines), "min_ink_inset_pt": round(min(reserves), 3),
            "min_separate_label_ink_gap_pt": round(min(clearances), 3),
            "min_connector_stroke_to_text_pt": round(min(gaps), 3),
            "ink_bounds_pt": lines, "overflows": 0, "text_collisions": 0,
            "connector_stroke_text_collisions": 0}


def inspect_exports(g, pdf, svg, root, png, work, logs):
    info = call("pdfinfo", pdf, logs=logs)
    require(re.search(r"(?m)^Pages:\s+1\s*$", info), "PDF page count")
    size = re.search(r"Page size:\s+([\d.]+) x ([\d.]+) pts", info)
    require(size and abs(float(size[1])-13.333*72) < .03
            and abs(float(size[2])-540) < .03, "PDF page dimensions")
    font_lines = call("pdffonts", pdf, logs=logs).splitlines()[2:]
    require(font_lines and all(re.search(r"\byes\s+yes\s+yes\s+\d+\s+\d+$", row.strip())
                               for row in font_lines), "Missing PDF font subset or Unicode map")
    expected = plain("".join(s for l in g.texts for s, _ in l["lines"]))
    payload = call("pdftotext", "-raw", pdf, "-", logs=logs)
    require(plain(payload) == expected, "PDF character loss or change in reading order")
    texts = root.xpath("//svg:text", namespaces=NS)
    require(plain("".join("".join(n.itertext()) for n in texts)) == expected,
            "SVG character loss or change in reading order")

    # Re-extract both rasters from each vector document. Equal dimensions and
    # RGB SHA-256 identify every original pixel, independently of PNG encoding.
    expected_photos = Counter(pixel_fingerprint(v) for v in g.photos.values())
    call("pdfimages", "-png", pdf, work/"extracted", logs=logs)
    recovered = Counter(pixel_fingerprint(p.read_bytes()) for p in work.glob("extracted-*"))
    require(recovered == expected_photos, "PDF changed one or both input pictures")
    svg_photos = []
    for item in root.xpath("//svg:image", namespaces=NS):
        href = item.get("{http://www.w3.org/1999/xlink}href") or item.get("href")
        require(href and href.startswith("data:image/png;base64,"), "Unexpected SVG picture")
        svg_photos.append(pixel_fingerprint(base64.b64decode(href.split(",", 1)[1])))
    require(Counter(svg_photos) == expected_photos, "SVG changed one or both input pictures")
    with Image.open(png) as im:
        im.load()
        dpi = im.info["dpi"]
        require(im.size == (4000, 2250) and all(abs(v-300) < .1 for v in dpi),
                "Incorrect PNG pixel grid or density")
        require(all(im.getpixel((i, j)) == (255, 255, 255)
                    for i in [0, im.width-1] for j in [0, im.height-1]), "Page background")
        pixels = im.size
    return {"pdf_page_pt": [float(size[1]), float(size[2])], "pdf_fonts": font_lines,
            "svg_path_count": len(root.findall(".//svg:path", NS)), "svg_live_text": len(texts),
            "png_size": pixels, "png_dpi": dpi, "ordered_nonspace_characters": len(expected),
            "pixel_exact_photos_in_each_export": len(svg_photos),
            "typography": inspect_labels(g, svg, root, logs)}



def save_checked(src, dest):
    """Stage in the target directory, then replace only the named deliverable."""
    if dest.is_symlink():
        raise RuntimeError(f"Refusing to replace a symbolic link: {dest}")
    with tempfile.NamedTemporaryFile(dir=dest.parent, prefix="."+dest.name+".",
                                     delete=False) as handle:
        tmp = Path(handle.name)
        try:
            with src.open("rb") as incoming:
                shutil.copyfileobj(incoming, handle)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.chmod(0o664)
        require(sha(src.read_bytes()) == sha(tmp.read_bytes()), f"Copy error: {dest}")
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def build(crops, destination, qa=None):
    destination = destination.resolve()
    photos = microscopy(crops, destination/(MASTER+".pptx"))
    g = diagram(photos)
    add_notes(g)
    package_metadata(g)
    logs = []
    with tempfile.TemporaryDirectory(prefix="nestpose-fig1-") as temp:
        work = Path(temp).resolve()
        master = work/(MASTER+".pptx")
        pdf, svg, png = (work/(STEM+"."+extension) for extension in ["pdf", "svg", "png"])
        g.p.save(master)
        report = {"pptx": verify_master(g, master)}
        root = render(master, pdf, svg, png, work, logs)
        report["export"] = inspect_exports(g, pdf, svg, root, png, work, logs)
        report["commands"] = logs
        destination.mkdir(exist_ok=True, parents=True)
        files = (master, pdf, svg, png)
        report["sha256"] = {p.name: sha(p.read_bytes()) for p in files}
        for item in files:
            dst = destination/item.name
            save_checked(item, dst)
            require(sha(dst.read_bytes()) == report["sha256"][item.name], f"Readback error: {dst}")
        if qa:
            qa.mkdir(exist_ok=True, parents=True)
            ledger = {"units": "pt", "objects": [
                dict(id=shape.shape_id, name=n, kind=ET.QName(shape.element).localname,
                     box=[round(v/12700, 5) for v in
                          (shape.left, shape.top, shape.width, shape.height)])
                for n, shape in g.names.items()],
                "texts": g.texts, "routes": g.routes}
            for name, data in [("verification.json", report), ("native-layout.json", ledger)]:
                (qa/name).write_text(json.dumps(data, indent=2, ensure_ascii=False)+"\n",
                                     encoding="utf-8")
    ppt, exports = report["pptx"], report["export"]
    print(f"{ppt['native_leaf_shapes']} native objects including {ppt['text_boxes']} labels "
          f"and {ppt['connectors']} connectors, plus 2 pictures. {ppt['groups']} groups.")
    print(f"{exports['typography']['checked_lines']} lines verified. "
          f"{exports['ordered_nonspace_characters']} ordered non-space characters in PDF and SVG.")
    print("Two exact RGB crops in each vector export. PNG 4000 x 2250 at 300 dpi.")
    for filename in report["sha256"]:
        print(destination/filename)
    return report


def main():
    parser = argparse.ArgumentParser(description="Build and verify the editable NestPose figure.")
    parser.add_argument("--crops-dir", type=Path, default=DEFAULT_CROPS,
                        help="Folder holding fig1_{worm,diatom}_crop.png")
    parser.add_argument("--output-dir", type=Path, default=REPO/"assets",
                        help="Write the four verified assets here")
    parser.add_argument("--qa-dir", type=Path,
                        help="Optionally write geometry, connector and export checks here")
    args = parser.parse_args()
    build(args.crops_dir, args.output_dir, args.qa_dir)


if __name__ == "__main__":
    main()

