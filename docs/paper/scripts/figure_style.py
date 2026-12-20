"""Shared physical layout and checks for the OOF paper figures. Coordinates in 300-dpi pixels."""
import itertools

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
import numpy as np
from PIL import Image

from oof_sources import ASSETS, digest

DPI = 300
BLUE, GREEN, ORANGE, SLATE = "#1752A1", "#0C827B", "#C86428", "#64748B"
INK, TEXT, LIGHT, GRID = "#14283F", "#405368", "#B8C6D4", "#DFE6ED"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7,
    "axes.edgecolor": LIGHT, "axes.labelcolor": TEXT, "axes.labelsize": 9,
    "axes.axisbelow": True, "xtick.color": TEXT, "ytick.color": TEXT,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "xtick.major.size": 0,
    "ytick.major.size": 0, "xtick.major.pad": 4, "ytick.major.pad": 4,
    "grid.linewidth": .55, "grid.color": GRID, "lines.solid_capstyle": "round",
    "text.color": INK, "figure.dpi": DPI, "savefig.dpi": DPI,
})


def prob(p, holm=False, digits=3):
    value, power = f"{p:.{digits-1}e}".split("e")
    name = r"p_{\mathrm{Holm}}" if holm else "p"
    return rf"${name} = {value}\times 10^{{{int(power)}}}$"


def num(x, decimals=2):
    return f"{x:.{decimals}f}".replace("-", "−")


class Plate:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w/DPI, h/DPI))

    def ax(self, x, y, w, h):
        return self.fig.add_axes([x/self.w, 1-(y+h)/self.h, w/self.w, h/self.h])

    def text(self, x, y, label, size=9, color=INK, bold=False, ha="left", **kwargs):
        return self.fig.text(x/self.w, 1-y/self.h, label, ha=ha, va="center", fontsize=size,
                             fontweight="bold" if bold else "normal", color=color, **kwargs)

    def line(self, x0, y0, x1, y1, color=GRID, lw=.65):
        self.fig.add_artist(Line2D([x0/self.w, x1/self.w], [1-y0/self.h, 1-y1/self.h],
                                   transform=self.fig.transFigure, lw=lw, color=color))

    def panel(self, x, y, letter, title, subtitle):
        self.text(x, y, letter, 15, INK, True)
        self.text(x+76, y, title, 12, INK, True)
        self.text(x+76, y+63, subtitle, 8.8, TEXT)

    def save(self, name, source):
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        boxes = [(o.get_text(), o.get_window_extent(renderer))
                 for o in self.fig.findobj(Text) if o.get_visible() and o.get_text().strip()
                 and o.get_window_extent(renderer).width > 0]
        issues = []
        for t, a in boxes:
            if min(a.x0, a.y0, self.w-a.x1, self.h-a.y1) < 3:
                issues.append(("outside", t, a.bounds))
        for (t, a), (s, b) in itertools.combinations(boxes, 2):
            if a.overlaps(b):
                issues.append(("overlap", t, s, tuple(round(v) for v in a.bounds),
                               tuple(round(v) for v in b.bounds)))
        if issues:
            raise ValueError(issues)
        path = ASSETS / name
        self.fig.savefig(path, metadata={"Title": path.stem, "Source": source.name,
                         "Description": f"Source JSON SHA-256 {digest(source)}"})
        with Image.open(path) as im:
            assert im.size == (self.w, self.h), im.size
            assert np.allclose(im.info["dpi"], DPI, atol=.01)
            assert digest(source) in im.info["Description"]
            assert im.convert("RGBA").getchannel("A").getextrema() == (255, 255)
            assert im.getpixel((0, 0))[:3] == (255, 255, 255)
        print(name, self.w, self.h, len(boxes), "visible text elements,", len(issues), "issues")
        plt.close(self.fig)


def clean(ax, grid="y"):
    ax.spines["left"].set_visible(False)
    ax.grid(axis=grid)


def pairplot(ax, a, b, labels, limits, ticks, ylabel):
    clean(ax)
    ax.set(xlim=(-.26, 1.26), ylim=limits, yticks=ticks)
    ax.set_ylabel(ylabel, labelpad=6)
    if limits[0] < 0:
        ax.axhline(0, color=SLATE, lw=.95, ls=(0, (4, 3)))
    ax.set_xticks([0, 1], labels)
    ax.tick_params(axis="x", pad=6)
    for t, col in zip(ax.get_xticklabels(), (BLUE, GREEN)):
        t.set_color(col)
        t.set_fontweight("bold")
    ax.plot([0, 1], np.stack([a, b]), color=SLATE, lw=.78, alpha=.36, zorder=1)
    for x, arr, col in [(0, a, BLUE), (1, b, GREEN)]:
        ax.scatter(np.full(len(arr), x), arr, s=16, color=col, edgecolors="white",
                   linewidths=.35, alpha=.84, zorder=2)
        ax.plot([x-.105, x+.105], [np.mean(arr)]*2, lw=2.1, color=col, zorder=3)
        ax.scatter(x, np.mean(arr), s=41, marker="D", color=col, edgecolor="white",
                   linewidth=.8, zorder=4)
