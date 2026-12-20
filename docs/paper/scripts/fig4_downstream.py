"""Render Figure 4 after running fig4_data.py in the same environment."""
import numpy as np

from fig4_data import OUT
from figure_style import (BLUE, GREEN, INK, LIGHT, ORANGE, SLATE, TEXT,
                          Plate, clean, num, pairplot, prob)
from oof_sources import read


def values(data, k):
    return np.array([[row["chloroplast"]["median_absolute_relative_error_pct"][m][k]
                      for row in data["fields"].values()] for m in ("C0", "ChromaRim")])


def length(p, data):
    d = data["cell_length"]
    r, s = [d["methods"][m] for m in ("C0", "Full")]
    p.panel(66, 176, "A", "Cell length error structure",
            f'{d["common_n"]:,} common matches   ·   {d["crossing_n"]:,} crossing   ·   {d["noncrossing_n"]:,} non-crossing')
    ax = p.ax(203, 356, 398, 577)
    a, b = np.array([[row["cell_methods"][key]["signed_bias_common_px"]
                      for row in data["fields"].values()] for key in ("C0", "Full")])
    pairplot(ax, a, b, ["C0", "Full"], (-18, 10.5), [-15, -10, -5, 0, 5, 10],
             "Mean signed error per field (px)")
    start, x0, x1 = 661, 1287, 1523
    p.text(start, 332, "Metric (px or %)", 9.3, TEXT, True)
    p.text(x0, 332, "C0", 9.5, BLUE, True, "right")
    p.text(x1, 332, "Full", 9.5, GREEN, True, "right")
    p.line(start, 371, x1, 371)
    rows = [
        ("Pooled bias", "pooled_bias_px", d["reduction_pct"]),
        ("Overall MAE", "overall_mae_px", d["mae_reduction_pct"]),
        ("Crossing MAE", "crossing_mae_px", None),
        ("Non-crossing MAE", "noncrossing_mae_px", None),
        ("Crossing bias", "crossing_bias_px", None),
        ("Non-crossing bias", "noncrossing_bias_px", None),
        ("Shortfall < −20 px", "severe_pct", None),
        ("Overshoot > +20 px", "overshoot_pct", None),
        ("Median of field means", "median", None),
    ]
    for j, (name, key, change) in enumerate(rows):
        y = 415 + j*72
        bad = key in ("noncrossing_bias_px", "noncrossing_mae_px", "overshoot_pct")
        if j in [2, 6, 8]:
            p.line(start, y-36, x1, y-36)
        p.text(start, y, name, 9.15, INK)
        if change is not None:
            p.text(1092, y, f'−{change:.1f}%', 8.85, GREEN, True, "right")
        for x, record, col in [(x0, r, BLUE), (x1, s, ORANGE if bad else GREEN)]:
            v = record["field_bias_px"]["median"] if key == "median" else record[key]
            label = num(v) + ("%" if key.endswith("_pct") else "")
            if key.endswith("bias_px") and v > 0:
                label = "+"+label
            p.text(x, y, label, 9.25, col, True, "right")
    p.line(67, 1056, 1523, 1056, LIGHT)
    up, closer = d["signed_field_shift"], d["absolute_field_bias_change"]
    for y, label, test, key in [(1124, "Upward signed shift", up, "positive"),
                                (1199, "Smaller |field bias|", closer, "negative")]:
        p.text(67, y, label, 9.7, INK, True)
        p.text(674, y, f'{test[key]}/{test["n"]-test[key]} fields', 9.6, TEXT)
        p.text(1518, y, prob(test["p"]), 9.6, INK, False, "right")
    p.text(67, 1285, f'Five original arms   ·   {d["excluded_n"]} cells excluded, including {d["excluded_crossing_n"]} crossings', 8.85, TEXT)


def comparison(p, x, y, a, b, suffix, size):
    p.text(x, y, num(a)+suffix, size, BLUE, True)
    p.text(x+258, y, "→", size, SLATE, False, "center")
    p.text(x+333, y, num(b)+suffix, size, GREEN, True)


def ablation(p, data):
    d, tuned = data["ablation"], data["p1a_selector"]
    p.panel(1646, 176, "B", "Two-module and P1-A selector ablations",
            "Cell PQ with pointwise 95% CIs   ·   P1-A tuned on validation")
    labels = [("C0", "C0"), ("Flow0", "Flow0"), ("PCA", "CanonInst 1:1"),
              ("Heuristic", "Fixed NMS"), ("Tuned-Heur-CProb", "Tuned CProb"),
              ("Tuned-Heur-AreaCProb", "Tuned AreaCProb"), ("Full", "CanonVerify Full")]
    p.text(1652, 330, "Method", 9.4, TEXT, True)
    p.text(2290, 330, "Cell PQ (%)", 9.25, TEXT, True, "center")
    for x, name in [(2697, "PQ"), (2848, "FP"), (2980, "FN"), (3135, "R75*")]:
        p.text(x, 330, name, 9.2, TEXT, True, "right")
    ax = p.ax(2060, 374, 456, 545)
    clean(ax, "x")
    ax.set(xlim=(81.6, 88.1), xticks=[82, 84, 86, 88], ylim=(6.5, -.5), yticks=[])
    for j, (key, name) in enumerate(labels):
        y = 374+(j+.5)*545/7
        col = {"C0": BLUE, "Flow0": ORANGE, "Full": GREEN}.get(key, SLATE)
        highlight = key in ("Full", "C0")
        if key.startswith("Tuned"):
            r = tuned["arms"][key]
            v, ci, cross = r["pq"]["value"], r["pq"]["ci95"], r["cross_r75"]["value"]
        else:
            r = d["arms"][key]
            v, ci, cross = r["pq_pct"], r["pq_ci95_pct"], r["cross_r75_pct"]
        ax.errorbar(v, j, xerr=[[v-ci[0]], [ci[1]-v]], fmt="D" if key.startswith("Tuned") else "o",
                    ms=6.7, mec="white", mew=1, color=col, elinewidth=1.3, capsize=3.4)
        p.text(1652, y, name, 9.05, col if highlight else INK, highlight)
        for x, value in [(2697, num(v)), (2848, str(r["fp"])), (2980, str(r["fn"])), (3135, num(cross))]:
            p.text(x, y, value, 9.0, col if highlight else TEXT, highlight or x == 2697, "right")
    p.line(1652, 998, 3135, 998, LIGHT)
    for y, ref in [(1063, "CProb"), (1138, "AreaCProb")]:
        r = tuned["full_minus_reference"]["Tuned-Heur-"+ref]["pq"]
        p.text(1652, y, "Full vs "+ref, 9.3, INK, True)
        p.text(2140, y, f'+{r["delta_pp"]:.2f} pp', 9.4, GREEN if ref=="CProb" else TEXT, True)
        lo, hi = r["ci95_pp"]
        p.text(2420, y, f'[{num(lo)}, {num(hi)}]', 9.15, TEXT)
        test = rf"$p_{{\mathrm{{Holm}}}} = {r['p_holm']:.4f}$" if ref == "CProb" else rf"$p = {r['p']:.3f}$"
        p.text(3135, y, test, 9.25, INK, False, "right")
    a, f = [d["arms"][k] for k in ("C0", "Full")]
    p.text(1652, 1218, f'Cell recall at IoU 0.50    {a["recall_pct"]:.2f}% → {f["recall_pct"]:.2f}%   ·   C0 → Full', 9.25, TEXT)
    p.text(1652, 1285, "* Crossing recall (%) at IoU 0.75   ·   ΔPQ uses unrounded scores", 8.85, TEXT)


def optics(p, data):
    d = data["chloroplast"]["blue_OD"]
    a, b = values(data, "blue_OD")
    p.panel(66, 1431, "C", "Chloroplast optical density",
            "Mask-derived integrated blue optical-density proxy (same-image agreement)")
    ax = p.ax(218, 1600, 700, 700)
    clean(ax, "both")
    ax.spines["left"].set_visible(True)
    ax.set(xlim=(0, 8.2), ylim=(0, 8.2), xticks=np.arange(0, 9, 2), yticks=np.arange(0, 9, 2))
    ax.set_xlabel("C0 error (%)", color=BLUE, labelpad=6, fontweight="bold")
    ax.set_ylabel("ChromaRim error (%)", color=GREEN, labelpad=7, fontweight="bold")
    ax.plot([0, 8.2], [0, 8.2], color=SLATE, lw=1.05, ls=(0, (4, 3)))
    for mask, col, mark in [(b < a, GREEN, "o"), (b >= a, ORANGE, "D")]:
        ax.scatter(a[mask], b[mask], color=col, marker=mark, s=28, ec="white", lw=.58, alpha=.89, zorder=4)
    ax.text(.08, .9, "y = x", color=SLATE, transform=ax.transAxes, fontsize=9, style="italic")
    x = 998
    p.text(x, 1656, "Mean field error", 9.5, TEXT)
    comparison(p, x, 1738, d["C0"]["mean"], d["ChromaRim"]["mean"], "%", 12)
    p.text(x, 1829, f'−{d["reduction_pct"]:.1f}%', 17, GREEN, True)
    p.line(x, 1908, 1526, 1908)
    p.text(x, 1992, f'{d["wins"]} of {len(a)} fields', 11.5, GREEN, True)
    p.text(x, 2059, "below the diagonal", 9.3, TEXT)
    p.text(x, 2146, f'{d["losses"]} field above', 9.3, ORANGE, True)
    p.text(x, 2262, prob(d["p"]), 10)


def secondary(p, data):
    p.panel(1646, 1431, "D", "Chloroplast saturation and area",
            "Paired field medians of single-chloroplast absolute relative error")
    for x, key, title, limit, ticks in [
            (1807, "saturation", "Color saturation", 7.2, [0, 2, 4, 6]),
            (2544, "area", "Area", 15.7, [0, 5, 10, 15])]:
        a, b = values(data, key)
        d = data["chloroplast"][key]
        center = x+270
        p.text(center, 1605, title, 10.1, INK, True, "center")
        p.text(center, 1674, f'{a.mean():.2f}% → {b.mean():.2f}%   (−{d["reduction_pct"]:.1f}%)',
               9.3, GREEN, True, "center")
        ax = p.ax(x, 1755, 540, 470)
        pairplot(ax, a, b, ["C0", "ChromaRim"], (0, limit), ticks,
                 "Relative error (%)" if key == "saturation" else "")
        p.text(center, 2380, f'{d["wins"]}/{d["losses"]} W/L   ·   '+prob(d["p"]), 8.9, INK, False, "center")


def render():
    data = read(OUT)
    c = data["cohort"]
    p = Plate(3200, 2660)
    p.text(65, 58, r"$\it{P.\ tricornutum}$", 11.5, INK, True)
    p.text(3130, 58, f'{c["fields"]} OOF fields from two reactors     /     {c["cells"]:,} cells     /     '
           f'{c["chloroplasts"]:,} chloroplasts', 9.5, TEXT, False, "right")
    p.line(65, 111, 3135, 111, LIGHT)
    length(p, data)
    ablation(p, data)
    p.line(65, 1356, 3135, 1356)
    optics(p, data)
    secondary(p, data)
    p.line(65, 2460, 3135, 2460, LIGHT)
    rq = data["chloroplast_recognition"]
    p.text(66, 2526, f'C–D   {c["common_nonborder_chloroplasts"]:,} shared nonborder matches   ·   Mean of 43 field medians', 9, TEXT)
    p.text(3134, 2526, f'Chloroplast RQ    {rq["C0"]["rq_pct"]:.2f}% → {rq["Rim"]["rq_pct"]:.2f}%   ·   C0 → ChromaRim',
           9, TEXT, False, "right")
    p.text(66, 2601, "Paired Wilcoxon p values are unadjusted unless marked Holm (seven P1-A PQ contrasts).", 8.95, TEXT)
    p.text(3134, 2601, "Diamonds on paired lines show means.", 8.95, TEXT, False, "right")
    p.save("fig4_downstream_fidelity.png", OUT)


if __name__ == "__main__":
    render()
