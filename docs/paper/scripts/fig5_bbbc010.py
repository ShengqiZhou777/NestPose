"""Render Figure 5 after running fig5_data.py. All crops start from the same w2 pixels."""
import cv2
import numpy as np
from matplotlib.colors import to_rgb
from PIL import Image
from skimage.measure import find_contours

from fig5_data import C0, FULL, OUT, SAM, load_well
from figure_style import BLUE, GREEN, INK, LIGHT, ORANGE, SLATE, TEXT, Plate, clean, prob
from oof_sources import ASSETS, read

TW, TH = 600, 480
LEFTS = [64 + 618*j for j in range(5)]
TOPS = [1470, 2058]


def scores(p, d):
    p.panel(64, 176, "A", "Overall panoptic quality", "Pooled PQ (%) with pointwise 95% bootstrap CIs")
    p.panel(1270, 176, "B", "Detection at IoU ≥ 0.75", "")
    p.panel(2305, 176, "C", "Crossing morphology", "Major-axis length and area MAE")
    original = d["arms"]
    direct = d["p1b_anchor"]["arms"]["DirectUnwarp"]
    arms = {k: v for k, v in original.items() if k != FULL}
    arms["direct"] = dict(label="DirectUnwarp", pq=direct["pq"], ap75=direct["ap75"],
                          cross10_r75=direct["cross_r75"])
    arms[FULL] = dict(original[FULL], label="NativeAnchor Full")
    count = d["cohort"]["crossing_ge10"]
    n = d["amodal_minus_c0"]["cross10_r75"]["wells"]
    p.text(1278, 240, f"Crossing R75 (≥10 px, {count} worms, {n} wells)", 8.95, TEXT)
    p.text(64, 313, "Method", 9.1, TEXT, True)
    p.text(812, 313, "PQ (%)", 9.1, TEXT, True, "center")
    ax = p.ax(529, 360, 568, 560)
    rx = p.ax(1280, 360, 918, 560)
    for a in (ax, rx):
        clean(a, "x")
        a.set_ylim(6.5, -.5)
        a.set_yticks([])
        for j in [.5, 1.5, 2.5, 3.5, 4.5, 5.5]:
            a.axhline(j, color="#EBF0F5", lw=.5, zorder=0)
    ax.set(xlim=(82.55, 89.1), xticks=[83, 85, 87, 89])
    rx.set(xlim=(55, 98), xticks=[60, 70, 80, 90])
    for j, (arm, a) in enumerate(arms.items()):
        col = {C0: BLUE, FULL: GREEN, "flow0": ORANGE}.get(arm, SLATE)
        bold = arm in [FULL, C0]
        yy = 360+(j+.5)*80
        p.text(64, yy, a["label"], 9.05, col if bold else INK, bold)
        s = a["pq"]
        v = s["value"]
        lo, hi = s["ci95"]
        ax.errorbar(v, j, xerr=[[v-lo], [hi-v]], fmt="o", ms=7.1, color=col, mew=1.1,
                    mec="white", elinewidth=1.35, capsize=3.5, zorder=4)
        p.text(1220, yy, f"{v:.2f}", 9, col if bold else TEXT, True, "right")
        for key, marker, color, sign in [("cross10_r75", "o", GREEN, -1), ("ap75", "D", BLUE, 1)]:
            val = a[key]["value"]
            rx.plot(val, j, marker=marker, color=color, mec="white", mew=.8, ms=7.6 if sign < 0 else 6.45)
            rx.text(val+sign*1.38, j, f"{val:.2f}", ha="right" if sign < 0 else "left",
                    va="center", fontsize=8.7, color=color, fontweight="bold" if bold else "normal",
                    bbox=dict(facecolor="white", ec="none", pad=.24))
    p.text(1280, 313, "●  Crossing R75 (%)", 8.9, GREEN, True)
    p.text(1764, 313, "◆  Overall AP75 (%)", 8.9, BLUE, True)
    delta = d["amodal_minus_c0"]
    q, r, a = [delta[k] for k in ("pq", "cross10_r75", "ap75")]
    control = d["p1b_anchor"]["full_minus_reference"]["DirectUnwarp"]
    pq, cr = control["pq"], control["cross_r75"]
    p.text(64, 1040, f'Full vs DirectUnwarp    +{pq["delta_pp"]:.2f} pp    ·    {pq["wins"]}/{pq["losses"]} W/L',
           9.45, GREEN, True)
    p.text(64, 1112, "P1-B    "+prob(pq["p_holm"], True), 9.15)
    p.text(64, 1192, f'Full vs C0   +{q["delta"]:.2f} pp   ·   {q["wins"]}/{q["losses"]} W/L   ·   '+prob(q["p_holm"], True),
           8.8, TEXT)
    p.text(1280, 1040, f'R75 vs DirectUnwarp   +{cr["delta_pp"]:.2f} pp', 9.35, GREEN, True)
    p.text(1280, 1112, f'vs C0    R75 +{r["delta"]:.2f} pp   ·   AP75 +{a["delta"]:.2f} pp', 8.85, INK)
    p.text(1280, 1192, f'R75    {r["wins"]}/{r["losses"]}/{r["ties"]} W/L/T   ·   '+prob(r["p"]), 8.7, TEXT)
    morphology(p, d)


def morphology(p, d):
    common = d["common_crossing"]
    arms = d["arms"]
    start = 2306
    columns = [2708, 2895, 3130]
    p.text(start, 313, "MAE", 9.1, TEXT, True)
    for x, label, col in zip(columns, ["C0", "Full", "Change"], [BLUE, GREEN, TEXT]):
        p.text(x, 313, label, 9.1, col, True, "right")
    for y, paired in [(412, False), (741, True)]:
        p.line(start, y-53, 3135, y-53, LIGHT)
        p.text(start, y, "Common matches" if paired else "All matches", 10.1, INK, True)
        if paired:
            text = f'{common["worms"]} worms in {common["wells"]} wells'
        else:
            text = f'{arms[C0]["matched_cross10"]} C0 and {arms[FULL]["matched_cross10"]} Full matches'
        p.text(start, y+62, text, 9, TEXT)
        for j, (key, label, digits) in enumerate([("length", "Length (px)", 2), ("area", "Area (px²)", 1)]):
            yy = y+139+80*j
            metric = "cross10_"+key+"_mae_px"
            if paired:
                a, b, change = [common[key][k] for k in ("c0", "full", "reduction_pct")]
            else:
                a, b = [arms[m][metric]["value"] for m in (C0, FULL)]
                change = d["amodal_minus_c0"][metric]["reduction_pct"]
            p.text(start, yy, label, 9.15, INK)
            for x, txt, color in zip(columns, [f'{a:.{digits}f}', f'{b:.{digits}f}', f'−{change:.1f}%'],
                                     [BLUE, GREEN, GREEN]):
                p.text(x, yy, txt, 9.45, color, True, "right")
    stats = common["length"]
    assert all(common["area"][k] == stats[k] for k in ("wins", "losses", "ties"))
    p.text(start, 1040, f'{stats["wins"]}/{stats["losses"]}/{stats["ties"]} W/L/T for both MAEs', 9.35, GREEN, True)
    p.text(start, 1112, "Paired by GT worm within well", 9.1, TEXT)
    p.text(start, 1192, "Matches require IoU ≥ 0.50", 9.1, TEXT)


def blend(raw, masks, targets):
    """Color only the current column's own mask pixels. No reference image is an input."""
    output = raw.astype(float).copy()
    colors = dict(zip(targets, [BLUE, ORANGE]))
    ids = [i+1 for i, m in enumerate(masks) if m.any()]
    outlines = []
    support = np.zeros((TH, TW), bool)
    for i in sorted(ids, key=lambda k: k in colors):
        native = masks[i-1]
        mask = cv2.resize(native.astype("uint8"), (TW, TH),
                          interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
        support |= mask
        rgb = np.array(to_rgb(colors.get(i, SLATE))) * 255
        main = i in colors
        alpha = .53 if main else .21
        output[mask] = output[mask]*(1-alpha) + (.73*rgb + .27*255)*alpha
        # Marching squares on the native binary mask. Do not smooth or edit the instances.
        for contour in find_contours(native, .5, fully_connected="high"):
            xy = (contour[:, ::-1]+.5)*[TW/native.shape[1], TH/native.shape[0]]-.5
            outlines.append((np.rint(16*xy).astype("int32"), rgb, main))
    for points, rgb, main in outlines:
        closed = np.array_equal(points[0], points[-1])
        for width, color in [(5 if main else 2, np.full(3, 245.)), (3 if main else 1, rgb)]:
            line = np.zeros((TH, TW), "uint8")
            cv2.polylines(line, [points], closed, 255, width, cv2.LINE_AA, shift=4)
            hits = line > 0
            support |= hits
            a = (line[hits, None]/255.) * (1. if main else .7)
            output[hits] = output[hits]*(1-a) + color*a
    out = np.rint(output).astype("uint8")
    assert np.array_equal(out[~support], raw[~support])
    return out


def tiles(record):
    im, stacks, meta = load_well(record["well"])
    assert meta["sha256"] == record["sha256"]
    x0, y0, x1, y1 = record["crop_xyxy"]
    assert (x1-x0)*TH == (y1-y0)*TW
    lo, hi = record["display_limits"]
    crop = im[y0:y1, x0:x1]
    assert lo <= crop.min() and crop.max() <= hi
    raw = cv2.resize((crop.astype(float)-lo)*255/(hi-lo), (TW, TH), interpolation=cv2.INTER_LINEAR)
    raw = np.repeat(np.rint(raw).astype("uint8")[:, :, None], 3, axis=2)
    images = [raw]
    for k in ("GT", SAM, C0, FULL):
        labels = record["gt_ids"] if k == "GT" else [r["pred_id"] for r in record["methods"][k]["worms"]]
        current = stacks[k][:, y0:y1, x0:x1]
        assert (np.flatnonzero(current.any((1, 2)))+1).tolist() == record["visible_ids"][k]
        images.append(blend(raw, current, labels))
    # Square bar ends. The fractional left pixel conserves the requested length.
    length = record["scale_bar_px"]*TW/(x1-x0)
    right, y = TW-21, TH-24
    left = right-int(length)
    for image in images:
        image[y-5:y+5, left-3:right+2] = (23, 37, 55)
        image[y-3:y+3, left:right] = 255
        image[y-3:y+3, left-1] = np.rint(np.array([23, 37, 55]) +
                                        (length % 1)*np.array([232, 218, 200]))
    return images


def examples(p, data):
    heads = ["Raw brightfield", "Ground truth · amodal", "Cellpose-SAM v2 · 3k",
             "CPDINO 3k · C0", "NestPose · amodal"]
    for left, label in zip(LEFTS, heads):
        p.text(left+TW/2, 1408, label, 9.65, GREEN if label == heads[-1] else INK, True, "center")
    panels = []
    for y, row in zip(TOPS, data["examples"]):
        desc = [row["well"]+"   ·   "+row["control"].replace("_", " "),
                f"GT {row['gt_ids'][0]} + {row['gt_ids'][1]}   ·   {row['gt_pair_overlap_px']} px shared"]
        desc += [f'Mean IoU   {row["methods"][k]["pair_mean_iou50"]:.4f}' for k in (SAM, C0, FULL)]
        for j, (left, image, label) in enumerate(zip(LEFTS, tiles(row), desc)):
            # figimage places these pixels without a second resize or an axes extent change.
            p.fig.figimage(image, xo=left, yo=p.h-y-TH, origin="upper", zorder=1)
            panels.append((left, y, image))
            p.text(left+TW/2, y+TH+46, label, 9.05, GREEN if j == 4 else INK, j in (0, 4), "center")
    return panels


def render():
    data = read(OUT)
    cohort = data["cohort"]
    p = Plate(3200, 2820)
    p.text(64, 58, r"BBBC010    /    $\it{C.\ elegans}$", 11.2, INK, True)
    p.text(3136, 58, f'{cohort["wells"]} OOF wells on one plate     /     {cohort["worms"]:,} worms     /     '
           f'{100*cohort["crossing_any"]/cohort["worms"]:.1f}% with ≥1 shared pixel', 9.5, TEXT, False, "right")
    p.line(64, 111, 3136, 111, LIGHT)
    scores(p, data)
    p.line(64, 1255, 3136, 1255, LIGHT)
    p.text(64, 1327, "Post hoc selected crossing-worm rescues (out-of-fold, amodal ground truth)", 10.8, INK, True)
    p.text(3136, 1327, "Full = two-module amodal", 9.25, GREEN, True, "right")
    panels = examples(p, data)
    p.line(64, 2642, 3136, 2642, LIGHT)
    p.text(64, 2700, "Pair mean IoU uses full-well matches at IoU ≥ 0.50. Unmatched worms score zero.", 8.6, TEXT)
    p.text(3136, 2700, "20 px scale bars    ·    Blue and orange mark the target pair.", 8.6, TEXT, False, "right")
    p.text(64, 2772, "A–C   Amodal GT   ·   Paired Wilcoxon tests by well   ·   Nominal unless marked Holm", 8.45, TEXT)
    p.text(3136, 2772, "W/L/T denotes wins, losses and ties. Slate marks other instances.", 8.45, TEXT, False, "right")
    path = "fig5_bbbc010_generalization.png"
    p.save(path, OUT)
    with Image.open(ASSETS / path) as im:
        rgb = np.asarray(im.convert("RGB"))
        for x, y, pixels in panels:
            assert np.array_equal(rgb[y:y+TH, x:x+TW], pixels), (x, y)
    print("All 10 saved panels pixel-identical to verified composites.")


if __name__ == "__main__":
    render()
