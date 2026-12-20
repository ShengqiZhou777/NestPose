"""Training-only parent geometry and alternatives from frozen predictions."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from fields import prediction, roster, truth

from nestpose.metrics import _matching, instance_overlap
from nestpose.phenotypes import Instances, assign_parents, instance_regions

OUT = Path("outputs/archive/shape_priors")
SOURCES = [
    "cpdino_native",
    "nfr_full",
    "sam_half",
    "convnext_unet",
    "cyto3_tuned",
    "microsam_ais_tuned",
]


def geometry(mask: np.ndarray) -> dict:
    pts = np.column_stack(np.nonzero(mask)).astype(np.float32)
    y, x = pts.mean(0)
    vals = np.linalg.eigvalsh((pts - [y, x]).T @ (pts - [y, x]) / len(pts))
    short, long = 4 * np.sqrt(np.maximum(vals, 0))
    convex = np.zeros_like(mask, np.uint8)
    cv2.fillConvexPoly(convex, cv2.convexHull(pts[:, ::-1].copy().astype(np.int32)), 1)
    n, _, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    large = int((stats[1:, 4] >= max(16, 0.05 * len(pts))).sum())
    return {
        "aspect": long / max(short, 1),
        "long": long,
        "area": len(pts),
        "solidity": len(pts) / max(1, convex.sum()),
        "parts": large,
        "num_components": n - 1,
    }


def survey(row: dict) -> list:
    if row["split"] != "train":
        raise ValueError("training only")
    cv2.setNumThreads(1)
    gt, gc = map(Instances.from_mask, truth(row))
    parent, kids = map(Instances.from_mask, prediction(row))
    gl, links = assign_parents(gt, gc), assign_parents(parent, kids)
    maps = []
    for a, b in ((gt, parent), (gc, kids)):
        g, p = _matching(instance_overlap(a, b), 0.5)
        maps.append(dict(zip(p, g, strict=True)))
    pm, cm = maps
    cross = gc.overlap(kids)
    aux = {}
    for k in SOURCES:
        other = Instances.from_mask(prediction(row, k)[1])
        aux[k] = (kids.overlap(other), other.areas)
    rows = []
    for j, (label, box, mask) in enumerate(instance_regions(parent)):
        idx = np.flatnonzero(links.parent == j)
        i = pm.get(j)
        valid = i is not None
        gt_idx = np.flatnonzero(gl.parent == i) if valid else np.array([], int)
        match_count = sum(cm.get(k, -1) in gt_idx for k in idx)
        entry = {
            "field": row["id"],
            "fold": row["fold"],
            "reactor": row["reactor"],
            "parent": label,
            "gt_parent": int(gt.ids[i]) if valid else -1,
            "n_gt": len(gt_idx) if valid else -1,
            "n_pred": len(idx),
            "correct": match_count,
            "border": any(
                s.start == 0 or s.stop == w
                for s, w in zip(box, parent.mask.shape, strict=True)
            ),
            **geometry(mask),
        }
        if len(idx):
            union = kids.areas[idx].sum()
            support = cross[:, idx].sum(1)
            covered = support[gt_idx] / gc.areas[gt_idx]
            entry["can_split"] = bool((covered >= 0.5).sum() >= 2)
            entry["min_inside"] = float(
                (links.overlap_pixels[idx] / kids.areas[idx]).min()
            )
            entry["child_fraction"] = float(union / parent.areas[j])
            entry["merged_correct"] = bool(
                (
                    (support[gt_idx] / (gc.areas[gt_idx] + union - support[gt_idx]))
                    >= 0.5
                ).any()
            )
            entry["child_hits"] = sum(k in cm for k in idx)
            for k, (inter, areas) in aux.items():
                overlap = inter[idx].sum(0)
                substantial = (overlap >= 0.15 * union) & (overlap >= 0.4 * areas)
                entry[k] = int(substantial.sum())
                entry[k + "_cover"] = overlap.max(initial=0) / union
        rows.append(entry)
    return rows


def main():
    with ProcessPoolExecutor(4) as pool:
        df = pd.DataFrame(
            [
                z
                for field in pool.map(
                    survey, [r for r in roster() if r["split"] == "train"]
                )
                for z in field
            ]
        )
    df.to_csv(OUT / "survey.csv", index=False)
    single = df[(df.n_pred == 1) & (df.min_inside >= 0.8) & (df.area >= 50)].copy()
    double = df[df.n_pred == 2].copy()
    print(
        "parents",
        len(df),
        "single",
        len(single),
        "true multi",
        (single.n_gt >= 2).sum(),
        "potential",
        single.can_split.sum(),
    )
    print("double", len(double), "matched >=2", (double.correct >= 2).sum())
    print(pd.crosstab([double.n_gt, double.child_hits], double.merged_correct))
    for k in SOURCES:
        z = single[single[k] >= 2]
        w = double[double[k + "_cover"] >= 0.75]
        print(
            k,
            "split n/multi/possible",
            len(z),
            (z.n_gt >= 2).sum(),
            z.can_split.sum(),
            "merge n/gt1/strict_true",
            len(w),
            (w.n_gt == 1).sum(),
            (w.correct >= 2).sum(),
        )
    print(
        single.groupby(pd.cut(single.aspect, [-1, 4, 6, 8, 10, 50]), observed=True).agg(
            n=("n_gt", "size"),
            multi=("n_gt", lambda x: (x >= 2).sum()),
            possible=("can_split", "sum"),
        )
    )
    print(
        single.groupby(
            pd.cut(single.solidity, [0, 0.65, 0.8, 0.9, 0.95, 1.01]), observed=True
        ).agg(
            n=("n_gt", "size"),
            multi=("n_gt", lambda x: (x >= 2).sum()),
            possible=("can_split", "sum"),
        )
    )


if __name__ == "__main__":
    main()
