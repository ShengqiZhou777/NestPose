"""Training diagnostic for residual cell edges and recoverable area at fixed IDs."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
from fields import truth
from geometry import morph_group
from inputs import development, masks
from prepare import match_indices
from survey import OUT, geometry

from nestpose.phenotypes import Instances, assign_parents, instance_regions


def inspect(task) -> list:
    row, source = task
    cv2.setNumThreads(1)
    if row["split"] != "train":
        raise ValueError
    a, c = map(Instances.from_mask, masks(row, source))
    g = Instances.from_mask(truth(row)[0])
    mapping = match_indices(g, a)
    owner = assign_parents(a, c).parent
    results = []
    kernel = np.ones((3, 3), np.uint8)
    for j, (mid, box, m) in enumerate(instance_regions(a)):
        border = any(
            s.start == 0 or s.stop == v for s, v in zip(box, a.mask.shape, strict=True)
        )
        kind = morph_group(geometry(m), border)
        record = {
            "field": row["id"],
            "source": source,
            "group": kind,
            "parent": mid,
            "matched": mid in mapping,
        }
        if mid in mapping:
            k = mapping[mid]
            crop = tuple(slice(max(0, s.start - 5), s.stop + 5) for s in box)
            inside = (a.mask[crop] == mid).astype(np.uint8)
            gt = g.mask[crop] == g.ids[k]
            empty = a.mask[crop] == 0
            intersection = (inside & gt).sum()

            def iou(n, overlap, gt_area=g.areas[k]):
                return overlap / (n + gt_area - overlap)

            prior = iou(inside.sum(), intersection)
            record["iou"] = prior
            record["area_ratio"] = inside.sum() / g.areas[k]
            for radius in [1, 3]:
                fg = cv2.erode(inside, kernel, iterations=radius, borderValue=1).astype(
                    bool
                )
                bg = cv2.dilate(inside, kernel, iterations=radius).astype(bool) & empty
                eroded = inside.astype(bool) & ~fg
                missed = bg & gt
                extra = eroded & ~gt
                oracle = (inside.astype(bool) & ~extra) | missed
                record[f"oracle{radius}"] = iou(oracle.sum(), (oracle & gt).sum())
                if radius == 1:
                    added = inside.astype(bool) | bg
                    record["dilate"] = iou(added.sum(), (added & gt).sum())
                    record["erode"] = iou(fg.sum(), (fg & gt).sum())
                else:
                    foreign = (
                        cv2.dilate(inside, kernel, iterations=radius).astype(bool)
                        & gt
                        & ~empty
                        & ~inside.astype(bool)
                    )
                    record["lost_other"] = int(foreign.sum())
                    record["lost_bg"] = int(missed.sum())
                    record["extra"] = int(extra.sum())
                    kid_bg = bg & np.isin(c.mask[crop], c.ids[owner == j])
                    record["escaped"] = int(kid_bg.sum())
                    record["escaped_true"] = int((kid_bg & gt).sum())
        results.append(record)
    return results


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        tasks = [(r, s) for r in development("train") for s in ("full119", "d4")]
        table = pd.DataFrame([x for v in pool.map(inspect, tasks) for x in v])
    table.to_csv(OUT / "parent_probe.csv", index=False)
    print(
        table.groupby(["source", "group"])[
            ["matched", "iou", "area_ratio", "erode", "dilate", "oracle1", "oracle3"]
        ]
        .mean()
        .round(4)
        .to_string()
    )
    print(
        table.groupby("source")[
            ["lost_bg", "lost_other", "extra", "escaped", "escaped_true"]
        ].sum()
    )
