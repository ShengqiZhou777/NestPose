"""Decompose strict multi-child recall, using only manual training fields."""

import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from fields import prediction, roster, truth

from nestpose.data import write_json
from nestpose.metrics import _matching, instance_overlap
from nestpose.phenotypes import Instances, assign_parents

OUT = Path("outputs/archive/nested_review")


def diagnose(row: dict) -> tuple:
    g, c = map(Instances.from_mask, truth(row))
    p, q = map(Instances.from_mask, prediction(row))
    cell_iou = instance_overlap(g, p)
    m = dict(zip(*_matching(cell_iou, 0.5), strict=True))
    child_iou = instance_overlap(c, q)
    n = dict(zip(*_matching(child_iou, 0.5), strict=True))
    gt, pred = assign_parents(g, c), assign_parents(p, q)
    cell_cover = g.overlap(p) / g.areas[:, None]
    child_cover = c.overlap(q) / c.areas[:, None]
    rows, fp = [], Counter()
    for i in np.flatnonzero(gt.child_count >= 2):
        children = np.flatnonzero(gt.parent == i)
        found = [n[j] for j in children if j in n]
        correct = [k for k in found if i in m and pred.parent[k] == m[i]]
        if len(correct) >= 2:
            state = "correct"
        elif i not in m:
            state = (
                "parent_split"
                if (cell_cover[i] >= 0.2).sum() >= 2
                else "parent_unmatched"
            )
        elif len(found) >= 2:
            state = "wrong_assignment"
        elif ((child_cover[children] >= 0.5).sum(0) >= 2).any():
            state = "shared_child_prediction"
        elif child_cover[children].sum(1).min() < 0.25:
            state = "child_low_coverage"
        else:
            state = "child_other_iou"
        rows.append(
            {
                "field": row["id"],
                "fold": row["fold"],
                "parent": int(g.ids[i]),
                "state": state,
                "n_gt": len(children),
                "n_matched": len(found),
                "n_correct": len(correct),
                "n_pred": int(pred.child_count[m[i]]) if i in m else -1,
                "min_gt_containment": float(
                    (gt.overlap_pixels[children] / c.areas[children]).min()
                ),
                "min_gt_area": int(c.areas[children].min()),
                "cell_area": int(g.areas[i]),
                "best_parent_iou": float(cell_iou[i].max(initial=0)),
            }
        )
    inv = {v: k for k, v in m.items()}
    for k in np.flatnonzero(pred.child_count >= 2):
        typ = (
            "unmatched_parent" if k not in inv else f"gt_count_{gt.child_count[inv[k]]}"
        )
        fp[typ] += 1
    return rows, fp, len(g.ids)


if __name__ == "__main__":
    records, kinds, n_cells = [], Counter(), 0
    with ProcessPoolExecutor(4) as pool:
        for rows, counts, total in pool.map(
            diagnose, (r for r in roster() if r["split"] == "train")
        ):
            records.extend(rows)
            kinds.update(counts)
            n_cells += total
    summary = {
        "cells": n_cells,
        "gt_multi": len(records),
        "by_prediction": kinds,
        "failure": Counter(r["state"] for r in records),
        "good_containment": Counter(
            r["state"] for r in records if r["min_gt_containment"] >= 0.9
        ),
        "single_predicted_child": Counter(
            r["state"] for r in records if r["n_pred"] == 1
        ),
    }
    print(summary)
    write_json(OUT / "diagnosis.json", summary)
    with (OUT / "diagnosis.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
