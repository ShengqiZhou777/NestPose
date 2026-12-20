"""Score native masks with NestPose matching and paired parent-level edit counts."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from apply import baseline
from fields import checked, roster, truth

from nestpose.data import read_mask, read_recipe, sha256, write_json
from nestpose.metrics import _hierarchy, _links, _matching, instance_overlap
from nestpose.phenotypes import Instances


def match(a: Instances, b: Instances) -> tuple:
    iou = instance_overlap(a, b)
    indices = _matching(iou, 0.5)
    return indices, float(iou[indices].sum())


def score_field(args: tuple) -> tuple:
    dest, row, source, hashes = args
    field = row["id"]
    rec = read_recipe(checked(dest / f"{field}.json", hashes[f"{field}.json"]))
    gt, gc = map(Instances.from_mask, truth(row))
    parent, child = map(Instances.from_mask, baseline(row, source))
    pm, psum = match(gt, parent)
    pred_to_gt = dict(zip(pm[1], pm[0], strict=True))
    gl = _links(gt.overlap(gc))
    gt_n = np.bincount(list(gl.values()), minlength=len(gt.ids))
    cache = {}
    output = []
    events = []
    for method, changes in {"base": [], **rec["edits"]}.items():
        if method == "base":
            pred = child
            key = "base"
        else:
            fname = f"{field}.{method}.png"
            checked(dest / fname, hashes[fname])
            key = hashes[fname] if changes else "base"
            if not changes and (read_mask(dest / fname) != child.mask).any():
                raise ValueError("Unexpected edit")
        if key not in cache:
            if method != "base":
                pred = Instances.from_mask(read_mask(dest / fname))
            if not np.array_equal(child.mask > 0, pred.mask > 0) or len(
                pred.ids
            ) != len(child.ids) + len(changes):
                raise ValueError("Support or instance count changed unexpectedly")
            cm, csum = match(gc, pred)
            cross = parent.overlap(pred)
            pl = _links(cross)
            cpixels = int(pred.areas.sum())
            h = _hierarchy(gl, pl, [pm, cm], cpixels - int(cross.sum()), cpixels)
            correct = np.zeros(len(parent.ids), np.int32)
            for g, p in zip(*cm, strict=True):
                mother = pl.get(p)
                if mother in pred_to_gt and gl.get(g) == pred_to_gt[mother]:
                    correct[mother] += 1
            tp = set(map(int, parent.ids[correct >= 2]))
            if len(tp) != h["strict_multi_tp"]:
                raise ValueError("Mismatch with core hierarchy metric")
            cache[key] = (
                {
                    **h,
                    "cell_iou_sum": psum,
                    "cell_n": len(gt.ids) + len(parent.ids),
                    "child_iou_sum": csum,
                    "child_n": len(gc.ids) + len(pred.ids),
                },
                tp,
            )
        scores, tp = cache[key]
        reference = cache["base"][1]
        single = 0
        for change in changes:
            mid = change["parent"]
            gt_index = pred_to_gt.get(np.searchsorted(parent.ids, mid))
            count = int(gt_n[gt_index]) if gt_index is not None else -1
            single += int(count == 1)
            events.append(
                {
                    "field": field,
                    "method": method,
                    **change,
                    "gt_count": count,
                    "strict_success": mid in tp,
                }
            )
        output.append(
            {
                "field": field,
                "reactor": row["reactor"],
                "fold": row["fold"],
                "method": method,
                **scores,
                "attempted_edits": len(changes),
                "split_gt_single": single,
                "gained": len(tp - reference),
                "lost": len(reference - tp),
            }
        )
    return output, events


def main(dest: Path) -> None:
    run = read_recipe(dest / "receipt.json")
    rows = [r for r in roster() if r["split"] == run["role"]]
    rows_out, events = [], []
    with ProcessPoolExecutor(4) as pool:
        args = [(dest, row, run["source"], run["files"]) for row in rows]
        for scores, changed in pool.map(score_field, args):
            rows_out.extend(scores)
            events.extend(changed)
            print(
                scores[0]["field"],
                scores[0]["strict_multi_tp"],
                scores[3]["strict_multi_tp"],
                flush=True,
            )
    for name, values in (("scores", rows_out), ("events", events)):
        with (dest / f"{name}.csv").open("x", newline="") as f:
            if values:
                writer = csv.DictWriter(f, fieldnames=list(values[0]))
                writer.writeheader()
                writer.writerows(values)
    write_json(
        dest / "scored.json",
        {
            "rows": len(rows_out),
            "n_fields": len(rows),
            "predictions": sha256(dest / "receipt.json"),
            "scores": sha256(dest / "scores.csv"),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    main(parser.parse_args().dest)
