"""Native-grid automatic and conditional scores. The edit policy never receives labels."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from crops import image
from decisions import all_estimates, neck, policies
from fields import truth
from geometry import CFG, apply_plan, parents, partition
from inputs import development, masks
from scipy.ndimage import distance_transform_edt
from survey import OUT

from nestpose.cli import _save_mask
from nestpose.data import sha256, write_json
from nestpose.metrics import _hierarchy, _links, _matching, instance_overlap
from nestpose.phenotypes import Instances, assign_parents, instance_regions


class Field:
    def __init__(self, row: dict, cell: np.ndarray, child: np.ndarray):
        self.info = {"field": row["id"], "reactor": row["reactor"], "fold": row["fold"]}
        self.cell = Instances.from_mask(cell)
        self.gt, self.kids = map(Instances.from_mask, truth(row))
        self.parent_iou = instance_overlap(self.gt, self.cell)
        self.pm = _matching(self.parent_iou, 0.5)
        self.mapping = {
            int(self.cell.ids[j]): int(i) for i, j in zip(*self.pm, strict=True)
        }
        self.glinks = assign_parents(self.gt, self.kids)
        self.gt_pairs = _links(self.gt.overlap(self.kids))
        self.boxes = {label: box for label, box, _ in instance_regions(self.gt)}
        self.before = child
        self.pixels = int(np.count_nonzero(child))
        self.leaked = int(np.count_nonzero((child > 0) & (cell == 0)))

    def match(self, labels: np.ndarray) -> tuple:
        kid = Instances.from_mask(labels)
        overlap = instance_overlap(self.kids, kid)
        cm = _matching(overlap, 0.5)
        pred_links = _links(self.cell.overlap(kid))
        h = _hierarchy(
            self.gt_pairs, pred_links, [self.pm, cm], self.leaked, self.pixels
        )
        good = np.zeros(len(self.cell.ids), np.int32)
        for i, k in zip(*cm, strict=True):
            j = pred_links.get(k)
            if (
                j is not None
                and self.mapping.get(int(self.cell.ids[j]), -2) == self.glinks.parent[i]
            ):
                good[j] += 1
        correct = set(map(int, self.cell.ids[good >= 2]))
        if len(correct) != h["strict_multi_tp"]:
            raise ValueError("Strict count mismatch")
        values = {
            **self.info,
            **h,
            "child_sum": float(overlap[cm].sum()),
            "child_n": len(kid.ids) + len(self.kids.ids),
            "cell_sum": float(self.parent_iou[self.pm].sum()),
            "cell_n": len(self.cell.ids) + len(self.gt.ids),
        }
        return values, correct

    def count(self, mid: int) -> int:
        return (
            int(self.glinks.child_count[self.mapping[mid]])
            if mid in self.mapping
            else -1
        )

    def true_interface(self, item) -> tuple:
        c = item.candidate
        i = self.mapping[c.parent_id]
        index = np.flatnonzero(self.glinks.parent == i)
        if len(index) != 2:
            return None, None, "many"
        g = int(self.gt.ids[i])
        box = self.boxes[g]
        region = tuple(
            slice(min(s.start, t.start), max(s.stop, t.stop))
            for s, t in zip(c.frame.region, box, strict=True)
        )
        a, b = [
            (self.kids.mask[region] == k) & (self.gt.mask[region] == g)
            for k in self.kids.ids[index]
        ]
        dy, dx = np.abs(
            (np.argwhere(a).mean(0) - np.argwhere(b).mean(0)) @ c.frame.basis
        )
        degrees = np.degrees(np.arctan2(dy, dx))
        direction = (
            "axial"
            if degrees <= 22.5
            else ("transverse" if degrees >= 67.5 else "oblique")
        )
        local = tuple(
            slice(s.start - r.start, s.stop - r.start)
            for s, r in zip(c.frame.region, region, strict=True)
        )
        return seam(a, b), local, direction


def seam(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not (a.any() and b.any()):
        return np.zeros_like(a)
    return (a & (distance_transform_edt(~b) <= 3)) | (
        b & (distance_transform_edt(~a) <= 3)
    )


def boundary_score(target, local, mask, cut) -> float | None:
    if target is None or not target.any():
        return None
    if cut is None:
        return 0.0
    pred = np.zeros_like(target)
    pred[local] = seam(cut, mask & ~cut)
    if not pred.any():
        return 0.0
    p = (distance_transform_edt(~target)[pred] <= 3).mean()
    r = (distance_transform_edt(~pred)[target] <= 3).mean()
    return float(2 * p * r / (p + r)) if p + r else 0.0


def conditional(field, items, rgb, scores) -> list:
    # GT is used here to supply candidate identities only. No GT is passed to a model.
    selected = {
        item.candidate.parent_id: (i, item)
        for i, item in enumerate(items)
        if item.can_edit
        and item.second_id is None
        and field.count(item.candidate.parent_id) >= 2
    }
    references = {k: field.true_interface(c) for k, (_, c) in selected.items()}
    rows = []
    for method in ["axis", "neck", *scores]:
        changes = {}
        for mid, (i, item) in selected.items():
            region = (
                neck(item, rgb)
                if method == "neck"
                else partition(
                    item, None if method == "axis" else scores[method].cut(i)
                )
            )
            if region is not None:
                changes[mid] = region
        if not selected:
            continue
        updated = apply_plan(field.before, items, changes, set())
        _, correct = field.match(updated)
        for mid, (i, item) in selected.items():
            gt, local, direction = references[mid]
            f1 = boundary_score(gt, local, item.candidate.support, changes.get(mid))
            rows.append(
                {
                    **field.info,
                    "parent": mid,
                    "gt_parent": int(field.gt.ids[field.mapping[mid]]),
                    "method": method,
                    "group": item.group,
                    "direction": direction,
                    "edited": int(mid in changes),
                    "correct": int(mid in correct),
                    "boundary_f1": f1,
                }
            )
    return rows


def evaluate(task) -> tuple:
    row, source, dest, run = task
    cv2.setNumThreads(1)
    role = row["split"]
    rgb = image(row)
    base, child = masks(row, source)
    items = list(parents(base, child))
    estimates = all_estimates(run, source, role, row["id"], items)
    field = Field(row, base, child)
    index = {item.candidate.parent_id: item for item in items}
    initial, original = field.match(child)
    rows, events, cell_rows = [], [], []
    for i, c in enumerate(items):
        mid = c.candidate.parent_id
        cell_rows.append(
            {
                **field.info,
                "parent": mid,
                "group": c.group,
                "editable": c.can_edit,
                "n_gt": field.count(mid),
                "n_pred": int(c.second_id is not None) + 1,
                "already_strict": mid in original,
                **c.stats,
                **{k: float(v.score[0, i]) for k, v in estimates.items()},
            }
        )
    cache = {}
    for method, cuts, joins in policies(items, estimates, rgb, seeds=role == "val"):
        modified = cuts.keys() | joins
        key = (
            tuple(sorted(joins)),
            tuple(
                (k, hashlib.blake2b(v.tobytes(), digest_size=12).digest())
                for k, v in cuts.items()
            ),
        )
        save = method in (*CFG["modes"], "average", "geometry_merge")
        if modified and (key not in cache or save):
            pred = apply_plan(child, items, cuts, joins)
            if not np.array_equal(pred > 0, child > 0):
                raise ValueError("Foreground changed")
            if key not in cache:
                cache[key] = field.match(pred)
        if save:
            _save_mask(
                dest / f"{row['id']}.{method}.png", pred if modified else child, "png"
            )
        values, correct = cache[key] if modified else (initial, original)
        if values["child_n"] != initial["child_n"] + len(cuts) - len(joins):
            raise ValueError("Instance count changed unexpectedly")
        rows.append(
            {
                **values,
                "method": method,
                "splits": len(cuts),
                "merges": len(joins),
                "split_gt_one": sum(field.count(k) == 1 for k in cuts),
                "merged_gt_one": sum(field.count(k) == 1 for k in joins),
                "merged_gt_multi": sum(field.count(k) >= 2 for k in joins),
                "gained": len(correct - original),
                "lost": len(original - correct),
            }
        )
        for k in sorted(modified):
            events.append(
                {
                    **field.info,
                    "method": method,
                    "parent": k,
                    "gt_parent": int(field.gt.ids[field.mapping[k]])
                    if k in field.mapping
                    else -1,
                    "group": index[k].group,
                    "n_gt": field.count(k),
                    "action": "split" if k in cuts else "merge",
                    "was_strict": k in original,
                    "now_strict": k in correct,
                }
            )
    return rows, events, conditional(field, items, rgb, estimates), cell_rows


def main(role: str, source: str, dest: Path, run: Path) -> None:
    fields = development(role)
    dest.mkdir(parents=True, exist_ok=False)
    results = [[], [], [], []]
    with ProcessPoolExecutor(4) as pool:
        for n, series in enumerate(
            pool.map(evaluate, [(r, source, dest, run) for r in fields]), 1
        ):
            for group, records in zip(results, series, strict=True):
                group.extend(records)
            print(role, source, n, series[0][0]["field"], flush=True)
    for name, records in zip(
        ["scores", "events", "conditional", "candidates"], results, strict=True
    ):
        pd.DataFrame(records).to_csv(dest / f"{name}.csv", index=False)
    write_json(
        dest / "receipt.json",
        {
            "source": source,
            "role": role,
            "n": len(fields),
            "thresholds_sha256": sha256(run / "thresholds.json"),
            "files": {fp.name: sha256(fp) for fp in sorted(dest.iterdir())},
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("train", "val"))
    parser.add_argument("source", choices=("full119", "d4"))
    parser.add_argument("--run", type=Path, default=OUT / "fit")
    parser.add_argument("--dest", type=Path)
    args = parser.parse_args()
    main(
        args.role,
        args.source,
        args.dest or OUT / f"scores_{args.role}_{args.source}",
        args.run,
    )
