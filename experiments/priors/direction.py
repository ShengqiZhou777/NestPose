"""Conditional direction study: generate mask-only proposals before matching either label."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from fields import truth
from geometry import CFG, parents
from inputs import development, masks
from survey import OUT

from nestpose.phenotypes import Instances, assign_parents

NAMES = ("axial", "diagonal_plus", "transverse", "diagonal_minus")


def projections(c) -> np.ndarray:
    xy = np.column_stack(np.nonzero(c.support)) @ c.frame.basis[:, ::-1]
    return (xy - xy.mean(0)) / np.maximum(xy.std(0), 1)


def generate(c, dense: bool = False):
    xy = projections(c)
    directions = 12 if dense else 4
    for i, theta in enumerate(np.arange(directions) * np.pi / directions):
        score = xy @ np.array([np.cos(theta), np.sin(theta)])
        for q in [0.30, 0.40, 0.50, 0.60, 0.70] if dense else [0.50]:
            right = score > np.quantile(score, q)
            if right.sum() > len(right) / 2:
                right = ~right
            size = right.sum()
            if size < max(
                CFG["min_child_pixels"], CFG["min_child_fraction"] * c.child_area
            ):
                continue
            if 2 * (len(right) - size) <= c.child_area - size:
                continue
            cut = np.zeros_like(c.support)
            cut[c.support] = right
            yield (
                (f"q{q:.1f}_deg{round(180 * theta / np.pi)}" if dense else NAMES[i]),
                cut,
            )


def outcome(
    size: int, total: int, hits: np.ndarray, inter: np.ndarray, areas: np.ndarray
) -> float:
    # First row is the new smaller instance, second is its complement.
    ov = np.stack([hits, inter - hits])
    iou = ov / (np.array([size, total - size])[:, None] + areas[None] - ov)
    return float(max(min(iou[0, 0], iou[1, 1]), min(iou[0, 1], iou[1, 0])))


def inspect(task) -> list:
    row, source, selected = task
    gt, kids = map(Instances.from_mask, truth(row))
    cell, child = masks(row, source)
    pred = Instances.from_mask(child)
    overlap = kids.overlap(pred)
    gl = assign_parents(gt, kids)
    records = []
    for item in parents(cell, child):
        c = item.candidate
        if c.parent_id not in selected:
            continue
        rec = selected[c.parent_id]
        k = np.searchsorted(gt.ids, rec["gt_parent"])
        ix = np.flatnonzero(gl.parent == k)
        if len(ix) != 2:
            continue
        j = np.searchsorted(pred.ids, c.child_id)
        inter = overlap[ix, j]
        area = kids.areas[ix]
        extra = c.child_area - inter.sum()
        caps = 2 * inter - area
        possible = (caps >= 0).all() and caps.sum() >= extra
        details = {
            "source": source,
            "role": row["split"],
            **rec,
            "possible": int(possible),
            "capacity": int(caps.sum() - extra),
            "min_coverage": float((inter / area).min()),
        }
        labels = kids.mask[c.frame.region]
        for dense in [False, True]:
            options = {}
            for kind, cut in generate(c, dense):
                hits = (labels[cut, None] == kids.ids[ix][None]).sum(0)
                options[kind] = outcome(int(cut.sum()), c.child_area, hits, inter, area)
            if not dense:
                for name in NAMES:
                    details[name] = int(options.get(name, 0) >= 0.5)
                details["four"] = int(max(options.values(), default=0) >= 0.5)
            else:
                details["best_line"] = max(options, key=options.get) if options else ""
                details["grid"] = int(max(options.values(), default=0) >= 0.5)
        details["two"] = max(details["correct"], details["transverse"])
        details["library"] = max(details["correct"], details["four"])
        if (details["library"] or details["grid"]) and not possible:
            raise ValueError("Impossible cut matched")
        records.append(details)
    return records


def main():
    jobs = []
    for role in ("train", "val"):
        for source in ("d4", "full119"):
            folder = OUT / f"scores_{role}_{source}"
            df = pd.read_csv(folder / "conditional.csv")
            for row in development(role):
                v = df[(df.field == row["id"]) & (df.method == "adaptive")]
                selected = {int(z["parent"]): z for z in v.to_dict("records")}
                if selected:
                    jobs.append((row, source, selected))
    with ProcessPoolExecutor(4) as pool:
        cases = pd.DataFrame(
            [r for records in pool.map(inspect, jobs) for r in records]
        )
    cases.to_csv(OUT / "directions.csv", index=False)
    cases["n"] = 1
    cols = ["n", "possible", "correct", *NAMES, "two", "four", "library", "grid"]
    table = cases.groupby(["source", "role", "direction"])[cols].sum()
    table.to_csv(OUT / "direction_summary.csv")
    print(table.to_string())


if __name__ == "__main__":
    main()
