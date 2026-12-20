"""Native-grid factorial replay. Save all enabled edits, and keep GT-assisted probes separate."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from evaluate import Field, boundary_score
from geometry import apply_plan, parents
from inputs import development, masks
from labels import RECIPE, ROOT
from routing import ANGLES, Routing, read_scores
from scipy.ndimage import distance_transform_edt

from nestpose.cli import _save_mask
from nestpose.data import read_recipe, sha256, write_json

CORE = {
    "ref": ("prior", "old"),
    "A": ("fused", "old"),
    "B": ("prior", "routed"),
    "AB": ("fused", "routed"),
}
EXTRA = {
    "linked": ("fused", "coupled"),
    "heat_gate": ("evidence", "old"),
    "no_pixel": ("no_pixel_loss", "old"),
    "fixed": ("fused", "0"),
}
COHORTS = ("train_full119", "train_d4", "val_d4", "val_full119")


def top_precision(
    heat: np.ndarray, support: np.ndarray, match: np.ndarray, k: int
) -> float:
    p = heat[support]
    n = min(len(p), k)
    if not n or not p.max():
        return 0.0
    threshold = np.partition(p, -n)[-n]
    active = (heat > threshold) & support
    tied = (heat == threshold) & support
    partial = (n - active.sum()) / tied.sum()
    return float(((active & match).sum() + partial * (tied & match).sum()) / n)


def conditional(field: Field, items: list, pred: Routing) -> list:
    subset = {
        item.candidate.parent_id: (i, item)
        for i, item in enumerate(items)
        if item.second_id is None
        and item.can_edit
        and field.count(item.candidate.parent_id) >= 2
    }
    if not subset:
        return []
    references = {}
    for mid, (i, item) in subset.items():
        c = item.candidate
        gt, local, orientation = field.true_interface(item)
        heat = control = None
        if gt is not None and gt.any():
            near = c.frame.forward((distance_transform_edt(~gt)[local] <= 3), order=0)
            support = c.frame.forward(c.support, order=0)
            if (support & near).any():
                heat, control = [
                    top_precision(array[i], support, near, RECIPE["evidence"]["top"])
                    for array in (pred.heat, pred.control)
                ]
        references[mid] = (
            gt,
            local,
            {
                "direction": orientation,
                "heat_hit": heat,
                "pooled_hit": control,
                "group": item.group,
                "gt_parent": int(field.gt.ids[field.mapping[mid]]),
                "score_prior": float(pred.gates["prior"][0, i]),
                "score_A": float(pred.gates["fused"][0, i]),
            },
        )
    results = []
    for method in ("old", "routed", "coupled", "second", *map(str, ANGLES)):
        changes = {}
        positions = {}
        for mid, (i, item) in subset.items():
            if method == "coupled":
                angle, cut = pred.coupled(item, i)
            elif method == "second":
                angle = ANGLES[int(np.argsort(-pred.angles[0, i])[1])]
                cut = pred.split(item, i, str(angle))
            else:
                angle = (
                    ANGLES[int(pred.angles[0, i].argmax())]
                    if method == "routed"
                    else None
                    if method == "old"
                    else int(method)
                )
                cut = pred.split(item, i, method)
            positions[mid] = angle
            if cut is not None:
                changes[mid] = cut
        _, hits = field.match(apply_plan(field.before, items, changes, set()))
        for mid, (i, item) in subset.items():
            gt, local, record = references[mid]
            f = boundary_score(gt, local, item.candidate.support, changes.get(mid))
            results.append(
                {
                    **field.info,
                    **record,
                    "parent": mid,
                    "head": method,
                    "chosen": positions[mid],
                    "applied": int(mid in changes),
                    "hit": int(mid in hits),
                    "boundary_f1": f,
                }
            )
    return results


def plans(items: list, pred: Routing, cuts: dict, role: str):
    yield "base", {}
    for method, (gate, head) in {**CORE, **EXTRA}.items():
        yield method, pred.plan(items, gate, head, cuts[str(RECIPE["primary"])])
        if method in CORE:
            if role == "val":
                for i, seed in enumerate(RECIPE["seeds"], 1):
                    yield (
                        f"{method}_{seed}",
                        pred.plan(
                            items, gate, head, cuts[str(RECIPE["primary"])], seed=i
                        ),
                    )
            for q in RECIPE["quantiles"]:
                if q != RECIPE["primary"]:
                    yield f"{method}_q{q}", pred.plan(items, gate, head, cuts[str(q)])


def evaluate(args) -> tuple:
    cv2.setNumThreads(1)
    row, source, dest, levels, stored = args
    cell, child = masks(row, source)
    items = list(parents(cell, child))
    ids, pred = stored
    if not np.array_equal(ids, [item.candidate.parent_id for item in items]):
        raise ValueError("Candidate and score order differ")
    decisions = list(plans(items, pred, levels, row["split"]))
    field = Field(row, cell, child)
    base, original = field.match(child)
    cache = {(): (base, original)}
    metadata = {}
    for i, item in enumerate(items):
        if item.can_edit and item.second_id is None:
            mid = item.candidate.parent_id
            metadata[mid] = {
                **field.info,
                "parent": mid,
                "group": item.group,
                "gt_count": field.count(mid),
                "gt_parent": int(field.gt.ids[field.mapping[mid]])
                if mid in field.mapping
                else -1,
                "angle": ANGLES[int(pred.angles[0, i].argmax())],
                **{k: float(v[0, i]) for k, v in pred.gates.items()},
            }
    metrics, events = [], []
    for method, changes in decisions:
        key = tuple(
            (mid, hashlib.sha256(v.tobytes()).digest()) for mid, v in changes.items()
        )
        save = method in CORE or method == "linked"
        if key not in cache or save:
            edited = apply_plan(child, items, changes, set())
            if not np.array_equal(edited > 0, child > 0):
                raise ValueError("Support changed")
            if save:
                _save_mask(dest / f"{row['id']}.{method}.png", edited, "png")
            if key not in cache:
                cache[key] = field.match(edited)
        values, correct = cache[key]
        if values["pred_multi_parents"] != base["pred_multi_parents"] + len(changes):
            raise ValueError("Split left its mother")
        metrics.append(
            {
                **values,
                "method": method,
                "edits": len(changes),
                "false_single": sum(field.count(mid) == 1 for mid in changes),
                "gained": len(correct - original),
                "lost": len(original - correct),
            }
        )
        for mid, cut in changes.items():
            events.append(
                {
                    **metadata[mid],
                    "method": method,
                    "success": mid in correct,
                    "new_pixels": int(cut.sum()),
                }
            )
    return metrics, events, conditional(field, items, pred), list(metadata.values())


def run(cohort: str, run_dir: Path) -> None:
    role, source = cohort.split("_")
    stored = read_scores(run_dir, role, source)
    levels = read_recipe(run_dir / "thresholds.json")
    dest = ROOT / cohort
    rows = development(role)
    if set(stored) != {r["id"] for r in rows}:
        raise ValueError("Prediction and input roster differ")
    dest.mkdir(exist_ok=False)
    tasks = [(r, source, dest, levels, stored[r["id"]]) for r in rows]
    all_rows = [[], [], [], []]
    with ProcessPoolExecutor(4) as pool:
        for n, result in enumerate(pool.map(evaluate, tasks), 1):
            for acc, series in zip(all_rows, result, strict=True):
                acc.extend(series)
            print(cohort, n, len(rows), result[0][0]["field"], flush=True)
    for name, rows in zip(
        ("metrics", "events", "conditional", "candidates"), all_rows, strict=True
    ):
        pd.DataFrame(rows).to_csv(dest / f"{name}.csv", index=False)
    write_json(
        dest / "receipt.json",
        {
            "cohort": cohort,
            "fields": len(tasks),
            "threshold_sha256": sha256(run_dir / "thresholds.json"),
            "files": {p.name: sha256(p) for p in dest.iterdir()},
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort", choices=COHORTS)
    p.add_argument("--fit", type=Path, default=ROOT / "fit")
    opt = p.parse_args()
    run(opt.cohort, opt.fit)
