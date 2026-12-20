"""Rank candidates across arbitrary fields using predictions and RGB only."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from feedback import field_rows
from fit import check_gpu
from geometry import apply_plan, parents
from routing import ANGLES, live

from nestpose.cli import _save_mask
from nestpose.data import read_image, read_mask, sha256, work_image, write_json


def queue(
    manifest: Path, folder: Path, prior: Path, dest: Path, priority: str, budget: int
) -> None:
    data = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    if (
        data.empty
        or data.field.duplicated().any()
        or budget <= 0
        or any(not v or Path(v).name != v or v in (".", "..") for v in data.field)
    ):
        raise ValueError(
            "Expected distinct, simple field IDs and a positive review budget"
        )
    dest.mkdir(exist_ok=False, parents=True)
    pool = []
    checks = {}
    for r in data.itertuples():
        inputs = [manifest.parent / path for path in (r.image, r.cell, r.child)]
        checks[r.field] = [sha256(p) for p in inputs]
        rgb = work_image(read_image(inputs[0]))
        cell, child = map(read_mask, inputs[1:])
        if cell.shape != child.shape or child.shape != rgb.shape[-2:]:
            raise ValueError(f"Unaligned inputs: {r.field}")
        items = list(parents(cell, child))
        if not items:
            continue
        model = live(items, rgb, folder, prior)
        union = np.stack(
            [c.candidate.frame.forward(c.candidate.support, order=0) for c in items]
        )
        scores = field_rows(model, r.field, union)
        # The pooled training control is not an inference dependency.
        for i, obj in enumerate(items):
            if not obj.can_edit or obj.second_id is not None:
                continue
            c = obj.candidate
            row = {
                "field": r.field,
                "parent": c.parent_id,
                "child": c.child_id,
                "group": obj.group,
                "normal": ANGLES[model.angles[0, i].argmax()],
                **{k: float(v[i]) for k, v in scores.items() if k != "field"},
            }
            # Only a field's best K can enter the global top K.
            pool.append((row, model, i))
        pool.sort(key=lambda t: (-t[0][priority], t[0]["field"], t[0]["parent"]))
        pool = pool[:budget]
        print(r.field, "ranked", len(items), flush=True)
    if not pool:
        raise ValueError("No eligible cells")
    records = []
    for r in data.itertuples():
        selected = [
            (j, entry)
            for j, entry in enumerate(pool, 1)
            if entry[0]["field"] == r.field
        ]
        if not selected:
            continue
        cell_path, child_path = manifest.parent / r.cell, manifest.parent / r.child
        if [sha256(cell_path), sha256(child_path)] != checks[r.field][1:]:
            raise ValueError("Masks changed during ranking")
        cell, child = read_mask(cell_path), read_mask(child_path)
        items = list(parents(cell, child))
        edits = {}
        for j, (record, pred, i) in selected:
            mid = items[i].candidate.parent_id
            if mid != record["parent"]:
                raise ValueError("Changed parent order")
            cut = pred.split(items[i], i, "routed")
            if cut is not None:
                edits[mid] = cut
            record["rank"] = j
            record["new_id"] = (
                int(child.max()) + len(edits) if cut is not None else None
            )
            records.append(record)
        mask = apply_plan(child, items, edits, set())
        target = dest / f"{r.field}.proposed.tif"
        _save_mask(target, mask, "tif")
        if not np.array_equal(read_mask(target), mask) or not np.array_equal(
            child > 0, mask > 0
        ):
            raise ValueError("Round-trip or support mismatch")
    table = pd.DataFrame(records).sort_values("rank")
    table.to_csv(dest / "queue.csv", index=False)
    write_json(
        dest / "receipt.json",
        {
            "priority": priority,
            "budget": budget,
            "available_slots": len(table),
            "fields": checks,
            "manifest": sha256(manifest),
            "files": {p.name: sha256(p) for p in dest.iterdir()},
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument(
        "--priority",
        choices=("evidence", "joint", "trace", "prior", "fused"),
        default="evidence",
    )
    p.add_argument("--budget", type=int, default=10)
    p.add_argument("--fit", default=Path("outputs/archive/interface_routing/fit"), type=Path)
    p.add_argument("--prior", default=Path("outputs/archive/shape_priors/fit"), type=Path)
    opt = p.parse_args()
    check_gpu()
    queue(opt.manifest, opt.fit, opt.prior, opt.output, opt.priority, opt.budget)
