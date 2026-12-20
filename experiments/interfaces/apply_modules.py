"""Review one prediction with independent evidence and directional split switches."""

import argparse
import math
from pathlib import Path

import numpy as np
from fit import check_gpu
from geometry import apply_plan, parents
from labels import RECIPE
from routing import ANGLES, live

from nestpose.cli import _save_mask
from nestpose.data import (
    read_image,
    read_mask,
    read_recipe,
    sha256,
    work_image,
    write_json,
)


def run(
    image: Path,
    cell: Path,
    child: Path,
    run_dir: Path,
    prior: Path,
    output: Path,
    gate: str = "fused",
    head: str = "routed",
    chosen: set[int] | None = None,
) -> None:
    if output.exists():
        raise FileExistsError(output)
    if head == "coupled" and gate == "prior":
        raise ValueError("Coupled selection explicitly requires the evidence module")
    rgb = work_image(read_image(image))
    cells, kids = read_mask(cell), read_mask(child)
    if cells.shape != kids.shape or cells.shape != rgb.shape[-2:]:
        raise ValueError("Image and predicted masks need the same native grid")
    levels = read_recipe(run_dir / "thresholds.json")[str(RECIPE["primary"])]
    if not math.isfinite(levels[gate][0]):
        raise ValueError("Nonfinite threshold")
    items = list(parents(cells, kids))
    if not items:
        raise ValueError("No candidate parents")
    prediction = live(items, rgb, run_dir, prior)
    changes = prediction.plan(items, gate, head, levels, chosen=chosen)
    proposed = apply_plan(kids, items, changes, set())
    if not np.array_equal(proposed > 0, kids > 0):
        raise ValueError("Changed child support")
    records = []
    assigned = {k: i for i, k in enumerate(changes, int(kids.max()) + 1)}
    for i, item in enumerate(items):
        mid = item.candidate.parent_id
        score = float(prediction.gates[gate][0, i])
        if head == "coupled" and mid in changes:
            angle = prediction.coupled(item, i)[0]
        elif head == "routed" and mid in changes:
            angle = ANGLES[prediction.angles[0, i].argmax()]
        else:
            angle = None
        records.append(
            {
                "parent": mid,
                "child": item.candidate.child_id,
                "eligible": item.can_edit and item.second_id is None,
                "score": score,
                "prior": float(prediction.gates["prior"][0, i]),
                "evidence": float(prediction.gates["evidence"][0, i]),
                "normal": angle,
                "route_probabilities": prediction.angles[0, i].tolist(),
                "new_child": assigned.get(mid),
            }
        )
    output.mkdir(parents=True, exist_ok=False)
    path = output / "proposed.tif"
    _save_mask(path, proposed, "tif")
    if not np.array_equal(read_mask(path), proposed):
        raise ValueError("Stored mask changed on readback")
    with (output / "evidence.npz").open("xb") as f:
        np.savez_compressed(
            f, parents=[r["parent"] for r in records], heat=prediction.heat
        )
    write_json(
        output / "receipt.json",
        {
            "gate": gate,
            "head": head,
            "threshold": levels[gate][0],
            "selection": "automatic" if chosen is None else "manual",
            "edited": len(changes),
            "requested": sorted(chosen) if chosen is not None else None,
            "active_angles": list(ANGLES),
            "cells": records,
            "inputs": {
                str(p): sha256(p)
                for p in (
                    image,
                    cell,
                    child,
                    run_dir / "run.json",
                    run_dir / "thresholds.json",
                    prior / "run.json",
                )
            },
            "output_sha256": sha256(path),
        },
    )
    print(len(changes), "split proposals at", output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("image", "cell", "child", "output"):
        p.add_argument("--" + k, required=True, type=Path)
    p.add_argument(
        "--run-dir", type=Path, default=Path("outputs/archive/interface_routing/fit")
    )
    p.add_argument("--prior", type=Path, default=Path("outputs/archive/shape_priors/fit"))
    p.add_argument("--gate", choices=["prior", "evidence", "fused"], default="fused")
    p.add_argument("--head", choices=["old", "routed", "coupled"], default="routed")
    p.add_argument("--parents", nargs="+", type=int)
    args = p.parse_args()
    check_gpu()
    run(
        args.image,
        args.cell,
        args.child,
        args.run_dir,
        args.prior,
        args.output,
        args.gate,
        args.head,
        set(args.parents) if args.parents else None,
    )
