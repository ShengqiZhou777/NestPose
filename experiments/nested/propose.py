"""Write split proposals for explicitly selected predicted parent IDs only."""

import argparse
from pathlib import Path

import numpy as np
import torch
from fit import DEVICE, check_gpu, predict, restore

from nestpose.child_edits import align_partitions, apply_edits, candidates, split_pixels
from nestpose.cli import _save_mask
from nestpose.data import (
    read_image,
    read_mask,
    read_recipe,
    sha256,
    work_image,
    write_json,
)
from nestpose.splitting import crop_features


def propose(args: argparse.Namespace) -> None:
    check_gpu()
    cfg = read_recipe(args.fit / "recipe.json")["config"]
    parent, child = read_mask(args.cell), read_mask(args.child)
    rgb = work_image(read_image(args.image), clip=True)
    if parent.shape != child.shape or parent.shape != rgb.shape[-2:]:
        raise ValueError("Image, cell and child masks must share a native grid")
    wanted = set(args.parents)
    items = [c for c in candidates(parent, child, cfg) if c.parent_id in wanted]
    if not items:
        raise ValueError("No selected cell has exactly one eligible child")
    x = torch.as_tensor(
        np.stack([crop_features(c.frame, rgb, c.mother) for c in items]),
        device=DEVICE,
        dtype=torch.float16,
    )
    paths = [args.fit / f"partition-0-{seed}.pt" for seed in cfg["seed"]]
    parts = (
        align_partitions(torch.stack([predict(restore(p), x) for p in paths]), x[:, 3])
        .cpu()
        .numpy()
    )
    args.output.mkdir(parents=True, exist_ok=False)
    record = {
        "inputs": {
            str(p): sha256(p) for p in (args.image, args.cell, args.child, *paths)
        },
        "selected": sorted(wanted),
        "ineligible": sorted(wanted - {c.parent_id for c in items}),
    }
    for name, scores in (("axis", [None] * len(items)), ("partition", parts)):
        changes = []
        for c, proposal in zip(items, scores, strict=True):
            region = split_pixels(c, cfg, proposal)
            if region is not None:
                changes.append((c, region))
        changed = apply_edits(child, changes)
        target = args.output / f"{name}.tif"
        _save_mask(target, changed, "tif")
        if not np.array_equal(read_mask(target), changed) or not np.array_equal(
            changed > 0, child > 0
        ):
            raise ValueError("Invalid proposal round trip")
        record[name] = [
            {
                "parent": c.parent_id,
                "original_id": c.child_id,
                "new_id": idx,
                "pixels": int(mask.sum()),
            }
            for idx, (c, mask) in enumerate(changes, int(child.max()) + 1)
        ]
    write_json(args.output / "proposals.json", record)
    print(args.output, len(record["partition"]), "proposals for review")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("image", "cell", "child", "fit", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--parents", type=int, nargs="+", required=True)
    propose(parser.parse_args())
