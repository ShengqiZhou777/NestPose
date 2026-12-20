"""Propose candidate boundaries for specified predicted cells, without labels."""

import argparse
from pathlib import Path

import numpy as np
import torch
from direction import generate
from fit import DEVICE, check_gpu
from fit_priors import predict
from geometry import apply_plan, features, parents, partition
from rank_features import descriptors
from rank_lines import select

from nestpose.cli import _save_mask
from nestpose.data import (
    read_image,
    read_mask,
    read_recipe,
    sha256,
    work_image,
    write_json,
)


def lines_for(item, rgb: np.ndarray, study: Path) -> dict:
    tags, values = descriptors(item, rgb)
    if not tags:
        return {}
    choices = dict(generate(item.candidate, dense=True))
    results = {}
    for name in ("conditioned", "balanced"):
        record = read_recipe(study / "ranking" / f"{name}-0.json")
        coefficients = torch.tensor(
            record["coefficients"], device=DEVICE, dtype=torch.float64
        )
        first, _ = select(coefficients, values, tags)
        results[name] = (tags[first], choices[tags[first]])
    return results


def propose(
    rgb: np.ndarray,
    cells: np.ndarray,
    child: np.ndarray,
    ids: set,
    study: Path,
    dest: Path,
) -> None:
    if cells.shape != child.shape or cells.shape != rgb.shape[-2:]:
        raise ValueError("Input masks and RGB must share a pixel grid")
    candidates = [
        p
        for p in parents(cells, child)
        if p.candidate.parent_id in ids and p.can_edit and p.second_id is None
    ]
    if not candidates:
        raise ValueError("No eligible single-child parent")
    fit = study / "fit"
    cfg = read_recipe(fit / "run.json")["config"]
    paths = [fit / f"adaptive-0-{seed}.pt" for seed in cfg["seeds"]]
    x, ctx = zip(*(features(c, rgb) for c in candidates), strict=True)
    data = {
        "x": torch.as_tensor(np.asarray(x), device=DEVICE, dtype=torch.float16),
        "context": torch.as_tensor(np.asarray(ctx), device=DEVICE),
    }
    score, bits = predict(paths, data, torch.arange(len(x), device=DEVICE))
    cuts = {"adaptive": {}, "conditioned": {}, "balanced": {}}
    records = []
    for i, p in enumerate(candidates):
        mid = p.candidate.parent_id
        item = {
            "parent": mid,
            "child": p.candidate.child_id,
            "type": p.group,
            "score": float(score[0, i]),
        }
        learned = partition(p, np.unpackbits(bits[0, i], axis=-1).astype(bool))
        if learned is not None:
            cuts["adaptive"][mid] = learned
        for name, (tag, cut) in lines_for(p, rgb, study).items():
            cuts[name][mid] = cut
            item[name] = tag
        records.append(item)
    dest.mkdir(parents=True, exist_ok=False)
    for name, changes in cuts.items():
        proposed = apply_plan(child, candidates, changes, set())
        fp = dest / f"{name}.tif"
        _save_mask(fp, proposed, "tif")
        if not np.array_equal(proposed, read_mask(fp)) or not np.array_equal(
            proposed > 0, child > 0
        ):
            raise ValueError("Proposal failed foreground or storage check")
        for k, mid in enumerate(changes, int(child.max()) + 1):
            next(x for x in records if x["parent"] == mid)[name + "_new_id"] = k
    write_json(
        dest / "proposals.json",
        {
            "parents": records,
            "not_eligible": sorted(ids - {p.candidate.parent_id for p in candidates}),
            "inputs": {
                str(p): sha256(p)
                for p in [
                    *paths,
                    study / "ranking/conditioned-0.json",
                    study / "ranking/balanced-0.json",
                ]
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("image", "cell", "child", "study", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--parents", required=True, type=int, nargs="+")
    opt = parser.parse_args()
    check_gpu()
    propose(
        work_image(read_image(opt.image)),
        read_mask(opt.cell),
        read_mask(opt.child),
        set(opt.parents),
        opt.study,
        opt.output,
    )
