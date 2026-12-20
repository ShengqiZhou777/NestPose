"""Conditional diagnostic only: reveal which mothers have multiple children."""

import argparse

import numpy as np
import torch
from apply import models_for
from crops import OUT, image
from fields import prediction, roster, truth
from fit import DEVICE, check_gpu, predict

from nestpose.child_edits import align_partitions, apply_edits, candidates, split_pixels
from nestpose.data import read_recipe, write_json
from nestpose.metrics import _matching, instance_overlap
from nestpose.phenotypes import Instances, assign_parents
from nestpose.splitting import crop_features


def main(role: str) -> None:
    check_gpu()
    fit = OUT / "fit_v1"
    cfg = read_recipe(fit / "recipe.json")["config"]
    previous = -1
    results = []
    for row in roster():
        if row["split"] != role:
            continue
        fold = row["fold"] if role == "train" else 0
        if previous != fold:
            previous = fold
            models = models_for(fit, cfg, previous)["partition"]
        gt, gc = map(Instances.from_mask, truth(row))
        cell, child = prediction(row)
        parent = Instances.from_mask(cell)
        a, b = _matching(instance_overlap(gt, parent), 0.5)
        gl = assign_parents(gt, gc)
        group = {
            int(parent.ids[j]): i
            for i, j in zip(a, b, strict=True)
            if gl.child_count[i] >= 2
        }
        items = [c for c in candidates(cell, child, cfg) if c.parent_id in group]
        if not items:
            continue
        rgb = image(row)
        x = torch.as_tensor(
            np.stack([crop_features(c.frame, rgb, c.mother) for c in items]),
            device=DEVICE,
            dtype=torch.float16,
        )
        z = (
            align_partitions(torch.stack([predict(m, x) for m in models]), x[:, 3])
            .cpu()
            .numpy()
        )
        original = Instances.from_mask(child)
        cover = gc.overlap(original) / gc.areas[:, None]
        case = [
            {
                "field": row["id"],
                "parent": c.parent_id,
                "gt_parent": int(gt.ids[group[c.parent_id]]),
            }
            for c in items
        ]
        for rec, item in zip(case, items, strict=True):
            col = np.searchsorted(original.ids, item.child_id)
            fractions = cover[gl.parent == group[item.parent_id], col]
            rec["second_coverage"] = float(np.sort(fractions)[-2])
            rec["eligible_support"] = bool(rec["second_coverage"] >= 0.5)
        for method, partitions in (("axis", [None] * len(items)), ("learned", z)):
            changes = []
            for rec, c, part in zip(case, items, partitions, strict=True):
                edit = split_pixels(c, cfg, part)
                rec[method + "_applied"] = edit is not None
                if edit is not None:
                    changes.append((c, edit))
            kids = Instances.from_mask(apply_edits(child, changes))
            g, p = _matching(instance_overlap(gc, kids), 0.5)
            owner = assign_parents(parent, kids).parent
            for rec in case:
                j = np.searchsorted(parent.ids, rec["parent"])
                rec[method + "_correct"] = bool(
                    ((owner[p] == j) & (gl.parent[g] == group[rec["parent"]])).sum()
                    >= 2
                )
        results.extend(case)
        print(row["id"], len(results), flush=True)
    if role == "train" and (OUT / "oracle_train.json").is_file():
        old = read_recipe(OUT / "oracle_train.json")["cases"]
        assert [{k: c[k] for k in old[0]} for c in results] == old
    write_json(OUT / f"conditional_{role}.json", {"cases": results})
    print({k: sum(c[k] for c in results) for k in list(results[0])[3:]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["train", "val"])
    main(parser.parse_args().role)
