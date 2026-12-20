"""Form real predicted parent crops; keep supervision separate from input channels."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from crops import image
from fields import truth
from geometry import CFG, features, parents
from inputs import development, masks
from survey import OUT

from nestpose.data import write_json
from nestpose.metrics import _matching, instance_overlap
from nestpose.phenotypes import Instances, assign_parents


def match_indices(a: Instances, b: Instances) -> dict:
    gt, pred = _matching(instance_overlap(a, b), 0.5)
    return dict(zip(b.ids[pred], gt, strict=True))


def supervision(row: dict, cell: np.ndarray, child: np.ndarray, items: list) -> dict:
    if row["split"] != "train":
        raise ValueError("Supervision is for training only")
    g, k = map(Instances.from_mask, truth(row))
    a, b = map(Instances.from_mask, (cell, child))
    pm, cm = match_indices(g, a), match_indices(k, b)
    links = assign_parents(g, k)
    counts, valid, pair_targets, strict = [], [], [], []
    for item in items:
        c = item.candidate
        mother = pm.get(c.parent_id)
        ids = (
            np.flatnonzero(links.parent == mother)
            if mother is not None
            else np.empty(0, int)
        )
        counts.append(len(ids) if mother is not None else -1)
        fractions = links.overlap_pixels[ids] / k.areas[ids]
        valid.append(bool(len(ids) and fractions.min() >= CFG["min_containment"]))
        strict.append(
            bool(
                len(ids) >= 2
                and item.second_id is not None
                and cm.get(c.child_id, -1) in ids
                and cm.get(item.second_id, -1) in ids
            )
        )
        labels = np.zeros(c.support.shape, np.int8)
        if len(ids) == 2 and valid[-1]:
            patch = k.mask[c.frame.region]
            labels = (
                (patch == k.ids[ids[0]]).astype(np.int8)
                - (patch == k.ids[ids[1]]).astype(np.int8)
            ) * c.support
        y = c.frame.forward(labels, order=0)
        if min((y > 0).sum(), (y < 0).sum()) < 16:
            y.fill(0)
        pair_targets.append(y)
    return {
        "n_gt": np.array(counts),
        "valid": np.array(valid),
        "pairs": np.stack(pair_targets),
        "strict": np.array(strict),
    }


def prepare(args: tuple) -> dict:
    row, source, dest = args
    cv2.setNumThreads(1)
    a, b = masks(row, source)
    items = list(parents(a, b))
    rgb = image(row)
    x, ctx = zip(*(features(item, rgb) for item in items), strict=True)
    data = {
        "x": np.asarray(x, np.float16),
        "context": np.asarray(ctx),
        "ids": [c.candidate.parent_id for c in items],
        "double": [c.second_id is not None for c in items],
        "eligible": [c.can_edit for c in items],
        "group": [c.group for c in items],
    }
    info = {
        "field": row["id"],
        "fold": row["fold"],
        "count": len(items),
        "source": source,
    }
    if row["split"] == "train" and source == "full119":
        y = supervision(row, a, b, items)
        data.update(y)
        info.update(
            positives=int(((y["n_gt"] >= 2) & y["valid"]).sum()),
            negatives=int(((y["n_gt"] == 1) & y["valid"]).sum()),
            partition=int(y["pairs"].any((1, 2)).sum()),
            merge=int((np.asarray(data["double"]) & data["eligible"]).sum()),
        )
    if not np.isfinite(data["x"]).all() or not np.isfinite(data["context"]).all():
        raise ValueError("Invalid features")
    with (dest / (row["id"] + ".npz")).open("xb") as f:
        np.savez(f, **data)
    return info


def main(role: str, source: str) -> None:
    rows = development(role)
    dest = OUT / f"views_{role}_{source}"
    dest.mkdir(exist_ok=False)
    with ProcessPoolExecutor(4) as pool:
        info = list(pool.map(prepare, [(r, source, dest) for r in rows]))
    write_json(dest / "index.json", {"rows": info})
    print(
        role,
        source,
        len(rows),
        {
            k: sum(r[k] for r in info)
            for k in info[0]
            if k not in ("field", "fold", "source")
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["train", "val"])
    parser.add_argument("source", choices=["full119", "d4"])
    args = parser.parse_args()
    main(args.role, args.source)
