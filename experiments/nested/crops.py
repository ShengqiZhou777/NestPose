"""Build cross-fit training tensors from manual training labels alone."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from fields import checked, roster, truth

from nestpose.data import read_image, read_recipe, work_image, write_json
from nestpose.phenotypes import (
    ROI_SHAPE,
    CanonicalROI,
    Instances,
    assign_parents,
    instance_regions,
)
from nestpose.splitting import crop_features

OUT = Path("outputs/archive/nested_review")
CFG = Path("configs/child_split.yaml")


def image(row: dict) -> np.ndarray:
    return work_image(
        read_image(checked(row["image"], row["work_image_sha256"])), clip=True
    )


def prepare(row: dict) -> dict:
    if row["split"] != "train":
        raise ValueError("Training crops require a manual train field")
    cfg = read_recipe(CFG)
    cells, children = map(Instances.from_mask, truth(row))
    rgb = image(row)
    links = assign_parents(cells, children)
    views, labels, areas, ids, pairs = [], [], [], [], []
    for i, (identity, box, mask) in enumerate(instance_regions(cells)):
        assigned = np.flatnonzero(links.parent == i)
        area = int(cells.areas[i])
        if not len(assigned) or area < cfg["min_area"]:
            continue
        inside = links.overlap_pixels[assigned] / children.areas[assigned]
        if inside.min() < cfg["min_containment"]:
            continue
        frame = CanonicalROI.fit(mask, box)
        pair = np.zeros(ROI_SHAPE, np.int8)
        if len(assigned) == 2:
            first, second = children.ids[assigned]
            patch = children.mask[box]
            target = (patch == first).astype(np.int8) - (patch == second).astype(
                np.int8
            )
            pair = frame.forward(target * mask, order=0)
            if not (pair.min() == -1 and pair.max() == 1):
                pair.fill(0)
        views.append(crop_features(frame, rgb, mask))
        labels.append(len(assigned) >= 2)
        ids.append(identity)
        pairs.append(pair)
        areas.append(area)
    path = OUT / "train_crops" / (row["id"] + ".npz")
    with path.open("xb") as f:
        np.savez(
            f,
            x=np.asarray(views, dtype=np.float16),
            labels=labels,
            pairs=pairs,
            areas=areas,
            ids=ids,
        )
    return {
        "field": row["id"],
        "fold": row["fold"],
        "count": len(ids),
        "positives": sum(labels),
        "partitions": sum(bool(t.any()) for t in pairs),
    }


if __name__ == "__main__":
    rows = [r for r in roster() if r["split"] == "train"]
    (OUT / "train_crops").mkdir(exist_ok=False)
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(prepare, rows))
    write_json(OUT / "train_crops/index.json", {"rows": results})
    print(
        len(rows),
        {k: sum(r[k] for r in results) for k in ("count", "positives", "partitions")},
    )
