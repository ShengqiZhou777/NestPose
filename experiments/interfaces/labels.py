"""Attach native contact supervision to immutable training crops; no validation loads."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from evaluate import Field
from geometry import parents
from inputs import development, masks
from scipy.ndimage import distance_transform_edt
from survey import OUT

from nestpose.data import read_recipe, sha256, write_json
from nestpose.phenotypes import ROI_SHAPE

ROOT = Path("outputs/archive/interface_routing")
CONFIG = Path(__file__).with_name("routing.yaml")
RECIPE = read_recipe(CONFIG)


def labels_for(row: dict) -> dict:
    if row["split"] != "train":
        raise ValueError("Interface targets only use manual training fields")
    cv2.setNumThreads(1)
    path = OUT / "views_train_full119" / (row["id"] + ".npz")
    with np.load(path, allow_pickle=False) as f:
        ids, valid, gt, paired = [f[k] for k in ("ids", "valid", "n_gt", "pairs")]
    cell, child = masks(row, "full119")
    items = list(parents(cell, child))
    if not np.array_equal(ids, [p.candidate.parent_id for p in items]):
        raise ValueError("Different parent roster")
    field = Field(row, cell, child)
    targets = np.zeros((len(items), *ROI_SHAPE), np.uint8)
    observed = np.zeros(len(items), bool)
    for i in np.flatnonzero(valid & (gt == 2) & paired.any(axis=(1, 2))):
        item = items[i]
        c = item.candidate
        gt_boundary, region, _ = field.true_interface(item)
        if gt_boundary is None or not gt_boundary.any():
            continue
        distance = distance_transform_edt(~gt_boundary)
        heat = np.exp(-0.5 * (distance[region] / 1.5) ** 2).astype(np.float32)
        heat = c.frame.forward(heat, order=1) * c.frame.forward(c.support, order=0)
        if (heat >= 0.5).sum() >= 8:
            targets[i] = np.rint(255 * heat).astype(np.uint8)
            observed[i] = True
    fp = ROOT / "labels" / f"{row['id']}.npz"
    with fp.open("xb") as stream:
        np.savez_compressed(stream, ids=ids, target=targets, observed=observed)
    return {
        "field": row["id"],
        "fold": row["fold"],
        "n": len(ids),
        "negative": int((valid & (gt == 1)).sum()),
        "evidence": int(observed.sum()),
        "partition": int(paired.any((1, 2)).sum()),
        "sha256": sha256(fp),
        "views_sha256": sha256(path),
    }


def main() -> None:
    rows = development("train")
    (ROOT / "labels").mkdir(exist_ok=False)
    with ProcessPoolExecutor(4) as pool:
        entries = list(pool.map(labels_for, rows))
    stats = {
        k: sum(x[k] for x in entries)
        for k in ("n", "negative", "evidence", "partition")
    }
    write_json(ROOT / "labels/index.json", {"records": entries, "totals": stats})
    print(stats)


if __name__ == "__main__":
    main()
