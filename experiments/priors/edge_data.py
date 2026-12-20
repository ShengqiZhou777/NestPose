"""Native outer boundary inputs with fixed per-pixel ownership proposals."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from crops import image
from fields import truth
from geometry import GROUPS, morph_group
from inputs import development, masks
from prepare import match_indices
from scipy.ndimage import distance_transform_edt
from survey import OUT, geometry

from nestpose.data import read_recipe, write_json
from nestpose.phenotypes import Instances, assign_parents, instance_regions

EDGE = read_recipe(Path(__file__).with_name("edges.yaml"))
ROOT = OUT / "edges"


def owner_features(cells: np.ndarray, children: np.ndarray, rgb: np.ndarray) -> tuple:
    a, k = map(Instances.from_mask, (cells, children))
    if not len(a.ids) or cells.max() > 65535:
        raise ValueError("This study requires nonempty 16-bit parent labels")
    bg = cells == 0
    outside, near = distance_transform_edt(bg, return_indices=True)
    owner = cells[near[0], near[1]].astype(np.uint16)
    owner[outside > 6] = 0
    inside = cv2.distanceTransform((~bg).astype(np.uint8), cv2.DIST_L2, 5)
    signed = np.where(bg, 0.5 - outside, inside - 0.5)
    band = np.abs(signed) <= EDGE["radius"] - 0.5 + 1e-5
    phi = np.rint(32 * signed.clip(-3, 3) + 128).astype(np.uint8)
    adjacent = owner.copy()
    adjacent[adjacent == 0] = 65535
    kernel = np.ones((5, 5), np.uint8)
    collision = (cv2.dilate(owner, kernel) != cv2.erode(adjacent, kernel)) & (
        owner != 0
    )
    related = np.zeros(int(children.max()) + 1, np.uint32)
    ids = assign_parents(a, k).parent
    valid = ids >= 0
    related[k.ids[valid]] = a.ids[ids[valid]]
    own = (children > 0) & (related[children] == owner) & (owner > 0)
    foreign = (children > 0) & ~own
    kid_dist = cv2.distanceTransform((children == 0).astype(np.uint8), cv2.DIST_L2, 5)
    coords = np.zeros((*cells.shape, 2), np.uint8)
    groups = np.zeros(int(cells.max()) + 1, np.uint8)
    for mid, box, mask in instance_regions(a):
        edge = any(
            s.start == 0 or s.stop == v for s, v in zip(box, cells.shape, strict=True)
        )
        groups[mid] = 1 + GROUPS.index(morph_group(geometry(mask), edge))
        region = tuple(slice(max(0, s.start - 6), s.stop + 6) for s in box)
        pts = np.column_stack(np.nonzero(cells[region] == mid))
        mu = pts.mean(0)
        val, vec = np.linalg.eigh((pts - mu).T @ (pts - mu) / len(pts))
        own_points = np.nonzero(owner[region] == mid)
        xy = (np.column_stack(own_points) - mu) @ vec
        rel = np.abs(xy) / (2 * np.sqrt(np.maximum(val, 1)))
        coords[region][own_points] = np.rint(128 * rel.clip(0, 1.99)).astype(np.uint8)
    channels = np.stack(
        [
            *np.rint(rgb * 255).astype(np.uint8),
            ~bg,
            phi,
            collision,
            own,
            foreign,
            np.rint(16 * np.minimum(kid_dist, 15)),
            coords[:, :, 0],
            coords[:, :, 1],
            groups[owner],
        ],
        axis=-1,
    ).astype(np.uint8)
    return channels, owner, band, groups


def prepare(job: tuple) -> dict:
    row, source, folder = job
    cv2.setNumThreads(1)
    cells, kids = masks(row, source)
    x, owner, band, groups = owner_features(cells, kids, image(row))
    arrays = {"x": x, "owner": owner, "band": band, "group_lookup": groups}
    stats = {"field": row["id"], "band": int(band.sum())}
    if row["split"] == "train":
        if source != "full119":
            raise ValueError("Only train on full119 inputs")
        gt = Instances.from_mask(truth(row)[0])
        links = match_indices(gt, Instances.from_mask(cells))
        lut = np.zeros(len(groups), np.uint32)
        for mid, i in links.items():
            lut[mid] = gt.ids[i]
        mapped = lut[owner]
        known = band & (mapped > 0) & ((gt.mask == 0) | (gt.mask == mapped))
        labels = np.full(cells.shape, 255, np.uint8)
        labels[known] = gt.mask[known] > 0
        anchors = np.flatnonzero(known & (np.abs(x[:, :, 4].astype(int) - 128) <= 16))
        if len(anchors) < 1:
            raise ValueError("No eligible training edges")
        arrays.update(labels=labels, anchors=anchors.astype(np.int32))
        stats.update(
            known=int(known.sum()),
            positive=int((labels == 1).sum()),
            anchors=len(anchors),
        )
    with (folder / f"{row['id']}.npz").open("xb") as stream:
        np.savez(stream, **arrays)
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=["train", "val"])
    p.add_argument("source", choices=["d4", "full119"])
    args = p.parse_args()
    dest = ROOT / f"{args.role}_{args.source}"
    dest.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(4) as pool:
        info = []
        for n, result in enumerate(
            pool.map(prepare, [(r, args.source, dest) for r in development(args.role)]),
            1,
        ):
            info.append(result)
            print(n, result, flush=True)
    write_json(dest / "index.json", {"rows": info})
