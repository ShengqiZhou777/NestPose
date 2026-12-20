"""Image-only descriptors of candidate interfaces. Label information is attached afterwards."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
from crops import image
from direction import generate, outcome, projections
from fields import truth
from geometry import parents
from inputs import development, masks
from survey import OUT

from nestpose.phenotypes import Instances, assign_parents

ROOT = OUT / "ranking"


def descriptors(item, rgb: np.ndarray) -> tuple[list, np.ndarray]:
    """Symmetric measurements of both sides of each candidate in native pixels."""
    c = item.candidate
    options = list(generate(c, dense=True))
    if not options:
        return [], np.empty((0, 0))
    pixels = np.column_stack(np.nonzero(c.support))
    gy, gx = pixels.T
    local = rgb[(slice(None), *c.frame.region)]
    col = local[:, gy, gx].T
    intensity = col @ np.array([0.25, 0.5, 0.25])
    lum = (local[0] + 2 * local[1] + local[2]) / 4
    dy, dx = np.gradient(lum)
    grad = np.stack([dy[gy, gx], dx[gy, gx]], 1)
    raw = pixels @ c.frame.basis[:, ::-1]
    coords = projections(c)
    theta = np.deg2rad(np.array([int(k.split("_deg")[1]) for k, _ in options]))
    percent = np.array([float(k[1:4]) for k, _ in options])
    normals = np.stack([np.cos(theta), np.sin(theta)], 1)
    proj = normals @ coords.T
    offsets = np.array([np.quantile(t, q) for t, q in zip(proj, percent, strict=True)])
    physical = (normals / np.maximum(raw.std(0), 1)) @ c.frame.basis[:, ::-1].T
    factor = np.linalg.norm(physical, axis=1, keepdims=True)
    distance = (proj - offsets[:, None]) / factor
    gradient = grad @ (physical / factor).T
    side = np.stack([cut[gy, gx] for _, cut in options]).astype(float)
    weight = side / side.sum(1, keepdims=True) - (1 - side) / (1 - side).sum(
        1, keepdims=True
    )
    n = len(pixels)
    width = np.sqrt(n)
    center = weight @ coords
    separation = np.abs(weight @ raw)
    center_band = np.abs(distance) <= 1.5
    flanks = (np.abs(distance) > 1.5) & (np.abs(distance) <= 5)

    def mean_on(values, mask):
        return (values * mask).sum(1) / np.maximum(mask.sum(1), 1)

    strength = np.maximum(intensity.std(), 0.04)
    bright = (mean_on(intensity, center_band) - mean_on(intensity, flanks)) / strength
    edge = mean_on(np.abs(gradient.T), center_band) / strength
    edge_bias = 2 * mean_on(np.abs(gradient.T), center_band) - mean_on(
        np.abs(gradient.T), flanks
    )
    side_delta = np.abs(weight @ col) / np.maximum(col.std(0), 0.04)
    ratio = side.mean(1)
    mass = center_band.sum(1) / width
    waist = mass / (1 + flanks.sum(1) / width)
    along = normals[:, 0] ** 2
    perp = 1 - along
    corr = np.corrcoef(coords.T)[0, 1] if np.all(coords.std(0) > 0) else 0.0
    reference = normals[:, 0] * normals[:, 1] * corr
    geometric = np.column_stack(
        [
            along,
            ratio,
            (ratio - 0.5) ** 2,
            mass,
            waist,
            reference,
            np.abs(center),
            np.linalg.norm(center, axis=1),
            np.linalg.norm(separation, axis=1) / width,
        ]
    )
    texture = np.column_stack(
        [
            bright,
            bright**2,
            edge,
            edge_bias,
            side_delta,
            mean_on(np.abs(gradient.T), flanks) / strength,
            np.abs(
                mean_on(intensity, (distance >= 0) & (distance <= 4))
                - mean_on(intensity, (distance < 0) & (distance >= -4))
            )
            / strength,
        ]
    )
    props = np.array(
        [
            np.log(max(item.stats["aspect"], 0.1) / 7),
            item.stats["solidity"] - 0.85,
            np.log((raw.std(0)[0] + 1) / (raw.std(0)[1] + 1)),
            n / c.area,
            np.log(n / 1400),
            float(item.group == "border"),
            float(item.group == "irregular"),
        ]
    )
    shape = np.column_stack(
        [
            perp[:, None] * props[None],
            perp * bright,
            perp * edge,
            perp * waist,
            perp * ratio,
        ]
    )
    return [k for k, _ in options], np.concatenate(
        [geometric, texture, shape], axis=1
    ).astype(np.float32)


def field_features(task: tuple) -> list:
    row, source, selected = task
    cv2.setNumThreads(1)
    rgb = image(row)
    cell, child = masks(row, source)
    gt, kids = map(Instances.from_mask, truth(row))
    original = Instances.from_mask(child)
    gl = assign_parents(gt, kids)
    overlap = kids.overlap(original)
    samples = []
    for item in parents(cell, child):
        c = item.candidate
        if c.parent_id not in selected:
            continue
        tags, features = descriptors(item, rgb)
        if not tags:
            continue
        meta = selected[c.parent_id]
        ids = np.flatnonzero(gl.parent == np.searchsorted(gt.ids, meta["gt_parent"]))
        own = overlap[ids, np.searchsorted(original.ids, c.child_id)]
        patch = kids.mask[c.frame.region]
        for i, (tag, cut) in enumerate(generate(c, dense=True)):
            assert tags[i] == tag
            quality = outcome(
                int(cut.sum()),
                c.child_area,
                (patch[cut, None] == kids.ids[ids][None]).sum(0),
                own,
                kids.areas[ids],
            )
            samples.append(
                {
                    "field": row["id"],
                    "fold": row["fold"],
                    "source": source,
                    "role": row["split"],
                    "parent": c.parent_id,
                    "gt_parent": meta["gt_parent"],
                    "direction": meta["direction"],
                    "group": item.group,
                    "tag": tag,
                    "quality": quality,
                    "adaptive_correct": meta["correct"],
                    **{f"f{j}": v for j, v in enumerate(features[i])},
                }
            )
    return samples


def main():
    ROOT.mkdir(exist_ok=False)
    cases = pd.read_csv(OUT / "directions.csv")
    jobs = []
    for source in ("d4", "full119"):
        for role in ("train", "val"):
            for row in development(role):
                part = cases[(cases.source == source) & (cases.field == row["id"])]
                selected = {int(r["parent"]): r for r in part.to_dict("records")}
                if selected:
                    jobs.append((row, source, selected))
    with ProcessPoolExecutor(4) as pool:
        rows = pd.DataFrame(
            [row for group in pool.map(field_features, jobs) for row in group]
        )
    rows.to_csv(ROOT / "candidates.csv", index=False)
    print(rows.groupby(["role", "source"]).size())


if __name__ == "__main__":
    main()
