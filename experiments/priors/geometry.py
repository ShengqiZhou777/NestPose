"""Morphology-dependent parent coordinates and same-parent edit proposals."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d
from survey import geometry

from nestpose.child_edits import Candidate, apply_edits, split_pixels
from nestpose.data import read_recipe
from nestpose.phenotypes import (
    CanonicalROI,
    Instances,
    assign_parents,
    instance_regions,
)
from nestpose.splitting import crop_features

CFG = read_recipe(Path(__file__).with_name("priors.yaml"))
GROUPS = ("border", "irregular", "broad", "spindle", "slender")


def morph_group(props: dict, border: bool) -> str:
    if border:
        return "border"
    if props["solidity"] < 0.8 or props["parts"] > 1:
        return "irregular"
    aspect = props["aspect"]
    return "broad" if aspect < 6 else ("spindle" if aspect < 8 else "slender")


def coordinates(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Measure height and center along the long axis without warping image pixels."""
    y, x = np.indices(mask.shape, dtype=np.float32)
    height = mask.sum(0).astype(np.float32)
    valid = np.flatnonzero(height)
    if not len(valid):
        raise ValueError("Empty aligned parent")
    mid = np.interp(x[0], valid, (y * mask).sum(0)[valid] / height[valid])
    mid = gaussian_filter1d(mid, 3)
    width = gaussian_filter1d(height, 3)
    half = np.maximum(width * 0.5, 2)
    u = (2 * x - valid[0] - valid[-1]) / max(1, valid[-1] - valid[0])
    v = ((y - mid) / half).clip(-1.5, 1.5)
    taper = np.broadcast_to(width / max(1, width.max()), mask.shape)
    active = width[valid]
    shape = np.array(
        [
            active.std() / max(1, active.mean()),
            mid[valid].std() / max(1, active.mean()),
        ],
        np.float32,
    )
    return (np.stack([u, v, taper]) * mask).astype(np.float32), shape


@dataclass(frozen=True)
class Parent:
    candidate: Candidate
    second_id: int | None
    group: str
    stats: dict
    can_edit: bool


def parents(
    cells: np.ndarray, children: np.ndarray, cfg: dict = CFG
) -> Iterator[Parent]:
    a, b = map(Instances.from_mask, (cells, children))
    links = assign_parents(a, b)
    for i, (mid, box, mother) in enumerate(instance_regions(a)):
        if a.areas[i] < cfg["min_area"] or links.child_count[i] not in (1, 2):
            continue
        which = np.flatnonzero(links.parent == i)
        fractions = links.overlap_pixels[which] / b.areas[which]
        labels = [int(x) for x in b.ids[which]]
        inside = children[box]
        support = mother & (inside == labels[0])
        second = None
        editable = bool(fractions.min() >= cfg["min_containment"])
        if len(which) == 2:
            second = labels[1]
            other = mother & (inside == second)
            editable = bool(
                fractions.min() >= cfg["merge_containment"]
                and distance_transform_edt(~support)[other].min() <= cfg["merge_gap"]
            )
            support |= other
        props = geometry(mother)
        edge = any(
            s.start == 0 or s.stop == size
            for s, size in zip(box, cells.shape, strict=True)
        )
        candidate = Candidate(
            mid,
            labels[0],
            int(a.areas[i]),
            int(b.areas[which].sum()),
            CanonicalROI.fit(mother, box),
            mother,
            support,
        )
        yield Parent(candidate, second, morph_group(props, edge), props, editable)


def features(item: Parent, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = item.candidate
    base = crop_features(c.frame, rgb, c.mother)
    mask = base[3] > 0
    union = c.frame.forward(c.support.astype(np.uint8), order=0)
    dist = distance_transform_edt(union).astype(np.float32)
    dist /= max(1, dist.max())
    axes, curvature = coordinates(mask)
    gray = (base[0] + 2 * base[1] + base[2]) / 4
    difference = ((gray - gaussian_filter(gray, 3)) * 4).clip(-1, 1) * mask
    planes = np.concatenate((base, union[None], dist[None], axes, difference[None]))
    context = np.r_[
        np.log(max(1, item.stats["aspect"]) / 7),
        (item.stats["solidity"] - 0.85) * 5,
        curvature * 2,
        c.child_area / c.area,
        np.eye(len(GROUPS))[GROUPS.index(item.group)],
    ]
    return planes, context.astype(np.float32)


def apply_plan(
    child: np.ndarray, items: list[Parent], cuts: dict[int, np.ndarray], merge: set[int]
) -> np.ndarray:
    """Only edit a single candidate per parent and leave its foreground unchanged."""
    if cuts.keys() & merge:
        raise ValueError("Conflicting operations")
    changes = []
    translation = {}
    for item in items:
        c = item.candidate
        if c.parent_id not in cuts and c.parent_id not in merge:
            continue
        if not item.can_edit:
            raise ValueError("Unsafe candidate")
        if c.parent_id in merge:
            if item.second_id is None:
                raise ValueError("Need two children")
            translation[item.second_id] = c.child_id
        else:
            if item.second_id is not None:
                raise ValueError("Need one child")
            changes.append((c, cuts[c.parent_id]))
    if len(changes) != len(cuts) or len(translation) != len(merge):
        raise ValueError("Missing parent")
    result = apply_edits(child, changes)
    for old, new in translation.items():
        result[child == old] = new
    return result


def partition(item: Parent, logits: np.ndarray | None) -> np.ndarray | None:
    if item.second_id is not None or not item.can_edit:
        return None
    return split_pixels(item.candidate, CFG, logits)
