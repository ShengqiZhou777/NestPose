"""Restricted edits that can change child IDs but not either foreground support."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from torch import Tensor

from .phenotypes import CanonicalROI, Instances, assign_parents, instance_regions


@dataclass(frozen=True)
class Candidate:
    parent_id: int
    child_id: int
    area: int
    child_area: int
    frame: CanonicalROI
    mother: np.ndarray
    support: np.ndarray


def candidates(parent: np.ndarray, child: np.ndarray, cfg: dict) -> Iterator[Candidate]:
    cells, children = map(Instances.from_mask, (parent, child))
    links = assign_parents(cells, children)
    for i, (identity, box, mask) in enumerate(instance_regions(cells)):
        if cells.areas[i] < cfg["min_area"] or links.child_count[i] != 1:
            continue
        j = int(np.flatnonzero(links.parent == i)[0])
        if links.overlap_pixels[j] < cfg["min_containment"] * children.areas[j]:
            continue
        support = mask & (child[box] == children.ids[j])
        yield Candidate(
            identity,
            int(children.ids[j]),
            int(cells.areas[i]),
            int(children.areas[j]),
            CanonicalROI.fit(mask, box),
            mask,
            support,
        )


def align_partitions(logits: Tensor, mothers: Tensor) -> Tensor:
    """Remove arbitrary per-crop label flips before averaging model predictions."""
    values = logits.sigmoid() - 0.5
    same = (values * values[:1] * mothers).sum((-2, -1), keepdim=True) >= 0
    return values.where(same, -values).mean(0)


def split_pixels(
    item: Candidate, cfg: dict, partition: np.ndarray | None = None
) -> np.ndarray | None:
    """Return the smaller side in native coordinates. The old ID keeps any exterior."""
    if partition is None:
        coords = np.column_stack(np.nonzero(item.support))
        axis = coords @ item.frame.basis[:, 1]
        right = np.zeros_like(item.support)
        right[item.support] = axis > np.median(axis)
    else:
        right = item.frame.inverse(partition > 0, item.support).astype(bool)
    if right.sum() > item.support.sum() / 2:
        right = item.support & ~right
    count = int(right.sum())
    if count < max(
        cfg["min_child_pixels"], cfg["min_child_fraction"] * item.child_area
    ):
        return None
    # More than half of the retained child must still belong to the same mother.
    if 2 * (item.support.sum() - count) <= item.child_area - count:
        return None
    return right


def apply_edits(
    child: np.ndarray, edits: list[tuple[Candidate, np.ndarray]]
) -> np.ndarray:
    """Assign one fresh ID per split. Do not silently reuse or truncate IDs."""
    result = child.astype(np.uint32, copy=True)
    largest = int(child.max(initial=0))
    if largest + len(edits) > np.iinfo(np.uint32).max:
        raise ValueError("No free child IDs within uint32")
    seen = set()
    for new, (item, pixels) in enumerate(edits, largest + 1):
        patch = result[item.frame.region]
        if (
            item.child_id in seen
            or pixels.dtype != bool
            or pixels.shape != patch.shape
            or not pixels.any()
            or not np.all((item.mother & (patch == item.child_id))[pixels])
        ):
            raise ValueError("Inconsistent child edit")
        patch[pixels] = new
        seen.add(item.child_id)
    return result
