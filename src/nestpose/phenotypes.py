"""Canonical mother ROIs and nested phenotypes."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates

ROI_SHAPE = (64, 192)


@dataclass(frozen=True)
class CanonicalROI:
    center: np.ndarray
    basis: np.ndarray
    scale: np.ndarray
    region: tuple[slice, slice]

    @classmethod
    def fit(cls, mother: np.ndarray, region: tuple[slice, slice]) -> "CanonicalROI":
        points = np.column_stack(np.nonzero(mother))
        mean = points.mean(axis=0)
        _, axes = np.linalg.eigh((points - mean).T @ (points - mean))
        major = axes[:, -1]
        if major[1] < 0 or (major[1] == 0 and major[0] < 0):
            major = -major
        basis = np.stack(([major[1], -major[0]], major), axis=1)
        projection = (points - mean) @ basis
        low, high = projection.min(axis=0), projection.max(axis=0)
        center = mean + basis @ ((low + high) / 2)
        return cls(center, basis, 1.25 * (high - low + 1) / np.array(ROI_SHAPE), region)

    def forward(self, patch: np.ndarray, *, order: int) -> np.ndarray:
        grid = np.indices(ROI_SHAPE).reshape(2, -1)
        coords = self.center[:, None] + self.basis @ (
            (grid - (np.array(ROI_SHAPE)[:, None] - 1) / 2) * self.scale[:, None]
        )
        return map_coordinates(
            patch, coords.reshape((2, *ROI_SHAPE)), order=order, mode="grid-constant"
        )

    def inverse(self, roi: np.ndarray, mother: np.ndarray) -> np.ndarray:
        grid = np.indices(mother.shape).reshape(2, -1)
        coords = (self.basis.T @ (grid - self.center[:, None])) / self.scale[
            :, None
        ] + (np.array(ROI_SHAPE)[:, None] - 1) / 2
        patch = map_coordinates(
            roi, coords.reshape((2, *mother.shape)), order=0, mode="grid-constant"
        )
        return np.where(mother, patch, 0)

    def features(
        self, rgb: np.ndarray, mother: np.ndarray, probability: np.ndarray | None = None
    ) -> np.ndarray:
        # RGB and teacher probability include context beyond the mother bounding box.
        y, x = self.region
        margin = int(np.ceil(max(self.scale * ROI_SHAPE)))
        expanded = (
            slice(max(0, y.start - margin), min(rgb.shape[-2], y.stop + margin)),
            slice(max(0, x.start - margin), min(rgb.shape[-1], x.stop + margin)),
        )
        offset = np.array([y.start - expanded[0].start, x.start - expanded[1].start])
        view = CanonicalROI(self.center + offset, self.basis, self.scale, expanded)
        mask = self.forward(mother.astype(np.uint8), order=0)
        distance = distance_transform_edt(mask).astype(np.float32)
        distance /= max(distance.max(), 1)
        channels = [view.forward(ch[expanded], order=1) for ch in rgb]
        channels.extend((mask, distance))
        if probability is not None:
            channels.append(view.forward(probability[expanded], order=1))
        return np.stack(channels).astype(np.float32)


def _validate_mask(mask):
    mask = np.asarray(mask)
    if mask.ndim != 2 or not mask.size or mask.dtype.kind not in "iu":
        raise ValueError("Expected a nonempty 2D integer instance mask")
    if mask.dtype.kind == "i" and mask.min() < 0:
        raise ValueError("Negative instance IDs are invalid")
    return mask


@dataclass(frozen=True)
class Instances:
    mask: np.ndarray
    ids: np.ndarray
    areas: np.ndarray

    @classmethod
    def from_mask(cls, mask):
        mask = _validate_mask(mask)
        ids, areas = np.unique(mask[mask > 0], return_counts=True)
        return cls(mask, ids, areas)

    def overlap(self, other):
        if self.mask.shape != other.mask.shape:
            raise ValueError("Instance masks must share one pixel grid")
        joint = (self.mask > 0) & (other.mask > 0)
        left = np.searchsorted(self.ids, self.mask[joint])
        right = np.searchsorted(other.ids, other.mask[joint])
        shape = (len(self.ids), len(other.ids))
        return np.bincount(
            left * shape[1] + right, minlength=shape[0] * shape[1]
        ).reshape(shape)


@dataclass(frozen=True)
class Parents:
    # Arrays indexed by positive instance positions in increasing numeric ID order.
    parent: np.ndarray
    overlap_pixels: np.ndarray
    child_count: np.ndarray
    child_area_ratio: np.ndarray
    inside_any_parent: int


def best_parents(overlap: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First maximum per child in a pixel or containment matrix, -1 if disjoint."""
    if not overlap.shape[0]:
        return np.full(overlap.shape[1], -1, np.intp), np.zeros(
            overlap.shape[1], overlap.dtype
        )
    parent = overlap.argmax(axis=0)
    best = overlap[parent, np.arange(len(parent))]
    parent[best <= 0] = -1
    return parent, best


def assign_parents(cells, children, *, min_overlap_frac=0.0):
    """Assign the largest-overlap cell if the child fraction meets the floor."""
    if not 0 <= min_overlap_frac <= 1:
        raise ValueError("min_overlap_frac must be between zero and one")
    overlap = cells.overlap(children)
    parent, overlap_pixels = best_parents(overlap)
    parent[overlap_pixels < min_overlap_frac * children.areas] = -1
    assigned = parent >= 0
    count = np.bincount(parent[assigned], minlength=len(cells.ids))
    area = np.bincount(
        parent[assigned], weights=children.areas[assigned], minlength=len(cells.ids)
    )
    return Parents(
        parent, overlap_pixels, count, area / cells.areas, int(overlap.sum())
    )


def instance_regions(instances):
    """Yield label, box and membership without allocating up to the largest raw ID."""
    from scipy.ndimage import find_objects

    dense = np.zeros(instances.mask.shape, np.int32)
    valid = instances.mask > 0
    dense[valid] = 1 + np.searchsorted(instances.ids, instances.mask[valid])
    for label, box in zip(instances.ids, find_objects(dense), strict=True):
        yield int(label), box, instances.mask[box] == label


def mother_views(cells, rgb, probability, *, min_area=50, selected=None):
    for label, box, mask in instance_regions(Instances.from_mask(cells)):
        if mask.sum() < min_area or (selected is not None and label not in selected):
            continue
        frame = CanonicalROI.fit(mask, box)
        yield label, frame.features(rgb, mask, probability)


def geometry_targets(parents, children, radius=3):
    """Mark interfaces only between sisters within their largest-overlap mother."""
    mothers, offspring = map(Instances.from_mask, (parents, children))
    links = assign_parents(mothers, offspring).parent
    owned = np.zeros((len(offspring.ids) + 1,), dtype=parents.dtype)
    valid = links >= 0
    owned[1:][valid] = mothers.ids[links[valid]]
    child_index = np.searchsorted(offspring.ids, children) + 1
    child_index[children == 0] = 0
    owner = owned[child_index]
    owner = np.where(owner == parents, owner, 0)
    seam = np.zeros(parents.shape, bool)
    height, width = parents.shape
    for dy in range(radius + 1):
        for dx in range(-radius, radius + 1):
            if not 0 < dy * dy + dx * dx <= radius**2 or (dy == 0 and dx <= 0):
                continue
            h, w = height - dy, width - abs(dx)
            if h <= 0 or w <= 0:
                continue
            a, b = max(0, -dx), max(0, dx)
            left, right = np.s_[:h, a : a + w], np.s_[dy : dy + h, b : b + w]
            mother = owner[left]
            joined = (
                (mother > 0)
                & (mother == owner[right])
                & (children[left] != children[right])
            )
            steps = max(dy, abs(dx))
            for step in range(steps + 1):
                y = round(step * dy / steps)
                x = a + round(step * dx / steps)
                interior = np.s_[y : y + h, x : x + w]
                seam[interior] |= joined & (parents[interior] == mother)
    outside = (
        distance_transform_edt(parents == 0) > 2
        if mothers.ids.size
        else np.ones_like(seam)
    )
    return seam, outside


def phenotype_rows(parent, child=None, division=None, *, field="", pixel_size=None):
    parents = Instances.from_mask(parent)
    children = Instances.from_mask(np.zeros_like(parent) if child is None else child)
    links = assign_parents(parents, children)
    for i, (identity, box, mask) in enumerate(instance_regions(parents)):
        coords = np.column_stack(np.nonzero(mask)).astype(float)
        center = coords.mean(axis=0)
        covariance = (coords - center).T @ (coords - center) / len(coords)
        axes = np.sqrt(np.maximum(np.linalg.eigvalsh(covariance), 0)) * 4
        assigned = links.parent == i
        leak = int((children.areas[assigned] - links.overlap_pixels[assigned]).sum())
        row = {
            "field": field,
            "parent_id": identity,
            "area_px": int(parents.areas[i]),
            "centroid_y": float(center[0] + box[0].start),
            "centroid_x": float(center[1] + box[1].start),
            "major_axis_px": float(axes[1]),
            "minor_axis_px": float(axes[0]),
            "child_ids": " ".join(str(value) for value in children.ids[assigned]),
            "child_count": int(links.child_count[i]),
            "child_area_ratio": float(links.child_area_ratio[i]),
            "child_leaked_pixels": leak,
            "leakage_flag": bool(leak),
            "p_dividing": None if division is None else division.get(identity),
        }
        if pixel_size is not None:
            row.update(
                area_um2=row["area_px"] * pixel_size**2,
                major_axis_um=row["major_axis_px"] * pixel_size,
                minor_axis_um=row["minor_axis_px"] * pixel_size,
            )
        yield row
