"""Label-free cut and merge decisions with conservative containment checks."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from geometry import CFG, Parent, partition
from scipy.ndimage import gaussian_filter1d

from nestpose.data import read_recipe
from nestpose.phenotypes import ROI_SHAPE


def neck(item: Parent, rgb: np.ndarray) -> np.ndarray | None:
    """Compare candidate interfaces on the native support in eight directions."""
    c = item.candidate
    y, x = np.nonzero(c.support)
    coords = np.column_stack((y, x)) @ c.frame.basis
    local = rgb[(slice(None), *c.frame.region)][:, y, x]
    luma = (local[0] + 2 * local[1] + local[2]) / 4
    contrast = (luma - luma.mean()) / max(luma.std(), 0.04)
    best = -np.inf
    choice = None
    for a in np.arange(8) * np.pi / 8:
        axis = coords @ np.array([np.sin(a), np.cos(a)])
        t = np.rint(axis - axis.min()).astype(int)
        h = np.bincount(t).astype(float)
        mass = h.cumsum() / len(t)
        ix = np.flatnonzero((mass >= 0.30) & (mass <= 0.70))
        if not len(ix):
            continue
        smoothed = gaussian_filter1d(h, 1.5)
        w = smoothed[ix]
        delta = max(3, round(0.14 * len(h)))
        near = (
            smoothed[np.maximum(0, ix - delta)]
            + smoothed[np.minimum(len(h) - 1, ix + delta)]
        ) / 2
        valley = gaussian_filter1d(np.bincount(t, weights=contrast), 1.5)[
            ix
        ] / np.maximum(w, 1.0)
        merit = (
            (near - w) / np.maximum(near, 1)
            + 0.35 * valley
            - 0.8 * np.abs(mass[ix] - 0.5)
            - 0.15 * w / np.sqrt(len(t))
        )
        j = merit.argmax()
        if merit[j] > best:
            best = merit[j]
            choice = t > ix[j]
    if choice is None:
        return None
    cut = np.zeros_like(c.support)
    cut[y, x] = choice
    if choice.sum() > len(choice) / 2:
        cut = c.support & ~cut
    if cut.sum() < max(
        CFG["min_child_pixels"], CFG["min_child_fraction"] * c.child_area
    ):
        return None
    if 2 * (c.support.sum() - cut.sum()) <= c.child_area - cut.sum():
        return None
    return cut


@dataclass
class Estimates:
    score: np.ndarray
    bits: np.ndarray
    high: np.ndarray
    low: np.ndarray

    def cut(self, index: int, seed: int = 0) -> np.ndarray:
        return np.unpackbits(
            self.bits[seed, index], axis=-1, count=ROI_SHAPE[1]
        ).astype(bool)


def read_field(filepath: Path, field: str, ids: list, level: dict) -> Estimates:
    with np.load(filepath, allow_pickle=False) as f:
        ix = np.flatnonzero(f["field"] == field)
        if not np.array_equal(f["ids"][ix], ids):
            raise ValueError(f"Candidate list changed for {field}")
        return Estimates(
            f["prob"][:, ix],
            f["part"][:, ix],
            np.array(level["split"]),
            np.array(level["merge"]),
        )


def all_estimates(
    folder: Path, source: str, role: str, field: str, items: list[Parent]
) -> dict:
    ids = [c.candidate.parent_id for c in items]
    thresholds = read_recipe(folder / "thresholds.json")
    return {
        name: read_field(
            folder / f"{role}_{source}_{name}.npz",
            field,
            ids,
            thresholds["adaptive" if name == "average" else name],
        )
        for name in [*CFG["modes"], "average"]
    }


def decide(
    items: list[Parent],
    pred: Estimates,
    seed: int = 0,
    method: str = "learned",
    rgb: np.ndarray | None = None,
) -> tuple[dict, set]:
    cuts, joins = {}, set()
    for i, item in enumerate(items):
        if not item.can_edit:
            continue
        mid = item.candidate.parent_id
        score = pred.score[seed, i]
        if item.second_id is not None:
            if score < pred.low[seed]:
                joins.add(mid)
        elif score >= pred.high[seed]:
            if method == "neck":
                pixels = neck(item, rgb)
            elif method == "axis":
                pixels = partition(item, None)
            elif method == "learned":
                pixels = partition(item, pred.cut(i, seed))
            else:
                raise ValueError(method)
            if pixels is not None:
                cuts[mid] = pixels
    return cuts, joins


def policies(items: list[Parent], predictions: dict, rgb: np.ndarray, *, seeds: bool):
    yield "base", {}, set()
    yield (
        "geometry_merge",
        {},
        {
            c.candidate.parent_id
            for c in items
            if c.can_edit and c.second_id is not None
        },
    )
    for mode, pred in predictions.items():
        cuts, joins = decide(items, pred)
        yield mode, cuts, joins
        if mode == "adaptive":
            yield "split_only", cuts, set()
            yield "merge_only", {}, joins
            for style in ("axis", "neck"):
                yield f"adaptive_{style}", *decide(items, pred, method=style, rgb=rgb)
        if seeds and mode != "average":
            for si, seed in enumerate(CFG["seeds"], 1):
                yield f"{mode}_{seed}", *decide(items, pred, seed=si)
