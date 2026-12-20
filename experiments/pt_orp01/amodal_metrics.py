"""CPU metrics for independent pixel masks on a common image grid."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class InstanceMask:
    """Boolean cropped mask at (y, x). Background outside the crop is implicit."""

    y: int
    x: int
    mask: np.ndarray

    def __post_init__(self):
        mask = np.asarray(self.mask, dtype=bool)
        if self.y < 0 or self.x < 0 or mask.ndim != 2 or not mask.any():
            raise ValueError(
                "An instance needs a nonempty 2D mask at a nonnegative origin"
            )
        object.__setattr__(self, "mask", mask)

    @property
    def bbox(self):
        height, width = self.mask.shape
        return self.y, self.x, self.y + height, self.x + width

    @property
    def area(self):
        return int(self.mask.sum())


def as_instance(mask):
    if isinstance(mask, InstanceMask):
        return mask
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or not mask.any():
        raise ValueError("An instance needs a nonempty 2D mask")
    y, x = np.nonzero(mask)
    y0, x0 = int(y.min()), int(x.min())
    return InstanceMask(y0, x0, mask[y0 : y.max() + 1, x0 : x.max() + 1])


def mask_intersections(left, right):
    """Only materialize pixel intersections for pairs with overlapping boxes."""
    matrix = np.zeros((len(left), len(right)), dtype=np.int64)
    if not left or not right:
        return matrix

    by0, bx0, by1, bx1 = np.array([item.bbox for item in right]).T
    for i, a in enumerate(left):
        ay0, ax0, ay1, ax1 = a.bbox
        candidates = np.flatnonzero(
            (by0 < ay1) & (bx0 < ax1) & (by1 > ay0) & (bx1 > ax0)
        )
        for j in candidates:
            y0, x0 = max(ay0, by0[j]), max(ax0, bx0[j])
            y1, x1 = min(ay1, by1[j]), min(ax1, bx1[j])
            a_part = a.mask[y0 - ay0 : y1 - ay0, x0 - ax0 : x1 - ax0]
            b_part = right[j].mask[y0 - by0[j] : y1 - by0[j], x0 - bx0[j] : x1 - bx0[j]]
            matrix[i, j] = np.count_nonzero(a_part & b_part)
    return matrix


def occupancy(instances, origin, shape):
    """Return the foreground union and shared region (covered by ≥2 instances)."""
    foreground = np.zeros(shape, dtype=bool)
    shared = np.zeros(shape, dtype=bool)
    for item in instances:
        y, x = item.y - origin[0], item.x - origin[1]
        h, w = item.mask.shape
        region = np.s_[y : y + h, x : x + w]
        shared[region] |= foreground[region] & item.mask
        foreground[region] |= item.mask
    return foreground, shared


def sufficient_statistics(
    gt_masks, pred_masks, *, exclusive_threshold=0.20, tiny_exclusive_px=15
):
    """Compute per-field counts for exact metrics and pooling across fields.

    E_i with area below tiny_exclusive_px is logged separately and omitted
    from merge/split decisions. A prediction merges if it covers at least
    exclusive_threshold of each of two eligible E_i. A GT instance splits if
    at least two predictions each cover that fraction of its E_i.
    """
    if not 0 < exclusive_threshold <= 1 or tiny_exclusive_px < 1:
        raise ValueError(
            "Require 0 < exclusive_threshold <= 1 and tiny_exclusive_px >= 1"
        )
    gt = [as_instance(mask) for mask in gt_masks]
    pred = [as_instance(mask) for mask in pred_masks]
    ga = np.array([item.area for item in gt], dtype=np.int64)
    pa = np.array([item.area for item in pred], dtype=np.int64)

    intersection = mask_intersections(gt, pred)
    union = ga[:, None] + pa - intersection
    iou = intersection / union
    rows, cols = linear_sum_assignment(iou, maximize=True)
    positive = iou[rows, cols] > 0
    rows, cols = rows[positive], cols[positive]
    matched_intersection = int(intersection[rows, cols].sum())
    # Matched union + unmatched GT/pred area equals total area minus matches.
    total_gt_area, total_pred_area = int(ga.sum()), int(pa.sum())

    valid = iou > 0.5
    # One additional TP outweighs every possible change in the IoU sum.
    pq_weights = np.where(valid, min(len(gt), len(pred)) + 1 + iou, 0)
    pq_rows, pq_cols = linear_sum_assignment(pq_weights, maximize=True)
    pq_iou = iou[pq_rows, pq_cols]
    pq_iou = pq_iou[pq_iou > 0.5]
    tp = len(pq_iou)

    boxes = [item.bbox for item in gt + pred]
    y0 = min((box[0] for box in boxes), default=0)
    x0 = min((box[1] for box in boxes), default=0)
    shape = (
        max((box[2] for box in boxes), default=y0) - y0,
        max((box[3] for box in boxes), default=x0) - x0,
    )
    g_foreground, g_shared = occupancy(gt, (y0, x0), shape)
    p_foreground, p_shared = occupancy(pred, (y0, x0), shape)
    exclusive_instances = []
    tiny = []
    empty = 0
    for i, item in enumerate(gt):
        a, b, c, d = item.bbox
        exclusive = item.mask & ~g_shared[a - y0 : c - y0, b - x0 : d - x0]
        area = int(exclusive.sum())
        if area < tiny_exclusive_px:
            tiny.append(i)
            empty += area == 0
        else:
            exclusive_instances.append(InstanceMask(a, b, exclusive))

    exclusive_area = np.array([item.area for item in exclusive_instances])
    covered = (
        mask_intersections(exclusive_instances, pred)
        >= exclusive_area[:, None] * exclusive_threshold
    )
    return {
        "fields": 1,
        "gt_count": len(gt),
        "pred_count": len(pred),
        "aji_intersection": matched_intersection,
        "aji_union": total_gt_area + total_pred_area - matched_intersection,
        "tp": tp,
        "fp": len(pred) - tp,
        "fn": len(gt) - tp,
        "pq_iou_sum": float(pq_iou.sum()),
        "shared_intersection": int(np.count_nonzero(g_shared & p_shared)),
        "shared_union": int(np.count_nonzero(g_shared | p_shared)),
        "gt_shared_area": int(g_shared.sum()),
        "pred_shared_area": int(p_shared.sum()),
        "foreground_intersection": int(np.count_nonzero(g_foreground & p_foreground)),
        "gt_union_area": int(g_foreground.sum()),
        "pred_union_area": int(p_foreground.sum()),
        "gt_total_area": total_gt_area,
        "merge_count": int(np.count_nonzero(covered.sum(axis=0) >= 2)),
        "split_count": int(np.count_nonzero(covered.sum(axis=1) >= 2)),
        "eligible_exclusive_gt": len(exclusive_instances),
        "tiny_exclusive_gt": len(tiny),
        "empty_exclusive_gt": empty,
        "tiny_exclusive_gt_indices": tiny,
        "area_ape_sum": float((np.abs(pa[cols] - ga[rows]) / ga[rows]).sum()),
        "area_matched_count": len(rows),
        "count_absolute_error": abs(len(pred) - len(gt)),
    }


def pool_statistics(fields):
    """Pool pixel, instance, and field counts without cross-field matching."""
    return {
        key: sum(field[key] for field in fields)
        for key in fields[0]
        if key != "tiny_exclusive_gt_indices"
    }


def metrics_from_statistics(stats):
    def ratio(numerator, denominator, empty_value=0.0):
        return numerator / denominator if denominator else empty_value

    tp = stats["tp"]
    pq_denominator = tp + (stats["fp"] + stats["fn"]) / 2
    total = stats["gt_total_area"]
    missing_from_union = total - stats["gt_union_area"]
    representation_loss = ratio(missing_from_union, total)
    return {
        "amodal_aji_plus": ratio(stats["aji_intersection"], stats["aji_union"], 1.0),
        "amodal_pq": ratio(stats["pq_iou_sum"], pq_denominator, 1.0),
        "dq": ratio(tp, pq_denominator, 1.0),
        "sq": ratio(stats["pq_iou_sum"], tp, 1.0 if pq_denominator == 0 else 0.0),
        "overlap_iou": ratio(stats["shared_intersection"], stats["shared_union"], 1.0),
        "foreground_dice": ratio(
            2 * stats["foreground_intersection"],
            stats["gt_union_area"] + stats["pred_union_area"],
            1.0,
        ),
        "merge_rate": ratio(stats["merge_count"], stats["pred_count"], None),
        "split_rate": ratio(stats["split_count"], stats["eligible_exclusive_gt"], None),
        "area_mape_pct": ratio(
            100 * stats["area_ape_sum"], stats["area_matched_count"], None
        ),
        "count_mae": ratio(stats["count_absolute_error"], stats["fields"]),
        "l_repr": representation_loss,
        "theoretical_aji_ceiling": 1 - representation_loss,
    }


def evaluate(gt_masks, pred_masks, **kwargs):
    """Return per-field metrics and their sufficient statistics."""
    stats = sufficient_statistics(gt_masks, pred_masks, **kwargs)
    return {**metrics_from_statistics(stats), **stats}
