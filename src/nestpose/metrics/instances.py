"""IoU matching, topology, parent–child pairing and field aggregation."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..phenotypes import Instances, best_parents, instance_regions


def fraction(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def f1(tp, predicted, truth):
    return fraction(2 * tp, predicted + truth)


def _matching(iou, threshold):
    if not iou.size:
        return np.array([], dtype=np.intp), np.array([], dtype=np.intp)
    eligible = iou >= threshold
    # One additional eligible match outweighs the total eligible-IoU tie break.
    weights = np.where(eligible, min(iou.shape) + 1 + iou, 0)
    gt, pred = linear_sum_assignment(weights, maximize=True)
    keep = eligible[gt, pred]
    return gt[keep], pred[keep]


def _mean(values):
    finite = [value for value in values if value is not None]
    return fraction(sum(finite), len(finite))


def mutual_support(truth, prediction, intersection, threshold=0.10):
    """Pairs whose shared area covers at least the given fraction of each instance."""
    return (intersection >= threshold * truth.areas[:, None]) & (
        intersection >= threshold * prediction.areas[None, :]
    )


def instance_overlap(truth, prediction, *, intersection=None):
    if intersection is None:
        intersection = truth.overlap(prediction)
    return intersection / (
        truth.areas[:, None] + prediction.areas[None, :] - intersection
    )


def instance_scores(overlap):
    n_gt, n_pred = overlap.shape
    result = {"n_gt": n_gt, "n_pred": n_pred}
    for level in range(50, 100, 5):
        gt, pred = _matching(overlap, level / 100)
        tp = len(gt)
        result[f"tp{level}"] = tp
        result[f"ap{level}"] = fraction(tp, n_gt + n_pred - tp)
        if level == 50:
            matches = gt, pred
            result["pq"] = fraction(float(overlap[gt, pred].sum()), (n_gt + n_pred) / 2)
            result["r50"] = fraction(tp, n_gt)
            result["p50"] = fraction(tp, n_pred)
    result["msa"] = _mean([result[f"ap{level}"] for level in range(50, 100, 5)])
    return result, matches


def _strata(instances):
    from scipy.ndimage import label

    mask = instances.mask
    frame = np.concatenate((mask[0], mask[-1], mask[:, 0], mask[:, -1]))
    crossing = [
        label(region, np.ones((3, 3)))[1] >= 2
        for _, _, region in instance_regions(instances)
    ]
    return np.isin(instances.ids, frame), np.asarray(crossing, dtype=bool)


def _topology(truth, pred, overlap):
    (border, crosses), (_, pred_crosses) = map(_strata, (truth, pred))
    gt, _ = _matching(overlap, 0.5)
    border_tp = int(border[gt].sum())
    gt, matched = _matching(overlap, 0.75)
    pred_crosses[matched] = crosses[gt]
    crossing_tp = int(crosses[gt].sum())
    crossing_total = int(crosses.sum() + pred_crosses.sum() - crossing_tp)
    return {
        "border_gt": int(border.sum()),
        "border_tp50": border_tp,
        "border_r50": fraction(border_tp, border.sum()),
        "crossing_ap75": fraction(crossing_tp, crossing_total),
    }


def _links(overlap):
    parents, _ = best_parents(overlap)
    return {i: int(p) for i, p in enumerate(parents) if p >= 0}


def _hierarchy(gt_links, pred_links, matches, leaked, pixels):
    from collections import Counter

    parent_map, child_map = (dict(zip(pred, gt, strict=True)) for gt, pred in matches)
    correct = Counter(
        parent_map[parent]
        for child, parent in pred_links.items()
        if parent in parent_map
        and gt_links.get(child_map.get(child)) == parent_map[parent]
    )
    n_gt, n_pred = len(gt_links), len(pred_links)
    tp = sum(correct.values())
    gt_double = sum(n >= 2 for n in Counter(gt_links.values()).values())
    pred_double = sum(n >= 2 for n in Counter(pred_links.values()).values())
    double_tp = sum(n >= 2 for n in correct.values())
    return {
        "gt_pairs": n_gt,
        "pred_pairs": n_pred,
        "pairing_tp": tp,
        "pairing_f1": f1(tp, n_pred, n_gt),
        "child_pixels": pixels,
        "leaked_pixels": leaked,
        "leakage": fraction(leaked, pixels),
        "gt_multi_parents": gt_double,
        "pred_multi_parents": pred_double,
        "strict_multi_tp": double_tp,
        "strict_multi_f1": f1(double_tp, pred_double, gt_double),
    }


def evaluate_field(truth, prediction, targets):
    gt = list(map(Instances.from_mask, truth))
    pred = list(map(Instances.from_mask, prediction))
    result, matches = {}, []
    for name, a, b in zip(targets, gt, pred, strict=True):
        overlap = instance_overlap(a, b)
        row, match = instance_scores(overlap)
        row["pixel_iou"] = fraction(
            np.count_nonzero((a.mask > 0) & (b.mask > 0)),
            np.count_nonzero((a.mask > 0) | (b.mask > 0)),
        )
        if name == targets[0]:
            row.update(_topology(a, b, overlap))
        result[name] = row
        matches.append(match)
    if len(gt) == 2:
        gt_links, pred_links = (
            _links(group[0].overlap(group[1])) for group in (gt, pred)
        )
        pixels = int(pred[1].areas.sum())
        leaked = int(np.count_nonzero((pred[1].mask > 0) & (pred[0].mask == 0)))
        result["hierarchy"] = _hierarchy(gt_links, pred_links, matches, leaked, pixels)
    return result


def aggregate(fields, targets, *, pool_recall=True):
    result = {}
    for target in targets:
        rows = [row[target] for row in fields]
        names = ("ap50", "ap75", "ap90", "pq", "p50", "r50", "pixel_iou", "msa")
        summary = {name: _mean([row[name] for row in rows]) for name in names}
        if pool_recall:
            summary["r50"] = fraction(
                sum(row["tp50"] for row in rows), sum(row["n_gt"] for row in rows)
            )
        if target == targets[0]:
            summary["border_r50"] = fraction(
                sum(row["border_tp50"] for row in rows),
                sum(row["border_gt"] for row in rows),
            )
            summary["crossing_ap75"] = _mean([row["crossing_ap75"] for row in rows])
        result[target] = summary
    if len(targets) == 2:
        pairs = [row["hierarchy"] for row in fields]
        totals = {
            name: sum(row[name] for row in pairs)
            for name in (
                "pairing_tp",
                "gt_pairs",
                "pred_pairs",
                "child_pixels",
                "leaked_pixels",
                "strict_multi_tp",
                "pred_multi_parents",
                "gt_multi_parents",
            )
        }
        result["hierarchy"] = {
            **totals,
            "pairing_f1": f1(
                totals["pairing_tp"], totals["pred_pairs"], totals["gt_pairs"]
            ),
            "leakage": fraction(totals["leaked_pixels"], totals["child_pixels"]),
            "strict_multi_f1": f1(
                totals["strict_multi_tp"],
                totals["pred_multi_parents"],
                totals["gt_multi_parents"],
            ),
        }
    return result
