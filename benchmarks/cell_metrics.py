"""Native-grid scores shared by the external and FlowRouter benchmarks."""

import numpy as np
from scipy import ndimage as ndi

from nestpose.data import read_mask, sha256
from nestpose.metrics import (
    _matching,
    f1,
    fraction,
    instance_overlap,
    instance_scores,
    mutual_support,
)
from nestpose.phenotypes import Instances, instance_regions

NEIGHBORS = np.ones((3, 3), dtype=bool)
FIELD_MEANS = ("ap50", "ap75", "ap90", "split_rate", "merge_rate")


def cell_truth(row):
    path = row["masks"]["cell"]
    if sha256(path) != row["mask_sha256"]["cell"]:
        raise ValueError(f"Cell GT digest mismatch for {row['id']}")
    mask = read_mask(path)
    if mask.shape != (1824, 2720):
        raise ValueError(f"Invalid cell GT grid for {row['id']}")
    return Instances.from_mask(mask)


def crossing_ids(instances, min_component):
    result = []
    for identity, _, region in instance_regions(instances):
        labeled, count = ndi.label(region, structure=NEIGHBORS)
        if (
            count >= 2
            and (np.bincount(labeled.ravel())[1:] >= min_component).sum() >= 2
        ):
            result.append(identity)
    return np.asarray(result, dtype=instances.ids.dtype)


def score_cell(truth, mask, crossing):
    """Score native-grid masks using instance IoU and 10% mutual support."""
    pred = Instances.from_mask(mask)
    intersection = truth.overlap(pred)
    iou = instance_overlap(truth, pred, intersection=intersection)
    stats, match = instance_scores(iou)
    jaccard = float(iou[match].sum())
    support = mutual_support(truth, pred, intersection)
    splits = support.sum(axis=1) >= 2
    merges = support.sum(axis=0) >= 2
    merged = (support & merges).any(axis=1)

    # The Cell Tracking Challenge assigns an object when it covers over half of a GT.
    matched = 2 * intersection > truth.areas[:, None]
    covered = matched.sum(axis=0)
    cost = (
        5 * np.maximum(covered - 1, 0).sum()
        + 10 * (~matched.any(axis=1)).sum()
        + (covered == 0).sum()
    )
    full = {
        "iou50_sum": jaccard,
        "rq50": f1(len(match[0]), len(pred.ids), len(truth.ids)),
        "sq50": fraction(jaccard, len(match[0])),
        **{
            key: stats[key]
            for key in ("n_gt", "n_pred", "tp50", "pq", "ap50", "ap75", "ap90")
        },
        "ctc_seg_sum": float(iou[matched].sum()),
        "ctc_aogm_cost": int(cost),
        "split_rate": float(splits.mean()),
        "merge_rate": float(merges.mean()) if len(merges) else 0.0,
        "count_abs_pct_error": abs(len(pred.ids) - len(truth.ids)) / len(truth.ids),
    }
    best = iou.max(axis=1, initial=0)[crossing]
    subset = {
        "n_gt": int(crossing.sum()),
        "iou_sum": float(best.sum()),
        "crossing_merged_with_neighbor": int(merged[crossing].sum()),
        "crossing_partial_50_to_75": int(((best >= 0.5) & (best < 0.75)).sum()),
        **{
            f"tp{level}": int(crossing[_matching(iou, level / 100)[0]].sum())
            for level in (50, 75, 90)
        },
    }
    return {"full_field": full, "crossing_subset": subset}


def aggregate(records):
    fields = [r["full_field"] for r in records.values()]
    n_gt, n_pred, tp, jaccard = (
        sum(r[key] for r in fields) for key in ("n_gt", "n_pred", "tp50", "iou50_sum")
    )
    # Same pooling and macro means as clean_benchmark.summarize.target_summary.
    full = {
        "pq": f1(jaccard, n_pred, n_gt),
        "rq50": f1(tp, n_pred, n_gt),
        "sq50": fraction(jaccard, tp),
        **{key: float(np.mean([r[key] for r in fields])) for key in FIELD_MEANS},
    }
    subset = {
        key: sum(r["crossing_subset"][key] for r in records.values())
        for key in next(iter(records.values()))["crossing_subset"]
    }
    subset.update(
        {
            f"r{level}": fraction(subset[f"tp{level}"], subset["n_gt"])
            for level in (50, 75, 90)
        }
    )
    subset["mean_iou"] = fraction(subset["iou_sum"], subset["n_gt"])
    return {"full_field": full, "crossing_subset": subset}
