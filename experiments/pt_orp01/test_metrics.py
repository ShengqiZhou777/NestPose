import numpy as np
import pytest

from experiments.pt_orp01.amodal_metrics import InstanceMask, evaluate


def rectangle(y, x, height, width):
    return InstanceMask(y, x, np.ones((height, width), dtype=bool))


def test_nonoverlapping_identical_and_analytically_perturbed_masks():
    gt = [rectangle(0, 0, 10, 10), rectangle(0, 20, 10, 10)]
    identical = evaluate(gt, gt[::-1])
    assert identical["amodal_aji_plus"] == identical["amodal_pq"] == 1.0

    # First prediction is shifted 2 px (intersection 80, union 120).
    # Second prediction is only 30 px (AJI+ matches it, PQ counts FP + FN).
    pred = [rectangle(0, 2, 10, 10), rectangle(0, 20, 10, 3)]
    scores = evaluate(gt, pred)
    assert scores["amodal_aji_plus"] == 110 / 220
    assert scores["amodal_pq"] == (80 / 120) / 2
    assert scores["dq"] == 0.5
    assert scores["sq"] == 80 / 120
    assert scores["foreground_dice"] == 220 / 330
    assert scores["area_mape_pct"] == 35.0


def crossing_pair():
    # A 100x10 horizontal bar crosses a 33x30 vertical bar with 10 extra pixels.
    a = np.zeros((34, 100), dtype=bool)
    b = np.zeros_like(a)
    a[11:21, :] = True
    b[:33, 35:65] = True
    b[33, 35:45] = True
    return a, b


def test_crossing_oracle_ceiling_and_overlap():
    a, b = crossing_pair()
    assert a.sum() == b.sum() == 1000
    assert (a & b).sum() == 300
    gt = [a, b]
    independent = evaluate(gt, gt)
    exclusive = evaluate(gt, [a & ~b, b])
    assert independent["l_repr"] == exclusive["l_repr"] == 0.15
    assert independent["theoretical_aji_ceiling"] == 0.85
    assert independent["amodal_aji_plus"] == independent["overlap_iou"] == 1.0
    assert exclusive["amodal_aji_plus"] <= 0.85
    assert exclusive["amodal_aji_plus"] == 0.85
    assert exclusive["area_mape_pct"] == 15.0
    assert exclusive["overlap_iou"] == 0.0
    assert exclusive["foreground_dice"] == 1.0
    assert independent["merge_rate"] == exclusive["merge_rate"] == 0.0
    assert independent["split_rate"] == exclusive["split_rate"] == 0.0


def test_crossing_pair_true_merge_and_split():
    a, b = crossing_pair()
    merged = evaluate([a, b], [a | b])
    assert merged["merge_rate"] == 1.0
    assert merged["split_rate"] == 0.0
    assert merged["count_mae"] == 1.0

    left = a.copy()
    left[:, 50:] = False
    right = a & ~left
    split = evaluate([a, b], [left, right, b])
    assert split["merge_rate"] == 0.0
    assert split["split_rate"] == 0.5
    assert split["split_count"] == 1


def test_tiny_and_empty_exclusive_regions_are_registered():
    gt = [rectangle(0, 0, 10, 10), rectangle(0, 1, 10, 10), rectangle(0, 0, 10, 9)]
    scores = evaluate(gt, [rectangle(0, 0, 10, 11)])
    assert scores["tiny_exclusive_gt_indices"] == [0, 1, 2]
    assert scores["tiny_exclusive_gt"] == 3
    assert scores["empty_exclusive_gt"] == 2
    assert scores["merge_rate"] == 0.0
    assert scores["split_rate"] is None


def test_pq_maximizes_tp_and_excludes_exactly_half():
    # Four intervals with a sub-threshold match in the high-IoU assignment.
    a = rectangle(0, 0, 1, 100)
    b = rectangle(0, 20, 1, 60)
    p = rectangle(0, 0, 1, 100)
    q = rectangle(0, 0, 1, 55)
    # A-P + B-Q has larger raw IoU, but only one IoU strictly above .5.
    assert 1 + 35 / 80 > 55 / 100 + 60 / 100
    scores = evaluate([a, b], [p, q])
    assert scores["tp"] == 2
    assert scores["amodal_pq"] == pytest.approx((0.55 + 0.60) / 2)
    assert evaluate([a], [rectangle(0, 0, 1, 50)])["tp"] == 0


def test_empty_field_and_empty_prediction():
    empty = evaluate([], [])
    assert empty["amodal_aji_plus"] == empty["amodal_pq"] == empty["overlap_iou"] == 1.0
    assert empty["l_repr"] == empty["count_mae"] == 0.0
    missed = evaluate([rectangle(0, 0, 4, 4)], [])
    assert missed["amodal_aji_plus"] == missed["amodal_pq"] == 0.0
    assert missed["count_mae"] == 1.0
    assert missed["area_mape_pct"] is None
