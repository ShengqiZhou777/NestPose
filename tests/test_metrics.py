import numpy as np
import pytest
import torch

from nestpose.losses import cellpose_loss, sparse_weight
from nestpose.metrics import (
    _links,
    aggregate,
    coco_scores,
    evaluate_field,
    holm,
    paired_difference,
    prediction_rles,
)
from nestpose.phenotypes import Instances, assign_parents


def test_parent_ties_orphans_and_overlap_floor():
    a = Instances.from_mask(np.array([[9, 9, 4, 4, 0, 0]]))
    b = Instances.from_mask(np.array([[7, 7, 7, 7, 6, 0]]))
    assert _links(a.overlap(b)) == {1: 0}
    assert _links(np.array([[0, 0.4], [0, 0.4]])) == {1: 0}
    assert _links(np.zeros((0, 2))) == _links(np.zeros((2, 0))) == {}
    links = assign_parents(a, b, min_overlap_frac=0.5)
    assert links.parent.tolist() == [-1, 0]
    assert links.overlap_pixels.tolist() == [0, 2]
    assert assign_parents(a, b, min_overlap_frac=0.51).parent.tolist() == [-1, -1]


def test_perfect_matching_and_pairing_with_sparse_ids():
    parent = np.zeros((8, 11), dtype=np.int32)
    parent[:4, :3] = 4
    parent[4:7, 1:4] = 39
    parent[3:7, 9:11] = 39
    child = np.zeros_like(parent)
    child[1:3, 1:3] = 31
    child[4:6, 9:11] = 22
    row = evaluate_field((parent, child), (parent, child), ("cell", "nucleus"))
    assert (
        row["cell"]["ap50"]
        == row["cell"]["ap75"]
        == row["cell"]["ap90"]
        == row["cell"]["pq"]
        == 1
    )
    assert row["cell"]["border_r50"] == row["cell"]["crossing_ap75"] == 1
    assert row["hierarchy"]["pairing_f1"] == 1
    assert row["hierarchy"]["leakage"] == 0
    assert aggregate([row], ("cell", "nucleus"))["hierarchy"]["gt_pairs"] == 2


def test_partial_mask_iou_pq_leakage_and_coco():
    p = np.zeros((8, 8), dtype=np.uint32)
    p[1:5, 1:5] = 1
    c = np.zeros_like(p)
    c[1:3, 1:3] = 19
    q = p.copy()
    q[1, 1:5] = 0
    field = evaluate_field((p, c), (q, c), ("cell", "child"))
    assert field["cell"]["pq"] == 0.75
    assert field["cell"]["ap75"] == 1 and field["cell"]["ap90"] == 0
    assert field["hierarchy"]["leakage"] == 0.5
    rows = prediction_rles(p)
    truth = {"cell": [(identity, rle, 0) for identity, rle, _ in rows]}
    score = coco_scores([("sample", p.shape, truth, {"cell": rows})], ("cell",))
    assert score["cell"]["map"] == pytest.approx(1)


def test_bootstrap_wilcoxon_and_holm():
    difference = paired_difference([2, 3, 4, 5], [1, 2, 3, 4], replicates=200)
    assert difference["ci95"] == [1, 1]
    assert difference["delta"] == 1
    assert difference["wilcoxon_p"] == 0.125
    assert holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": None}) == {
        "a": 0.03,
        "b": 0.06,
        "c": 0.06,
        "d": None,
    }


def test_sparse_supervision_gradients_exclude_unknown_and_overlap():
    labels = np.array([[1, 0], [0, 0]])
    opposite = np.array([[0, 2], [0, 3]])
    overlap = np.array([[False, False], [False, True]])
    weight = sparse_weight(labels, opposite, overlap, partial=True, background=False)
    np.testing.assert_array_equal(weight, [[1, 1], [0, 0]])
    assert sparse_weight(labels, opposite, overlap, partial=True, background=True).all()
    output = torch.ones(1, 3, 2, 2, requires_grad=True)
    loss = cellpose_loss(
        output, torch.zeros_like(output), torch.from_numpy(weight)[None]
    )
    loss.backward()
    assert torch.count_nonzero(output.grad[0, :, 1]) == 0
    assert torch.count_nonzero(output.grad[0, :, 0]) == 6


def test_paired_group_comparison_uses_equal_acquisition_weight():
    row = paired_difference(
        [0.2, 0.4, 0.9], [0, 0, 0.1], groups=("a", "a", "b"), replicates=100
    )
    assert row["n"] == 2
    assert row["delta"] == pytest.approx(0.55)


def test_sparse_base_uses_only_paired_parent_for_negative_cytoplasm():
    from nestpose.losses import sparse_base_weight

    parents = np.array([[3, 3, 2], [3, 0, 2]])
    children = np.array([[1, 0, 0], [0, 1, 0]])
    masks = np.stack((parents, children))
    overlap = np.zeros_like(masks, dtype=bool)
    overlap[0, 1, 0] = True
    weight = sparse_base_weight(masks, overlap, 1, background=False)
    np.testing.assert_array_equal(weight, [[True, True, False], [False, True, False]])
    mother_weight = sparse_base_weight(masks, overlap, 0, background=False)
    assert not mother_weight[1, 1]
