"""Synthetic contract checks for nested inputs and shape-conditioned decisions."""

import os

import numpy as np
import pytest
import torch
from decisions import Estimates, decide, neck
from evaluate import boundary_score, seam
from geometry import CFG, apply_plan, coordinates, features, parents, partition
from network import ShapePrior
from prepare import supervision

from nestpose.phenotypes import ROI_SHAPE, Instances, assign_parents


def example():
    cells = np.zeros((70, 170), np.uint32)
    cells[13:54, 20:146] = 90
    kids = np.zeros_like(cells)
    kids[23:47, 38:85] = 10
    kids[23:47, 85:130] = 99
    return cells, kids, np.ones((3, *kids.shape), np.float32)


def test_child_ids_are_not_visible_to_model():
    cells, two, rgb = example()
    one = two.copy()
    one[one == 99] = 10
    (pair,) = parents(cells, two)
    (single,) = parents(cells, one)
    a = features(pair, rgb)
    b = features(single, rgb)
    assert pair.second_id == 99 and single.second_id is None
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x, y)
    assert a[0].shape == (12, *ROI_SHAPE) and a[1].shape == (10,)
    assert pair.can_edit and single.can_edit


def test_retained_support_and_ownership():
    cells, two, rgb = example()
    (pair,) = parents(cells, two)
    one = apply_plan(two, [pair], {}, {90})
    assert set(np.unique(one)) == {0, 10}
    (target,) = parents(cells, one)
    for cut in (
        neck(target, rgb),
        partition(target, None),
        partition(target, np.indices(ROI_SHAPE)[0] - 31),
    ):
        assert cut is not None
        split = apply_plan(one, [target], {90: cut}, set())
        np.testing.assert_array_equal(split > 0, two > 0)
        links = assign_parents(Instances.from_mask(cells), Instances.from_mask(split))
        assert links.child_count.tolist() == [2]
    assert np.max(two) == 99
    with pytest.raises(ValueError):
        apply_plan(one, [target], {90: cut}, {90})


def test_far_child_or_different_mother_cannot_merge():
    cells, two, _ = example()
    two[:, 80:94] = 0
    (item,) = parents(cells, two)
    assert not item.can_edit
    with pytest.raises(ValueError):
        apply_plan(two, [item], {}, {90})
    cells[13:54, 86:146] = 101
    items = list(parents(cells, two))
    assert len(items) == 2 and all(c.second_id is None for c in items)
    with pytest.raises(ValueError):
        apply_plan(two, items, {}, {90})


def test_coordinate_reflection_and_padding():
    yy, xx = np.indices(ROI_SHAPE)
    mask = (np.abs(yy - (30 + 6 * np.sin(xx / 18))) < 14) & (xx > 16) & (xx < 181)
    v, h = coordinates(mask)
    b, hb = coordinates(mask[:, ::-1])
    np.testing.assert_allclose(
        v * np.array([-1, 1, 1])[:, None, None], b[:, :, ::-1], atol=1e-5
    )
    np.testing.assert_allclose(h, hb, atol=1e-6)
    assert not v[:, ~mask].any()


def test_high_low_gate_and_interface():
    cells, two, _ = example()
    (pair,) = parents(cells, two)
    one = apply_plan(two, [pair], {}, {90})
    (single,) = parents(cells, one)
    cut = np.indices(ROI_SHAPE)[1] > 95
    data = Estimates(
        np.array([[0.5]]),
        np.packbits(cut[None, None], axis=-1),
        np.array([0.7]),
        np.array([0.1]),
    )
    assert decide([single], data) == ({}, set())
    data.score.fill(0.01)
    assert decide([pair], data) == ({}, {90})
    data.score.fill(0.95)
    assert list(decide([single], data)[0]) == [90]
    gt = seam(two == 10, two == 99)
    assert boundary_score(gt, np.s_[:, :], one > 0, two == 99) == 1
    assert boundary_score(gt, np.s_[:, :], one > 0, None) == 0
    assert boundary_score(np.zeros_like(gt), np.s_[:, :], one > 0, None) is None


def test_validation_targets_refused_before_read():
    with pytest.raises(ValueError):
        supervision({"split": "val"}, None, None, [])


@pytest.mark.skipif(os.environ.get("NESTPOSE_GPU_TEST") != "1", reason="opt-in CUDA")
def test_only_adaptive_uses_context_and_omitted_channels_have_no_effect():
    x = torch.randn((2, 12, *ROI_SHAPE), device="cuda")
    ctx = torch.randn((2, 10), device="cuda")
    for mode in CFG["modes"]:
        net = ShapePrior({**CFG, "mode": mode}).cuda().eval()
        with torch.no_grad():
            net.modulate[-1].weight.normal_(std=0.5)
            y = net(x, ctx)
            z = net(x, -ctx)
            if mode == "adaptive":
                assert not torch.equal(y["logits"], z["logits"])
                assert not torch.equal(y["partition"], z["partition"])
            else:
                torch.testing.assert_close(y["logits"], z["logits"], atol=0, rtol=0)
                torch.testing.assert_close(
                    y["partition"], z["partition"], atol=0, rtol=0
                )
            if mode in ("image", "nested"):
                changed = x.clone()
                changed[:, 6 if mode == "image" else 8 :] += 1
                torch.testing.assert_close(
                    net(changed, ctx)["logits"], y["logits"], atol=0, rtol=0
                )
