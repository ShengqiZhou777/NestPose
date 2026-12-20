"""Decision-only tests. No checkpoint, image file or GPU call is needed."""

import numpy as np
from geometry import apply_plan, parents
from routing import Routing
from score_modules import top_precision


def fixture():
    parent = np.zeros((96, 224), np.uint32)
    parent[8:88, 11:212] = 100
    kids = np.zeros_like(parent)
    kids[28:66, 53:171] = 903
    y, x = np.indices((64, 192))
    directions = np.stack((x > 95, x + y > 127, y > 31, y - x > -64))[:, None]
    cases = list(parents(parent, kids))
    pred = Routing(
        {"prior": np.array([[0.7]]), "fused": np.array([[0.9]])},
        np.packbits((x > 95)[None, None], axis=-1),
        np.array([[[0.1, 0.1, 0.75, 0.05]]]),
        np.packbits(directions, axis=-1),
        np.zeros((1, 64, 192), np.uint8),
    )
    return cases, kids, pred


def test_switches_and_conservation():
    cases, kids, pred = fixture()
    levels = {"prior": [0.8], "fused": [0.8]}
    for method in ("old", "routed"):
        assert not pred.plan(cases, "prior", method, levels)
    a = pred.plan(cases, "fused", "old", levels)
    both = pred.plan(cases, "fused", "routed", levels)
    assert list(a) == list(both) == [100]
    assert not np.array_equal(a[100], both[100])
    assert np.array_equal(both[100], pred.split(cases[0], 0, "90"))
    out = apply_plan(kids, cases, both, set())
    assert (out > 0).sum() == (kids > 0).sum() and out.max() == 904
    assert np.array_equal(
        both[100], pred.plan(cases, "prior", "routed", levels, chosen={100})[100]
    )
    assert not pred.plan(cases, "fused", "routed", levels, chosen=set())


def test_top_precision_ties_empty_and_outside():
    mask = np.ones((3, 4), bool)
    mask[:, 0] = False
    matches = np.zeros_like(mask)
    matches[1] = True
    heat = np.zeros_like(mask, dtype=np.uint8)
    assert top_precision(heat, mask, matches, 2) == 0
    heat.fill(1)
    heat[:, 0] = 255
    np.testing.assert_allclose(top_precision(heat, mask, matches, 2), 1 / 3)
    heat[1, 1:3] = 2
    assert top_precision(heat, mask, matches, 2) == 1
