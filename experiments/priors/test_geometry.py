"""Native identity, split ceiling and trial separation checks."""

import numpy as np
import pytest
from direction import generate, outcome
from edge_data import owner_features
from edge_score import boxes, reconstruct
from geometry import parents
from rank_features import descriptors
from test_priors import example

from nestpose.phenotypes import Instances


def test_owner_never_overlaps_and_border_guard():
    cell, kids, rgb = example()
    cell[:, 84:][cell[:, 84:] > 0] = 131
    x, owner, band, lut = owner_features(cell, kids, rgb)
    assert np.array_equal(owner[cell > 0], cell[cell > 0])
    assert x.shape[-1] == 12 and set(lut[lut > 0]) <= {1, 2, 3, 4, 5}
    before = cell > 0
    test = before.copy()
    test[12, 54] = True
    modified, reverted = reconstruct(
        cell, owner, band, test, boxes(Instances.from_mask(cell))
    )
    assert not reverted and modified[12, 54] == 90
    np.testing.assert_array_equal(cell[before], modified[before])
    test[0, 0] = True
    with pytest.raises(ValueError):
        reconstruct(cell, owner, band, test, boxes(Instances.from_mask(cell)))


def test_disconnect_and_area_changes_vetoed():
    cell, kids, rgb = example()
    x, owner, band, _ = owner_features(cell, kids, rgb)
    fg = cell > 0
    fg[10, 48] = True
    labels, reverted = reconstruct(
        cell, owner, band, fg, boxes(Instances.from_mask(cell))
    )
    assert reverted == [90]
    np.testing.assert_array_equal(labels, cell)
    thinner = (cell > 0) & ~band
    # A thinner object is still accepted if below the area threshold.
    result, _ = reconstruct(
        cell, owner, band, thinner, boxes(Instances.from_mask(cell))
    )
    assert (result > 0).sum() >= 0.8 * (cell > 0).sum()
    assert np.isfinite(x).all()


def test_line_candidates_have_no_dependence_on_truth_or_id():
    cells, children, rgb = example()
    a, b = [
        next(parents(cells, (children > 0).astype(np.uint32) * k)) for k in (7, 107)
    ]
    ta, xa = descriptors(a, rgb)
    tb, xb = descriptors(b, rgb)
    assert len(ta) == 60 and ta == tb and np.isfinite(xa).all()
    np.testing.assert_array_equal(xa, xb)
    for _, cut in generate(a.candidate, True):
        assert (cut <= a.candidate.support).all()


def test_minimum_iou_respects_label_permutation_and_background():
    actual = outcome(
        100, 200, np.array([100, 0]), np.array([100, 100]), np.array([100, 100])
    )
    assert actual == 1.0
    assert actual == outcome(
        100, 200, np.array([0, 100]), np.array([100, 100]), np.array([100, 100])
    )
    assert (
        outcome(100, 200, np.array([90, 0]), np.array([90, 30]), np.array([100, 150]))
        < 0.5
    )
